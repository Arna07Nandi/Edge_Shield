"""
Unicorn Engine v2.2 -- 13-Feature Production Engine & Verification Suite
Supports Fixed-Point C DLL (unicorn.dll / libunicorn.so), native LightGBM text
format (unicorn_lgbm.txt), and pure-Python JSON fallback (unicorn_trees.json).

Usage:
  Simulation (auto): python unicorn_engine_v22.py
  Simulation (C):    python unicorn_engine_v22.py --backend c --c-lib c_engine/unicorn.dll
  Simulation (LGBM): python unicorn_engine_v22.py --backend lgbm
  Live sniffing:     sudo python unicorn_engine_v22.py --live --iface eth0
"""

import argparse
import hashlib
import json
import struct
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# Ensure project root is importable even if launched from another directory
_ROOT_DIR = Path(__file__).resolve().parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

# Exact 13-feature order locked in your Kaggle v2.2 model
FEATURE_NAMES = [
    "flow_duration",
    "fwd_pkts",
    "bwd_pkts",
    "fwd_bwd_ratio",
    "packet_rate",
    "byte_rate",
    "avg_pkt_size",
    "max_pkt_size",
    "pkt_len_std",
    "mean_iat",
    "iat_std",
    "tcp_flags_mask",
    "protocol_flag",
]

CLASS_MAP = {
    0: "BENIGN",
    1: "VOLUMETRIC_DDOS",
    2: "RECONNAISSANCE",
    3: "INJECTION",
    4: "BRUTE_FORCE",
}

DEFAULT_THRESHOLDS = {1: 0.50, 2: 0.60, 3: 0.70, 4: 0.55}

MAX_ACTIVE_FLOWS = 50_000
MAX_VERDICT_CACHE = 50_000
FLOW_TTL_SEC = 30.0
VERDICT_TTL_SEC = 30.0
MIN_PKTS_FOR_INFERENCE = 6
CLEANUP_INTERVAL_PKTS = 1000

SUBNET_BUCKET_CAPACITY = 200.0
SUBNET_REFILL_RATE = 40.0

MALICIOUS_TLS_FINGERPRINTS = {"t13_02_62ed6f6ca7ad"}


# ---------------------------------------------------------------------------
# 1. MULTI-BACKEND LOADER (Fixed-Point C / Native LightGBM / JSON Fallback)
# ---------------------------------------------------------------------------

def _find_file(explicit: Optional[str], default_name: str, subdirs=("models", ".")) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates = []
    for sub in subdirs:
        candidates.append(Path(sub) / default_name)
        candidates.append(_ROOT_DIR / sub / default_name)
    for c in candidates:
        if c.exists():
            return c
    return None


def _default_c_lib_name() -> str:
    if sys.platform == "win32":
        return "unicorn.dll"
    if sys.platform == "darwin":
        return "libunicorn.dylib"
    return "libunicorn.so"


def load_thresholds(schema_arg: Optional[str]) -> dict:
    path = _find_file(schema_arg, "feature_schema.json")
    if path is None:
        return DEFAULT_THRESHOLDS.copy()
    with open(path, "r") as f:
        data = json.load(f)
    raw = data.get("thresholds", DEFAULT_THRESHOLDS)
    return {int(k): float(v) for k, v in raw.items()}


def _thresholds_to_tuple(thresholds: dict) -> Tuple[float, float, float, float, float]:
    return (
        0.0,
        float(thresholds.get(1, DEFAULT_THRESHOLDS[1])),
        float(thresholds.get(2, DEFAULT_THRESHOLDS[2])),
        float(thresholds.get(3, DEFAULT_THRESHOLDS[3])),
        float(thresholds.get(4, DEFAULT_THRESHOLDS[4])),
    )


def _load_c_backend(c_lib_arg: Optional[str], thresholds: dict):
    c_path = _find_file(c_lib_arg, _default_c_lib_name(), subdirs=("c_engine", "."))
    if c_path is None:
        return None
    from c_engine.c_backend import UnicornCBackend

    backend = UnicornCBackend(c_path, thresholds=_thresholds_to_tuple(thresholds))

    class FixedPointCWrapper:
        def predict_proba(self, x_row: list) -> list:
            _, _, _, probs = backend.predict_flow(x_row)
            return probs

    return FixedPointCWrapper(), f"c-fixed-point ({c_path})"


def _load_lgbm_backend(txt_arg: Optional[str]):
    txt_path = _find_file(txt_arg, "unicorn_lgbm.txt")
    if txt_path is None:
        return None
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(txt_path))

    class NativeBoosterWrapper:
        def predict_proba(self, x_row: list) -> np.ndarray:
            arr = np.asarray([x_row], dtype=np.float32)
            return booster.predict(arr)[0]

    return NativeBoosterWrapper(), f"lightgbm-native ({txt_path})"


def _load_json_backend(json_arg: Optional[str]):
    json_path = _find_file(json_arg, "unicorn_trees.json")
    if json_path is None:
        return None
    with open(json_path, "r") as f:
        dump = json.load(f)
    num_class = int(dump["num_class"])
    trees = dump["tree_info"]

    class JSONFallbackWrapper:
        def predict_proba(self, x_row: list) -> np.ndarray:
            scores = np.zeros(num_class, dtype=np.float64)
            for t in trees:
                node = t["tree_structure"]
                while "leaf_value" not in node:
                    node = node["left_child"] if x_row[node["split_feature"]] <= node["threshold"] else node["right_child"]
                scores[t["tree_index"] % num_class] += float(node["leaf_value"])
            scores -= np.max(scores)
            exps = np.exp(scores)
            return exps / np.sum(exps)

    return JSONFallbackWrapper(), f"json-fallback ({json_path})"


def load_booster(
    txt_arg: Optional[str],
    json_arg: Optional[str],
    backend: str = "auto",
    c_lib_arg: Optional[str] = None,
    thresholds: Optional[dict] = None,
):
    thresholds = thresholds or DEFAULT_THRESHOLDS

    if backend == "c":
        res = _load_c_backend(c_lib_arg, thresholds)
        if res is None:
            target = c_lib_arg or f"c_engine/{_default_c_lib_name()}"
            raise FileNotFoundError(
                f"C backend requested but shared library not found at '{target}'. "
                "Compile it with build_phase3.py first."
            )
        return res

    if backend == "lgbm":
        res = _load_lgbm_backend(txt_arg)
        if res is None:
            raise FileNotFoundError("LightGBM backend requested but 'unicorn_lgbm.txt' was not found.")
        return res

    if backend == "json":
        res = _load_json_backend(json_arg)
        if res is None:
            raise FileNotFoundError("JSON backend requested but 'unicorn_trees.json' was not found.")
        return res

    # Auto mode: prefer Fixed-Point C -> LightGBM Native -> JSON Fallback
    try:
        res = _load_c_backend(c_lib_arg, thresholds)
        if res is not None:
            return res
    except (ImportError, OSError) as exc:
        print(f"[!] C backend unavailable ({exc}); falling back to Python backend.")

    for loader in (
        lambda: _load_lgbm_backend(txt_arg),
        lambda: _load_json_backend(json_arg),
    ):
        res = loader()
        if res is not None:
            return res

    raise FileNotFoundError(
        "No inference backend found. Place 'c_engine/unicorn.dll', 'models/unicorn_lgbm.txt', "
        "or 'models/unicorn_trees.json' in the project directory."
    )


# ---------------------------------------------------------------------------
# 2. FLOW TRACKER, SUBNET BUCKET & JA4-LITE TLS FINGERPRINTER
# ---------------------------------------------------------------------------

@dataclass
class FlowState:
    initiator: Tuple[str, int]
    start_time: float
    last_active: float
    proto_iana: int
    timestamps: List[float] = field(default_factory=list)
    pkt_sizes: List[int] = field(default_factory=list)
    fwd_pkts: int = 0
    bwd_pkts: int = 0
    seen_syn: bool = False
    seen_psh: bool = False
    seen_rst: bool = False
    seen_fin: bool = False
    tls_fingerprint: Optional[str] = None


class SubnetTokenBucket:
    def __init__(self, capacity: float, refill_rate: float, max_subnets: int = 20_000):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.max_subnets = max_subnets
        self.buckets: OrderedDict[str, Tuple[float, float]] = OrderedDict()

    @staticmethod
    def _to_slash24(ip: str) -> str:
        parts = ip.split(".")
        return f"{parts[0]}.{parts[1]}.{parts[2]}.0/24" if len(parts) == 4 else ip

    def allow(self, src_ip: str, now: float) -> Tuple[bool, str]:
        subnet = self._to_slash24(src_ip)
        tokens, last_ts = self.buckets.get(subnet, (self.capacity, now))
        elapsed = max(0.0, now - last_ts)
        tokens = min(self.capacity, tokens + elapsed * self.refill_rate) - 1.0
        self.buckets[subnet] = (tokens, now)
        self.buckets.move_to_end(subnet)
        if len(self.buckets) > self.max_subnets:
            self.buckets.popitem(last=False)
        return (tokens >= 0.0), subnet


def extract_ja4_lite(payload: bytes) -> Optional[str]:
    if len(payload) < 46 or payload[0] != 0x16 or payload[1] != 0x03 or payload[5] != 0x01:
        return None
    try:
        client_ver = struct.unpack("!H", payload[9:11])[0]
        ver_tag = {0x0303: "t12", 0x0304: "t13", 0x0301: "t10"}.get(client_ver, "t00")
        sid_len = payload[43]
        cs_offset = 44 + sid_len
        if cs_offset + 2 > len(payload):
            return None
        cs_len = struct.unpack("!H", payload[cs_offset : cs_offset + 2])[0]
        cs_start, cs_end = cs_offset + 2, cs_offset + 2 + cs_len
        if cs_end > len(payload) or cs_len % 2 != 0:
            return None
        ciphers = [
            f"{struct.unpack('!H', payload[i:i+2])[0]:04x}"
            for i in range(cs_start, cs_end, 2)
        ]
        ciphers = sorted(c for c in ciphers if not (c[0] == c[2] and c[1] == "a" and c[3] == "a"))
        digest = hashlib.sha256(",".join(ciphers).encode()).hexdigest()[:12]
        return f"{ver_tag}_{len(ciphers):02d}_{digest}"
    except struct.error:
        return None


def build_demo_tls_client_hello(ciphers=(0x1301, 0x1302)) -> bytes:
    cs_bytes = b"".join(struct.pack("!H", c) for c in ciphers)
    body = (
        struct.pack("!H", 0x0304)
        + b"\x00" * 32
        + b"\x00"
        + struct.pack("!H", len(cs_bytes)) + cs_bytes
        + b"\x01\x00"
    )
    handshake = b"\x01" + len(body).to_bytes(3, "big") + body
    return b"\x16\x03\x01" + struct.pack("!H", len(handshake)) + handshake


def canonical_key(src_ip: str, sport: int, dst_ip: str, dport: int, proto_iana: int) -> tuple:
    ep1, ep2 = (src_ip, sport), (dst_ip, dport)
    return (ep1, ep2, proto_iana) if ep1 <= ep2 else (ep2, ep1, proto_iana)


# ---------------------------------------------------------------------------
# 3. UNICORN ENGINE v2.2 (13 FEATURES)
# ---------------------------------------------------------------------------

class UnicornEngineV22:
    def __init__(
        self,
        txt_path: Optional[str] = None,
        json_path: Optional[str] = None,
        schema_path: Optional[str] = None,
        backend: str = "auto",
        c_lib_path: Optional[str] = None,
    ):
        self.thresholds = load_thresholds(schema_path)
        self.model, self.backend = load_booster(
            txt_path,
            json_path,
            backend=backend,
            c_lib_arg=c_lib_path,
            thresholds=self.thresholds,
        )
        self.active_flows: OrderedDict[tuple, FlowState] = OrderedDict()
        self.verdict_cache: OrderedDict[tuple, Tuple[str, float]] = OrderedDict()
        self.subnet_guard = SubnetTokenBucket(SUBNET_BUCKET_CAPACITY, SUBNET_REFILL_RATE)
        self.stats = {
            "total_pkts": 0,
            "cache_hits": 0,
            "deep_inferences": 0,
            "subnet_blocks": 0,
            "tls_blocks": 0,
            "verdicts": {name: 0 for name in CLASS_MAP.values()},
            "ml_latency_ms": [],
        }

    def _evict_stale(self, now: float):
        for table, ttl in ((self.active_flows, FLOW_TTL_SEC), (self.verdict_cache, VERDICT_TTL_SEC)):
            expired = []
            for k, v in table.items():
                ts = v.last_active if isinstance(v, FlowState) else v[1]
                if (now - ts) > ttl:
                    expired.append(k)
                else:
                    break
            for k in expired:
                del table[k]

    def process_packet(
        self,
        src_ip: str,
        dst_ip: str,
        sport: int,
        dport: int,
        proto_iana: int,
        pkt_len: int,
        tcp_flags: int = 0,
        payload: bytes = b"",
        now: Optional[float] = None,
    ) -> Tuple[str, str]:
        now = now if now is not None else time.time()
        self.stats["total_pkts"] += 1

        if self.stats["total_pkts"] % CLEANUP_INTERVAL_PKTS == 0:
            self._evict_stale(now)

        # Layer 1: /24 Subnet Token Bucket
        ok, subnet = self.subnet_guard.allow(src_ip, now)
        if not ok:
            self.stats["subnet_blocks"] += 1
            return "DROP", f"SUBNET_RATE_LIMIT ({subnet})"

        # Layer 2: O(1) Bidirectional 5-Tuple Verdict Cache
        key = canonical_key(src_ip, sport, dst_ip, dport, proto_iana)
        if key in self.verdict_cache:
            label, ts = self.verdict_cache[key]
            if (now - ts) <= VERDICT_TTL_SEC:
                self.verdict_cache.move_to_end(key)
                self.stats["cache_hits"] += 1
                return ("ALLOW" if label == "BENIGN" else "DROP"), f"CACHE_HIT ({label})"
            del self.verdict_cache[key]

        # Layer 3: Bidirectional Flow Accumulator
        if key not in self.active_flows:
            if len(self.active_flows) >= MAX_ACTIVE_FLOWS:
                self.active_flows.popitem(last=False)
            self.active_flows[key] = FlowState(
                initiator=(src_ip, sport),
                start_time=now,
                last_active=now,
                proto_iana=proto_iana,
            )

        flow = self.active_flows[key]
        self.active_flows.move_to_end(key)
        flow.timestamps.append(now)
        flow.last_active = now
        flow.pkt_sizes.append(pkt_len)

        if proto_iana == 6:  # Standard TCP flags: FIN=0x01, SYN=0x02, RST=0x04, PSH=0x08
            if tcp_flags & 0x02:
                flow.seen_syn = True
            if tcp_flags & 0x08:
                flow.seen_psh = True
            if tcp_flags & 0x04:
                flow.seen_rst = True
            if tcp_flags & 0x01:
                flow.seen_fin = True
            if flow.tls_fingerprint is None and dport == 443 and payload:
                fp = extract_ja4_lite(payload)
                if fp:
                    flow.tls_fingerprint = fp
                    if fp in MALICIOUS_TLS_FINGERPRINTS:
                        self.stats["tls_blocks"] += 1
                        self._cache_verdict(key, "MALICIOUS_TLS", now)
                        del self.active_flows[key]
                        return "DROP", f"JA4_MATCH ({fp})"

        if (src_ip, sport) == flow.initiator:
            flow.fwd_pkts += 1
        else:
            flow.bwd_pkts += 1

        if len(flow.timestamps) < MIN_PKTS_FOR_INFERENCE:
            return "ALLOW", "ACCUMULATING"

        # Layer 4: 13-Feature Vector Extraction & Confidence-Gated Inference
        x_row = self._extract_13_features(flow)
        self.stats["deep_inferences"] += 1

        t_inf = time.perf_counter()
        probs = self.model.predict_proba(x_row)
        self.stats["ml_latency_ms"].append((time.perf_counter() - t_inf) * 1000.0)

        pred_cls = max(range(len(probs)), key=probs.__getitem__)
        conf = float(probs[pred_cls])

        if pred_cls != 0 and conf < self.thresholds.get(pred_cls, 0.60):
            final_cls = 0
            reason = f"GATED_ALLOW (raw={CLASS_MAP[pred_cls]}@{conf:.2f})"
        else:
            final_cls = pred_cls
            reason = f"ML_INFERENCE ({CLASS_MAP[final_cls]}@{conf:.2f})"

        label = CLASS_MAP[final_cls]
        self.stats["verdicts"][label] += 1
        self._cache_verdict(key, label, now)
        del self.active_flows[key]

        return ("ALLOW" if final_cls == 0 else "DROP"), reason

    def _extract_13_features(self, flow: FlowState) -> list:
        dur = max(1e-6, flow.last_active - flow.start_time)
        tot_pkts = flow.fwd_pkts + flow.bwd_pkts
        sizes = np.array(flow.pkt_sizes, dtype=np.float64)
        tot_bytes = float(np.sum(sizes))

        fwd_bwd_ratio = flow.fwd_pkts / (flow.bwd_pkts + 1.0)
        pkt_rate = min(tot_pkts / dur, 1e9)
        byte_rate = min(tot_bytes / dur, 1e9)
        avg_pkt_size = float(np.mean(sizes))
        max_pkt_size = float(np.max(sizes))
        pkt_len_std = float(np.std(sizes, ddof=1)) if sizes.size >= 2 else 0.0

        ts = np.array(flow.timestamps, dtype=np.float64)
        iats = np.diff(ts)
        mean_iat = float(np.mean(iats)) if iats.size > 0 else 0.0
        iat_std = float(np.std(iats, ddof=1)) if iats.size >= 2 else 0.0

        flags_mask = (
            (1.0 if flow.seen_syn else 0.0)
            + (2.0 if flow.seen_psh else 0.0)
            + (4.0 if flow.seen_rst else 0.0)
            + (8.0 if flow.seen_fin else 0.0)
        )

        return [
            dur, float(flow.fwd_pkts), float(flow.bwd_pkts), fwd_bwd_ratio,
            pkt_rate, byte_rate, avg_pkt_size, max_pkt_size, pkt_len_std,
            mean_iat, iat_std, flags_mask, float(flow.proto_iana),
        ]

    def _cache_verdict(self, key: tuple, label: str, now: float):
        if len(self.verdict_cache) >= MAX_VERDICT_CACHE:
            self.verdict_cache.popitem(last=False)
        self.verdict_cache[key] = (label, now)


# ---------------------------------------------------------------------------
# 4. AUTOMATED 5-SCENARIO VERIFICATION SUITE
# ---------------------------------------------------------------------------

def run_test_suite(
    txt_path: Optional[str],
    json_path: Optional[str],
    schema_path: Optional[str],
    backend: str = "auto",
    c_lib_path: Optional[str] = None,
):
    engine = UnicornEngineV22(txt_path, json_path, schema_path, backend=backend, c_lib_path=c_lib_path)
    print(f"[*] Loaded backend: {engine.backend}")
    print(f"[*] Active thresholds: {engine.thresholds}\n")
    t0 = time.time()

    # Test 1: Benign Bidirectional HTTPS Stream
    t = t0
    ml_res = None
    benign_sizes = [66, 66, 517, 1420, 1420, 310, 1420, 1420, 220, 1420, 1420, 66]
    benign_gaps  = [0.02, 0.04, 0.09, 0.14, 0.08, 0.21, 0.05, 0.17, 0.11, 0.06, 0.15, 0.09]
    for i, (sz, gap) in enumerate(zip(benign_sizes, benign_gaps)):
        t += gap
        flags = 0x02 if i == 0 else (0x12 if i == 1 else 0x18)
        if i % 2 == 0:
            act, rsn = engine.process_packet("10.0.0.5", "172.217.1.1", 51200, 443, 6, sz, flags, b"", t)
        else:
            act, rsn = engine.process_packet("172.217.1.1", "10.0.0.5", 443, 51200, 6, sz, flags, b"", t)
        if "ML_INFERENCE" in rsn or "GATED_ALLOW" in rsn:
            ml_res = (act, rsn)
    print(f"[Test 1] Benign HTTPS Stream      | ML: {ml_res} | Final: {(act, rsn)}")

    # Test 2: High-Rate TCP SYN Scan
    t = t0
    ml_res = None
    for _ in range(30):
        t += 0.0004
        act, rsn = engine.process_packet("192.168.1.99", "10.0.0.1", 4444, 80, 6, 54, 0x02, b"", t)
        if "ML_INFERENCE" in rsn or "GATED_ALLOW" in rsn:
            ml_res = (act, rsn)
    print(f"[Test 2] TCP SYN Scan / Flood     | ML: {ml_res} | Final: {(act, rsn)}")

    # Test 3: Volumetric UDP DDoS
    t = t0
    ml_res = None
    for _ in range(15):
        t += 0.001
        act, rsn = engine.process_packet("192.168.1.77", "10.0.0.1", 5555, 80, 17, 60, 0, b"", t)
        if "ML_INFERENCE" in rsn or "GATED_ALLOW" in rsn:
            ml_res = (act, rsn)
    print(f"[Test 3] Volumetric UDP DDoS      | ML: {ml_res} | Final: {(act, rsn)}")

    # Test 4: Malicious TLS 1.3 ClientHello (instant 1st-packet JA4-lite DROP)
    demo_hello = build_demo_tls_client_hello()
    act, rsn = engine.process_packet("198.51.100.12", "10.0.0.1", 60123, 443, 6, 180, 0x18, demo_hello, t0 + 1.0)
    print(f"[Test 4] Malicious TLS 1.3 (JA4)  | Instant: {(act, rsn)}")

    # Test 5: IP-Rotating Distributed Subnet Flood
    t = t0 + 5.0
    for i in range(240):
        act, rsn = engine.process_packet(
            f"203.0.113.{(i % 240) + 1}", "10.0.0.1", 10000 + i, 80, 6, 54, 0x02, b"", t + i * 0.0001
        )
        if act == "DROP":
            print(f"[Test 5] IP-Rotating Subnet Flood | Tripped at pkt #{i}: {(act, rsn)}")
            break

    lats = engine.stats["ml_latency_ms"]
    avg_ms = float(np.mean(lats)) if lats else 0.0
    print("\n=== TELEMETRY ===")
    print(f"  total_pkts:      {engine.stats['total_pkts']}")
    print(f"  cache_hits:      {engine.stats['cache_hits']}")
    print(f"  deep_inferences: {engine.stats['deep_inferences']} (avg {avg_ms:.3f} ms / {avg_ms * 1000.0:.1f} us/flow)")
    print(f"  subnet_blocks:   {engine.stats['subnet_blocks']}")
    print(f"  tls_blocks:      {engine.stats['tls_blocks']}")
    print(f"  verdicts:        {engine.stats['verdicts']}")


def run_live(
    txt_path: Optional[str],
    json_path: Optional[str],
    schema_path: Optional[str],
    iface: str,
    backend: str = "auto",
    c_lib_path: Optional[str] = None,
):
    from scapy.all import sniff, IP, TCP, UDP

    engine = UnicornEngineV22(txt_path, json_path, schema_path, backend=backend, c_lib_path=c_lib_path)
    print(f"[*] Loaded backend: {engine.backend}")
    print(f"[*] Listening on {iface} (Ctrl+C to stop)...")

    def on_pkt(pkt):
        if not pkt.haslayer(IP):
            return
        ip = pkt[IP]
        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            act, rsn = engine.process_packet(
                ip.src, ip.dst, tcp.sport, tcp.dport, 6, len(pkt), int(tcp.flags), bytes(tcp.payload)
            )
        elif pkt.haslayer(UDP):
            udp = pkt[UDP]
            act, rsn = engine.process_packet(
                ip.src, ip.dst, udp.sport, udp.dport, 17, len(pkt), 0, bytes(udp.payload)
            )
        else:
            return
        if act == "DROP":
            print(f"[DROP] {ip.src} -> {ip.dst} | {rsn}")

    sniff(iface=iface, prn=on_pkt, store=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Unicorn Engine v2.2")
    p.add_argument(
        "--backend",
        choices=("auto", "c", "lgbm", "json"),
        default="auto",
        help="Inference backend: auto (C -> LightGBM -> JSON), c, lgbm, or json",
    )
    p.add_argument("--c-lib", default=None, help="Path to compiled Phase 3 library (unicorn.dll / libunicorn.so)")
    p.add_argument("--txt", default=None, help="Path to unicorn_lgbm.txt")
    p.add_argument("--json", default=None, help="Fallback path to unicorn_trees.json")
    p.add_argument("--schema", default=None, help="Path to feature_schema.json")
    p.add_argument("--live", action="store_true", help="Attach to live network interface via Scapy")
    p.add_argument("--iface", default="eth0")
    args = p.parse_args()

    if args.live:
        run_live(args.txt, args.json, args.schema, args.iface, backend=args.backend, c_lib_path=args.c_lib)
    else:
        run_test_suite(args.txt, args.json, args.schema, backend=args.backend, c_lib_path=args.c_lib)
