"""Adversarial regression suite verifying fixes for Audit Findings ED1-ED6."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from c_engine.c_backend import UnicornCBackend, quantize_feature_i64, INT64_MAX_SAFE, INT64_MIN_SAFE
from unicorn_engine_v22 import (
    UnicornEngineV22,
    SubnetTokenBucket,
    FEATURE_NAMES,
    build_demo_tls_client_hello,
    extract_ja4,
    load_and_validate_schema,
)


def test_ed1_schema_validation():
    thresholds = load_and_validate_schema(str(ROOT / "models" / "feature_schema.json"))
    assert thresholds == {1: 0.50, 2: 0.60, 3: 0.70, 4: 0.55}

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump({"features": FEATURE_NAMES[:11]}, tmp)
        bad_path = tmp.name
    try:
        try:
            load_and_validate_schema(bad_path)
            raise AssertionError("Stale 11-feature schema should raise ValueError")
        except ValueError as e:
            assert "Schema feature mismatch" in str(e)
    finally:
        Path(bad_path).unlink(missing_ok=True)
    print("[PASS] ED1: 13-feature schema verified & stale schema rejected")


def test_ed2_non_finite_handling():
    assert quantize_feature_i64(float("inf")) == INT64_MAX_SAFE
    assert quantize_feature_i64(float("-inf")) == INT64_MIN_SAFE
    try:
        quantize_feature_i64(float("nan"))
        raise AssertionError("NaN should raise ValueError")
    except ValueError:
        pass

    lib_name = "unicorn.dll" if sys.platform == "win32" else "libunicorn.so"
    cb = UnicornCBackend(ROOT / "c_engine" / lib_name)
    _, lbl, conf, _ = cb.predict_flow([float("inf")] * 13)
    assert lbl == "BRUTE_FORCE" and abs(conf - 0.878612) < 1e-4, f"Got {lbl}@{conf}"
    print(f"[PASS] ED2: +inf routes right matching LightGBM ({lbl}@{conf:.6f}); NaN rejected")


def test_ed3_token_bucket_no_negative_debt():
    bucket = SubnetTokenBucket(capacity=200.0, refill_rate=40.0)
    t0 = 1000.0
    allowed_cnt = 0
    denied_cnt = 0
    for _ in range(100_000):
        ok, _ = bucket.allow_ip("203.0.113.5", t0)
        if ok:
            allowed_cnt += 1
        else:
            denied_cnt += 1
    assert allowed_cnt == 200 and denied_cnt == 99_800
    tokens_after, _ = bucket.buckets["203.0.113.0/24"]
    assert tokens_after >= 0.0, f"Negative token debt accumulated: {tokens_after}"

    ok_1s, _ = bucket.allow_ip("203.0.113.99", t0 + 1.0)
    assert ok_1s, "Victim /24 remained locked out 1s after flood ended!"
    print("[PASS] ED3: 100k-pkt flood clamped at 0 tokens; /24 recovers immediately after 1s")


def test_ed4_ja4_does_not_block_normal_tls13():
    engine = UnicornEngineV22(backend="c")
    normal_tls13 = build_demo_tls_client_hello(ciphers=(0x1301, 0x1302), sni="example.com", alpn="h2")
    fp = extract_ja4(normal_tls13)
    assert fp is not None and fp.startswith("t13d0204h2_"), f"Unexpected JA4: {fp}"
    act, rsn = engine.process_packet("198.51.100.12", "10.0.0.1", 60123, 443, 6, 180, 0x18, normal_tls13, 1000.0)
    assert act == "ALLOW", f"Normal TLS 1.3 client was falsely blocked: {(act, rsn)}"
    print(f"[PASS] ED4: Spec-aligned JA4 ({fp}) computed; normal TLS 1.3 allowed by default")


def test_ed5_benign_cache_cannot_be_hijacked():
    engine = UnicornEngineV22(backend="c")
    t = 1000.0
    benign_sizes = [66, 66, 517, 1420, 1420, 310, 1420, 1420, 220, 1420, 1420, 66]
    benign_gaps  = [0.02, 0.04, 0.09, 0.14, 0.08, 0.21, 0.05, 0.17, 0.11, 0.06, 0.15, 0.09]
    for i, (sz, gap) in enumerate(zip(benign_sizes, benign_gaps)):
        t += gap
        flags = 0x02 if i == 0 else (0x12 if i == 1 else 0x18)
        if i % 2 == 0:
            act, rsn = engine.process_packet("10.0.0.5", "172.217.1.1", 51200, 443, 6, sz, flags, b"", t)
        else:
            act, rsn = engine.process_packet("172.217.1.1", "10.0.0.5", 443, 51200, 6, sz, flags, b"", t)
    assert act == "ALLOW" and "CACHE_HIT" in rsn

    # Exploit A: 150 oversized SYN packets smuggled on cached BENIGN 5-tuple
    drops_1500 = sum(
        1 for _ in range(150)
        if engine.process_packet("10.0.0.5", "172.217.1.1", 51200, 443, 6, 1500, 0x02, b"", (t := t + 0.0004))[0] == "DROP"
    )
    assert drops_1500 == 150, f"Expected 150/150 dropped, got {drops_1500}"

    # Exploit B: normal-sized 54-byte SYN flood smuggled on cached BENIGN 5-tuple
    engine2 = UnicornEngineV22(backend="c")
    t = 2000.0
    for i, (sz, gap) in enumerate(zip(benign_sizes, benign_gaps)):
        t += gap
        flags = 0x02 if i == 0 else (0x12 if i == 1 else 0x18)
        if i % 2 == 0:
            engine2.process_packet("10.0.0.5", "172.217.1.1", 51200, 443, 6, sz, flags, b"", t)
        else:
            engine2.process_packet("172.217.1.1", "10.0.0.5", 443, 51200, 6, sz, flags, b"", t)
    drops_54 = sum(
        1 for _ in range(150)
        if engine2.process_packet("10.0.0.5", "172.217.1.1", 51200, 443, 6, 54, 0x02, b"", (t := t + 0.0004))[0] == "DROP"
    )
    assert drops_54 >= 140, f"Expected smuggled 54B SYN flood invalidated & dropped, got {drops_54}/150"
    print(f"[PASS] ED5: Cache-smuggling blocked (1500B SYN: {drops_1500}/150 dropped; 54B SYN: {drops_54}/150 dropped)")


def test_ed6_oversized_syn_and_tuple_rotation():
    engine = UnicornEngineV22(backend="c")
    t = 1000.0
    for i in range(6):
        t += 0.0004
        act, rsn = engine.process_packet("192.168.50.10", "10.0.0.1", 5000, 80, 6, 1500, 0x02, b"", t)
        assert act == "DROP" and "PROTO_ANOMALY" in rsn, f"Pkt {i+1} not dropped: {(act, rsn)}"

    t = 2000.0
    tripped = False
    for flow_idx in range(30):
        for _ in range(5):
            t += 0.0005
            act, rsn = engine.process_packet("192.168.50.20", "10.0.0.1", 20000 + flow_idx, 80, 6, 54, 0x02, b"", t)
            if act == "DROP" and "SRC_FLOW_RATE_LIMIT" in rsn:
                tripped = True
                break
        if tripped:
            break
    assert tripped, "5-packet tuple rotation evaded SRC_FLOW_RATE_LIMIT"
    print("[PASS] ED6: 1500B SYN dropped on pkt #1; 5-pkt tuple rotation tripped SRC_FLOW_RATE_LIMIT")


if __name__ == "__main__":
    test_ed1_schema_validation()
    test_ed2_non_finite_handling()
    test_ed3_token_bucket_no_negative_debt()
    test_ed4_ja4_does_not_block_normal_tls13()
    test_ed5_benign_cache_cannot_be_hijacked()
    test_ed6_oversized_syn_and_tuple_rotation()
    print("\nALL AUDIT REGRESSION TESTS (ED1-ED6) PASSED.")