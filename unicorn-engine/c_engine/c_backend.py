"""Thread-safe, zero-allocation ctypes wrapper for Unicorn Phase 3 C Engine."""

from __future__ import annotations

import ctypes
import math
import threading
from pathlib import Path
from typing import Iterable, Sequence, Tuple

SCALE = 1_000_000
INT64_MAX_SAFE = (1 << 62) - 1
INT64_MIN_SAFE = -(1 << 62)

CLASS_MAP = {
    0: "BENIGN",
    1: "VOLUMETRIC_DDOS",
    2: "RECONNAISSANCE",
    3: "INJECTION",
    4: "BRUTE_FORCE",
}

# Match the v2.2 confidence-gating thresholds:
# [BENIGN, VOLUMETRIC_DDOS, RECONNAISSANCE, INJECTION, BRUTE_FORCE]
DEFAULT_THRESHOLDS = (0.0, 0.50, 0.60, 0.70, 0.55)

# Exact 13-feature order expected by unicorn_model.h:
FEATURE_NAMES = (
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
)


class UnicornCBackend:
    """Drop-in fixed-point C inference backend backed by unicorn.dll / libunicorn.so."""

    def __init__(
        self,
        lib_path: str | Path = "c_engine/unicorn.dll",
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
        warmup: bool = True,
    ) -> None:
        resolved = Path(lib_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Unicorn C library not found: {resolved}")
        if len(thresholds) != 5:
            raise ValueError(f"Expected 5 class thresholds, got {len(thresholds)}")

        self.lib_path = resolved
        self._lib = ctypes.CDLL(str(resolved))

        self._predict_gated = self._lib.unicorn_predict_gated
        self._predict_gated.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._predict_gated.restype = ctypes.c_int

        # Read-only after init; safe to share across threads
        self._thresh_buf = (ctypes.c_double * 5)(*(float(t) for t in thresholds))
        # Per-thread reusable scratch buffers (thread-safe + zero per-flow allocs)
        self._tls = threading.local()

        # Pre-fault all 4 KB pages of the 1.3 MB .rdata node table & warm I-cache/TLS
        if warmup:
            zero_vec = (0.0,) * 13
            for _ in range(3):
                self.predict_flow(zero_vec)

    def _get_buffers(self):
        feat_buf = getattr(self._tls, "feat_buf", None)
        if feat_buf is None:
            feat_buf = (ctypes.c_int64 * 13)()
            prob_buf = (ctypes.c_double * 5)()
            self._tls.feat_buf = feat_buf
            self._tls.prob_buf = prob_buf
        else:
            prob_buf = self._tls.prob_buf
        return feat_buf, prob_buf

    def predict_flow(
        self, features: Sequence[float]
    ) -> Tuple[int, str, float, list[float]]:
        """
        Classify a single 13-feature flow vector.

        Returns:
            (class_id, class_label, confidence, probs_list)
        """
        if len(features) != 13:
            raise ValueError(f"Expected 13 features, got {len(features)}")

        feat_buf, prob_buf = self._get_buffers()
        isfinite = math.isfinite
        scale = SCALE
        hi = INT64_MAX_SAFE
        lo = INT64_MIN_SAFE

        for i in range(13):
            v = float(features[i])
            if not isfinite(v):
                v = 0.0
            scaled = int(round(v * scale))
            if scaled > hi:
                scaled = hi
            elif scaled < lo:
                scaled = lo
            feat_buf[i] = scaled

        cls_id = int(self._predict_gated(feat_buf, self._thresh_buf, prob_buf))
        probs = [prob_buf[0], prob_buf[1], prob_buf[2], prob_buf[3], prob_buf[4]]
        return cls_id, CLASS_MAP[cls_id], probs[cls_id], probs

    def predict_batch(
        self, rows: Iterable[Sequence[float]]
    ) -> list[Tuple[int, str, float, list[float]]]:
        """Classify multiple 13-feature vectors sequentially using reused buffers."""
        return [self.predict_flow(row) for row in rows]


if __name__ == "__main__":
    import time

    backend = UnicornCBackend("c_engine/unicorn.dll")
    # Quick smoke test: TCP SYN flood profile (6 packets, 54 bytes, 0.4ms IAT, SYN=1, TCP=6)
    syn_vec = [0.002, 6.0, 0.0, 6.0, 3000.0, 162000.0, 54.0, 54.0, 0.0, 0.0004, 0.0, 1.0, 6.0]
    cls_id, label, conf, probs = backend.predict_flow(syn_vec)
    print(f"[Smoke] {label} ({conf:.4f}) | probs={[round(p, 4) for p in probs]}")

    for _ in range(200):
        backend.predict_flow(syn_vec)
    t0 = time.perf_counter()
    for _ in range(5000):
        backend.predict_flow(syn_vec)
    us = (time.perf_counter() - t0) * 1e6 / 5000.0
    print(f"[Bench] 5,000 flows via UnicornCBackend: {us:.2f} us/flow")