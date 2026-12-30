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

DEFAULT_THRESHOLDS = (0.0, 0.50, 0.60, 0.70, 0.55)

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


def quantize_feature_i64(val: float, reject_nan: bool = True) -> int:
    """
    Quantize a float feature to fixed-point int64 (scale=1e6) matching LightGBM's
    ordering semantics for +/-inf:
      - +inf -> INT64_MAX_SAFE (routes right on every split threshold)
      - -inf -> INT64_MIN_SAFE (routes left on every split threshold)
      - NaN  -> raises ValueError when reject_nan=True (fixed-point int64 has no NaN/default_left bit)
    Note: Fixed-point quantization at 1e-6 resolution can shift split outcomes for inputs
    within 1e-6 of a learned threshold compared to float64 LightGBM.
    """
    v = float(val)
    if math.isnan(v):
        if reject_nan:
            raise ValueError("NaN feature value is unsupported by fixed-point int64 backend")
        return 0
    if math.isinf(v):
        return INT64_MAX_SAFE if v > 0.0 else INT64_MIN_SAFE

    max_unscaled = INT64_MAX_SAFE / SCALE
    min_unscaled = INT64_MIN_SAFE / SCALE
    if v >= max_unscaled:
        return INT64_MAX_SAFE
    if v <= min_unscaled:
        return INT64_MIN_SAFE
    return int(round(v * SCALE))


class UnicornCBackend:
    """Drop-in fixed-point C inference backend backed by unicorn.dll / libunicorn.so."""

    def __init__(
        self,
        lib_path: str | Path = "c_engine/unicorn.dll",
        thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
        warmup: bool = True,
        reject_nan: bool = True,
    ) -> None:
        resolved = Path(lib_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Unicorn C library not found: {resolved}")
        if len(thresholds) != 5:
            raise ValueError(f"Expected 5 class thresholds, got {len(thresholds)}")

        self.lib_path = resolved
        self.reject_nan = reject_nan
        self._lib = ctypes.CDLL(str(resolved))

        self._predict_gated = self._lib.unicorn_predict_gated
        self._predict_gated.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._predict_gated.restype = ctypes.c_int

        self._thresh_buf = (ctypes.c_double * 5)(*(float(t) for t in thresholds))
        self._tls = threading.local()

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
        if len(features) != 13:
            raise ValueError(f"Expected 13 features, got {len(features)}")

        feat_buf, prob_buf = self._get_buffers()
        q = quantize_feature_i64
        reject_nan = self.reject_nan
        for i in range(13):
            feat_buf[i] = q(features[i], reject_nan=reject_nan)

        cls_id = int(self._predict_gated(feat_buf, self._thresh_buf, prob_buf))
        probs = [prob_buf[0], prob_buf[1], prob_buf[2], prob_buf[3], prob_buf[4]]
        return cls_id, CLASS_MAP[cls_id], probs[cls_id], probs

    def predict_batch(
        self, rows: Iterable[Sequence[float]]
    ) -> list[Tuple[int, str, float, list[float]]]:
        return [self.predict_flow(row) for row in rows]