[edge_shield_readme.md](https://github.com/user-attachments/files/37001836/edge_shield_readme.md)
# Edge Shield / Unicorn Engine (v2.2.1): Stateful Fixed-Point Network Defense

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-native%20text-brightgreen.svg)
![C](https://img.shields.io/badge/C-fixed--point%20int64-lightgrey.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Edge Shield (Unicorn Engine v2.2.1)** is a stateful, payload-agnostic network intrusion detection and filtering engine for edge routers and IoT gateways. Evolving from the original single-dataset bounded Decision Tree prototype, v2.2.1 combines deterministic L3/L4 protocol guards, a re-validated 5-tuple verdict cache, spec-aligned JA4 TLS fingerprinting, and a 5-class LightGBM model transpiled into a standalone zero-float `int64_t` C library.

---

## Architecture Overview

Packets pass through a multi-layer pipeline designed to drop obvious abuse deterministically in $O(1)$ before invoking multi-class ML inference on 13 L3/L4 flow metadata features:

1. **Layer 1 — Non-Negative `/24` Subnet Token Bucket:** Enforces per-subnet rate limits (capacity `200`, refill `40` tokens/s, `20,000`-subnet bounded LRU). Denied packets clamp at `0.0` tokens rather than accumulating negative debt, preventing post-flood lockouts of hosts behind shared `/24` NAT gateways.
2. **Layer 1.5 — Deterministic L4 Protocol & Tuple-Rotation Guards:**
   * Drops oversized pure TCP `SYN` packets (`> 256 B`) on packet #1 before flow allocation.
   * Applies a per-source-IP new-flow token bucket (capacity `20` flows, refill `5` flows/s) to bound rapid 5-tuple rotation below the 6-packet ML window.
3. **Layer 2 — $O(1)$ Bidirectional 5-Tuple Verdict Cache with Re-Validation:** Caches flow verdicts for `30 s` (`50,000`-entry LRU) under canonical bidirectional keys. Cached malicious verdicts drop immediately; cached `BENIGN` flows enforce a `64`-packet re-validation budget and immediately invalidate on pure-`SYN` violations over established TCP flows to prevent allowed-flow tunneling.
4. **Layer 3 — Bidirectional Flow Accumulator & Configurable JA4 TLS Hook:** Tracks up to `50,000` concurrent flows (`30 s` TTL) across a `6`-packet observation window. On port `443`, extracts a spec-aligned JA4 fingerprint (`t{ver}{sni}{c_cnt}{e_cnt}{alpn}_{c_hash}_{e_hash}`) from TLS ClientHello records (including `supported_versions`, SNI, ALPN, non-GREASE ciphers, extensions, and signature algorithms). The default blocklist is **empty** so standard TLS 1.3 stacks are never falsely blocked; operators supply explicit IoC hashes via configuration.
5. **Layer 4 — Schema-Validated Confidence-Gated Inference:** Strictly validates `models/feature_schema.json` on startup (exact 13-feature order and class thresholds) before scoring flows across 5 classes with a 900-tree LightGBM ensemble transpiled to fixed-point C (`1e6` integer scale). Low-confidence attack predictions fall back to `GATED_ALLOW` (`BENIGN`) using per-class thresholds (`VOLUMETRIC_DDOS: 0.50`, `RECONNAISSANCE: 0.60`, `INJECTION: 0.70`, `BRUTE_FORCE: 0.55`).

**Locked 13-Feature Vector (`models/feature_schema.json`):**
`flow_duration`, `fwd_pkts`, `bwd_pkts`, `fwd_bwd_ratio`, `packet_rate`, `byte_rate`, `avg_pkt_size`, `max_pkt_size`, `pkt_len_std`, `mean_iat`, `iat_std`, `tcp_flags_mask`, `protocol_flag`.

---

## Benchmarks & Fixed-Point Parity

### 1. Native C Compilation & Latency

`build_phase3.py` transpiles `models/unicorn_lgbm.txt` (`4,568 KB`) into a flat, 16-byte-aligned `UnicornNode` table (`c_engine/unicorn_model.h`: **900 trees**, **83,610 nodes**, `UNICORN_MAX_DEPTH = 8`, **`1,306.4 KB`** read-only static table) and compiles a shared library linked only against the OS C runtime.

| Measurement | Backend | Observed Latency / Flow | Notes |
| :--- | :--- | :---: | :--- |
| **Pure C Tight Loop (100k flows, `-O3`)** | `bench_unicorn` | **11.8 – 19.7 µs** | `15.18 µs` (`65.9k flows/s`) on Windows x86_64; `11.8 – 19.7 µs` on Linux VM |
| **Python Wrapper Warm Loop (5k flows)** | `c_engine/c_backend.py` (`ctypes`) | **44.25 µs** | ~`22.6k flows/s` single-core with thread-local reusable buffers |
| **Python LightGBM Median (500 flows)** | `models/unicorn_lgbm.txt` | 161.4 µs | Native LightGBM booster without pickle/sklearn wrapper |
| **5-Scenario Suite (3 cold-branch ML flows)** | C vs. LightGBM | **98.8 – 513 µs** vs. 364.6 – 3,081 µs | Startup page pre-fault eliminates cold DLL paging spikes |

### 2. Fixed-Point C vs. Float64 LightGBM Parity

Because the C engine quantizes continuous features and split thresholds to `int64_t` at $10^{-6}$ resolution (`floor(threshold * 1e6)`), it is **not bit-identical** to float64 LightGBM on boundary inputs:

* **Built-in synthetic parity suite (`build_phase3.py`, 500 flows):** `500/500` class agreement (`max Δp ≈ 0.000016` on the seeded test generator; `2000/2000` class agreement with `max Δp ≈ 0.0474` when expanded to 2,000 flows).
* **Wide out-of-distribution stress test (5,000 flows):** Rare boundary flips occur when inputs land within $10^{-6}$ of a split threshold (~`2/5000` or `0.04%` class mismatches; `max Δp ≈ 0.12`).
* **Non-finite inputs:** `c_backend.py` maps `+inf` to `INT64_MAX_SAFE` (routing right on all splits, matching LightGBM's `BRUTE_FORCE@0.878612`) and `-inf` to `INT64_MIN_SAFE`; `NaN` raises `ValueError` rather than silently coercing to `0.0`.

---

## Offline Training Metrics (External Datasets)

The shipped model (`models/unicorn_lgbm.txt`) was trained externally on Kaggle across **2,226,041 raw flow records** harmonized from four public datasets (**CICIoT2023**, **Bot-IoT**, **CIC-IDS-2017**, and **CSE-CIC-IDS-2018**) into a cleaned, class-capped matrix of **774,025 flows**, evaluated on a **20% stratified holdout split (154,805 flows)**:

| Class | Precision (Gated) | Recall (Gated) | F1-Score (Gated) | Holdout Support |
| :--- | :---: | :---: | :---: | :---: |
| `BENIGN` | 0.97 | 0.98 | 0.97 | 50,000 |
| `VOLUMETRIC_DDOS` | 1.00 | 1.00 | 1.00 | 50,000 |
| `RECONNAISSANCE` | 0.95 | 0.97 | 0.96 | 32,461 |
| `INJECTION` | 0.77 | 0.07 | 0.14 | 734 |
| `BRUTE_FORCE` | 1.00 | 0.96 | 0.98 | 21,610 |
| **Overall / Macro Avg** | **0.94** | **0.80** | **0.81** *(Acc: 0.98)* | **154,805** |

* **Benign FPR:** `2.06%` gated (`48,970 / 50,000` benign flows allowed) vs. `2.97%` raw argmax.
* **`INJECTION` nuance:** Without payload DPI, automated SQLi/XSS scanners resemble fast HTTP recon at L3/L4. On holdout, `409/734` Injection flows were classified as `RECONNAISSANCE`, `55` as `INJECTION`, and `3` as `BRUTE_FORCE` (`467/734` or `63.6%` dropped across attack classes; `0/50,000` benign flows falsely flagged as Injection).
* **Reproducibility note:** The four source datasets are multi-gigabyte external archives and are **not** bundled in this repository; re-running the 154,805-flow holdout evaluation requires downloading those datasets externally. Local verification without external CSVs is covered by the 5-scenario suite and `tests/test_audit_regressions.py`.

---

## Repository Structure

```text
Edge_Shield/
├── README.md
└── unicorn-engine/
    ├── unicorn_engine_v22.py         # Hardened v2.2.1 4-layer engine, 5-scenario suite & live sniffer
    ├── build_phase3.py               # LightGBM -> fixed-point int64 C transpiler, compiler & parity check
    ├── c_engine/
    │   ├── unicorn_model.h           # Generated zero-float 16-byte node table (900 trees, 83,610 nodes)
    │   ├── unicorn_lib.c             # Shared library exports (unicorn_predict_raw, unicorn_predict_gated)
    │   ├── bench_unicorn.c           # Standalone 100k-flow pure-C latency benchmark
    │   ├── c_backend.py              # Thread-safe ctypes wrapper (pre-faulted, +/-inf safe, NaN-strict)
    │   ├── unicorn.dll               # Prebuilt Windows x86_64 UCRT standalone library
    │   └── bench_unicorn.exe         # Prebuilt Windows x86_64 benchmark binary
    ├── models/
    │   ├── unicorn_lgbm.txt          # Native LightGBM text booster (13 features, 900 trees)
    │   └── feature_schema.json       # Validated 13-feature schema & per-class gating thresholds
    └── tests/
        └── test_audit_regressions.py # Adversarial regression suite (ED1-ED6)
```

---

## Quick Start

### 1. Install Dependencies

```bash
cd unicorn-engine
pip install numpy lightgbm
# Optional (required only for --live packet capture):
pip install scapy
```

### 2. Compile the C Library on Linux / macOS

Windows x86_64 ships with a prebuilt `c_engine/unicorn.dll`. On **Linux or macOS**, compile `libunicorn.so` / `libunicorn.dylib` once before running `--backend c` or `auto` (otherwise `auto` falls back to `lightgbm-native`):

```bash
# Automatic transpile + compile + 500-flow parity check:
python build_phase3.py

# Or compile directly from the shipped C source on Linux:
gcc -O3 -shared -fPIC -std=c99 c_engine/unicorn_lib.c -lm -o c_engine/libunicorn.so
```

### 3. Run Verification & Adversarial Regression Tests

```bash
# 5-scenario pipeline verification (Fixed-Point C and Native LightGBM)
python unicorn_engine_v22.py --backend c
python unicorn_engine_v22.py --backend lgbm

# Audit regression suite (schema lock, +/-inf/NaN, token clamping, JA4, cache hijacking, SYN/rotation)
python tests/test_audit_regressions.py
```

### 4. Passive Live Interface Monitoring

```bash
# Linux / macOS (requires root or CAP_NET_RAW)
sudo python unicorn_engine_v22.py --live --iface eth0 --backend c

# Windows (requires Npcap + elevated terminal)
python unicorn_engine_v22.py --live --iface "Wi-Fi" --backend c
```

---

## Known Limitations

* **Payload-Only Exploits:** Because L3/L4 metadata excludes application payloads, low-rate single-request SQLi/XSS/RCE exploits embedded in normal HTTP flows require an upstream WAF or DPI layer.
* **Sub-Window Low-and-Slow Probes:** Oversized pure SYNs (`> 256 B`) and rapid 5-tuple rotation (`> 20` burst / `5/s` per source IP) are blocked deterministically, but slow probes sending `<= 5` packets per 5-tuple below the per-source and `/24` rate limits remain outside flow-statistical ML coverage.
* **User-Space Capture:** `--live` uses Scapy for passive user-space monitoring. Inline line-rate packet dropping requires porting the bounded-loop node table into a Linux XDP/eBPF program backed by BPF maps.

---

## Dataset References

* **CICIoT2023:** E. C. P. Neto et al., *"CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment,"* Sensors, vol. 23, no. 13, p. 5941, 2023.
* **Bot-IoT:** N. Koroniotis, N. Moustafa, E. Sitnikova, and B. Turnbull, *"Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset,"* Future Generation Computer Systems, vol. 100, pp. 779–796, 2019.
* **CIC-IDS-2017 & CSE-CIC-IDS-2018:** Canadian Institute for Cybersecurity (UNB) / Communications Security Establishment (CSE).
