# Edge Shield / Unicorn Engine (v2.2): Stateful Fixed-Point Network Defense

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-native%20text-brightgreen.svg)
![C](https://img.shields.io/badge/C-fixed--point%20int64-lightgrey.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Edge Shield (Unicorn Engine v2.2)** is a stateful, payload-agnostic network intrusion detection and filtering architecture for edge routers and IoT gateways. Extending the original bounded-depth Decision Tree and Fast-Laning prototype, v2.2 scales to a multi-dataset, 5-class gradient boosted model compiled into a zero-float, fixed-point `int64_t` C library for microsecond single-core inference without Deep Packet Inspection (DPI).

---

## Architecture Overview

Instead of inspecting application payloads or running multi-megabyte neural networks per packet, v2.2 processes packets through a four-layer pipeline backed by 13 unified L3/L4 flow metadata features:

1. **Layer 1 — `/24` Subnet Token Bucket:** Enforces per-subnet rate limits (capacity `200` tokens, refill `40` tokens/s, bounded LRU of `20,000` subnets) to contain IP-rotating volumetric floods before flow state is allocated.
2. **Layer 2 — O(1) Bidirectional 5-Tuple Verdict Cache:** Caches flow verdicts for `30 s` (`50,000`-entry LRU) using canonicalized bidirectional keys so subsequent packets bypass ML inference.
3. **Layer 3 — Bidirectional Flow Accumulator & JA4-lite TLS Fingerprinting:** Tracks up to `50,000` concurrent flows across a `6`-packet observation window (`30 s` TTL). On port `443`, inspects the first TLS ClientHello for known malicious JA4-lite cipher fingerprints and drops matching flows on packet #1.
4. **Layer 4 — Confidence-Gated Fixed-Point GBDT Inference:** Extracts 13 flow features (`flow_duration`, `fwd_pkts`, `bwd_pkts`, `fwd_bwd_ratio`, `packet_rate`, `byte_rate`, `avg_pkt_size`, `max_pkt_size`, `pkt_len_std`, `mean_iat`, `iat_std`, `tcp_flags_mask`, `protocol_flag`) and classifies across 5 threat classes using a 900-tree LightGBM ensemble transpiled to fixed-point C (`1e6` integer scaling). Low-confidence attack predictions fall back to `GATED_ALLOW` (`BENIGN`) using per-class thresholds (`VOLUMETRIC_DDOS: 0.50`, `RECONNAISSANCE: 0.60`, `INJECTION: 0.70`, `BRUTE_FORCE: 0.55`).

---

## Dataset Harmonization

To avoid single-dataset overfitting, v2.2 harmonizes **2,226,041 raw flow records** drawn from four public intrusion benchmarks into a unified 13-feature schema:

* **CICIoT2023** (UNB): 790,316 rows loaded
* **Bot-IoT** (UNSW Canberra): 627,765 rows loaded
* **CIC-IDS-2017** (UNB): 197,290 rows loaded
* **CSE-CIC-IDS-2018** (UNB/CSE): 610,670 rows loaded

After deduplication, cleaning, and class capping, the training/evaluation matrix contains **774,025 flows** across five classes, evaluated on a **20% stratified holdout split (154,805 flows)**:

| Class ID | Label | Total Clean Flows | Holdout Support (20%) | Class Weight | Gating Threshold |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | `BENIGN` | 250,000 | 50,000 | 1.00 | — |
| `1` | `VOLUMETRIC_DDOS` | 250,000 | 50,000 | 1.00 | 0.50 |
| `2` | `RECONNAISSANCE` | 162,307 | 32,461 | 1.09 | 0.60 |
| `3` | `INJECTION` | 3,668 | 734 | 2.33 | 0.70 |
| `4` | `BRUTE_FORCE` | 108,050 | 21,610 | 1.18 | 0.55 |

---

## Experimental Results

### 1. Classification Performance (154,805-Flow Holdout Set)

Moving from the 11-feature v2.1 baseline to the 13-feature v2.2 schema (adding `max_pkt_size`, `iat_std`, and `RST/FIN` TCP flag bits while removing ambiguous infiltration labels) raised overall accuracy from **89% to 98%** and reduced the Benign False Positive Rate from **12.00% to 2.06%**.

| Class | Precision (Gated) | Recall (Gated) | F1-Score (Gated) | Support |
| :--- | :---: | :---: | :---: | :---: |
| `BENIGN` | 0.97 | 0.98 | 0.97 | 50,000 |
| `VOLUMETRIC_DDOS` | 1.00 | 1.00 | 1.00 | 50,000 |
| `RECONNAISSANCE` | 0.95 | 0.97 | 0.96 | 32,461 |
| `INJECTION` | 0.77 | 0.07 | 0.14 | 734 |
| `BRUTE_FORCE` | 1.00 | 0.96 | 0.98 | 21,610 |
| **Overall / Macro Avg** | **0.94** | **0.80** | **0.81** *(Acc: 0.98)* | **154,805** |

* **Raw Argmax (ungated):** 98% accuracy, `0.8503` Macro F1, `2.97%` Benign FPR.
* **Confidence-Gated (production default):** 98% accuracy, `0.8090` Macro F1, `0.94` Macro Precision, **`2.06%` Benign FPR** (`48,970 / 50,000` benign flows permitted; `1,030` false positives: 152 DDoS, 863 Recon, 0 Injection, 15 Brute Force).
* **Note on `INJECTION` Recall:** Because v2.2 intentionally avoids payload DPI, automated SQLi/XSS scanners exhibit L3/L4 timing profiles close to fast HTTP scanning. On the holdout set, `409` of `734` Injection flows were classified as `RECONNAISSANCE`, `55` as `INJECTION`, and `3` as `BRUTE_FORCE`—resulting in **467/734 (63.6%)** injection attacks dropped while keeping false-positive `INJECTION` blocks on benign traffic at **0/50,000**.

### 2. Phase 3 Fixed-Point C Compilation & Latency Benchmarks

`build_phase3.py` transpiles `models/unicorn_lgbm.txt` (`4,568 KB`) into a flat, 16-byte-aligned `UnicornNode` static array (`c_engine/unicorn_model.h`: **900 trees**, **83,610 nodes**, **max depth 7**, **`1,306.4 KB`** read-only table) and compiles a standalone shared library (`c_engine/unicorn.dll`, **`1,356.7 KB`**) linked only against the standard OS C runtime.

| Backend | Benchmark Scope | Latency / Flow | Throughput (1 Core) | Verdict Parity vs. LightGBM |
| :--- | :--- | :---: | :---: | :---: |
| **Pure C (`bench_unicorn`)** | 100,000-flow tight loop (`-O3`) | **15.18 µs** | **65.9k flows/s** | — |
| **C via `ctypes` (`UnicornCBackend`)** | 5,000 warm flows (reused buffers) | **44.25 µs** | **22.6k flows/s** | **500/500 (100.00%)** *(max Δp: `0.000016`)* |
| **Native LightGBM (`unicorn_lgbm.txt`)** | 500-flow parity benchmark (median) | 161.4 µs | 6.2k flows/s | Baseline |
| **5-Scenario Engine Suite (C)** | 3 cold-branch ML flows (after page pre-fault) | **194.7 µs** (`0.195 ms`) | — | 5/5 identical |
| **5-Scenario Engine Suite (LightGBM)** | 3 cold-branch ML flows | 1,429.0 µs (`1.429 ms`) | — | 5/5 baseline |

*In the 5-scenario verification suite (`259` total packets), the 5-tuple verdict cache served `39` packets in O(1) without re-running inference, JA4-lite blocked the malicious TLS ClientHello on packet #1, and the `/24` token bucket tripped at packet `#200` during the IP-rotating flood.*

---

## Repository Structure

```text
unicorn-engine/
├── unicorn_engine_v22.py                   # 4-layer engine (auto/c/lgbm/json backends), test suite & live sniffer
├── build_phase3.py                         # LightGBM -> fixed-point int64 C transpiler, compiler & 500-flow parity bench
├── c_engine/
│   ├── unicorn_model.h                     # Generated zero-float 16-byte node table (900 trees, 83,610 nodes)
│   ├── unicorn_lib.c                       # Shared library entry points (unicorn_predict_raw, unicorn_predict_gated)
│   ├── bench_unicorn.c                     # Standalone 100k-flow pure-C latency benchmark
│   ├── unicorn.dll / libunicorn.so         # Compiled standalone shared library
│   └── c_backend.py                        # Thread-safe, pre-allocated ctypes wrapper with startup page pre-faulting
├── models/
│   ├── unicorn_lgbm.txt                    # Native LightGBM text booster (no pickle / sklearn version lock-in)
│   └── feature_schema.json                 # Locked 13-feature ordering and per-class gating thresholds
└── unicorn_engine_v22_zenodo_paper.html    # Research preprint detailing methodology, benchmarks, and limitations
```

---

## Usage

### 1. Install Dependencies

```bash
pip install numpy lightgbm

# Optional (only required for --live packet capture):
pip install scapy
```

### 2. Run the 5-Scenario Verification Suite

```bash
# Auto mode (prefers compiled C library, falls back to LightGBM / JSON)
python unicorn_engine_v22.py

# Explicitly run the Fixed-Point C backend or Native LightGBM backend
python unicorn_engine_v22.py --backend c
python unicorn_engine_v22.py --backend lgbm
```

### 3. Rebuild the Fixed-Point C Engine & Parity Check (Optional)

Requires `gcc`, `clang`, or MSVC on `PATH`:

```bash
python build_phase3.py
```

### 4. Passive Live Interface Monitoring

```bash
# Linux / macOS (requires root or CAP_NET_RAW)
sudo python unicorn_engine_v22.py --live --iface eth0 --backend c

# Windows (requires Npcap and an elevated terminal; replace interface name as needed)
python unicorn_engine_v22.py --live --iface "Wi-Fi" --backend c
```

---

## Scope & Limitations

* **Payload-Only Attacks:** Because the engine operates strictly on L3/L4 flow statistics and TLS handshake metadata, application-layer attacks embedded in normal-looking single HTTP requests (e.g., low-rate SQLi/XSS) cannot be reliably isolated without an upstream WAF or DPI layer.
* **User-Space Capture:** Live mode via Scapy runs in user-space for passive monitoring and verification. True line-rate kernel packet dropping requires porting the bounded-loop C inference table into a Linux XDP/eBPF program backed by BPF maps.
* **Pre-Trained Artifacts:** The native `models/unicorn_lgbm.txt` booster and `models/feature_schema.json` were trained via Kaggle kernels on the harmonized 4-dataset matrix so the engine and C compiler can be verified locally without downloading the multi-gigabyte raw CSVs.

---

## Dataset References

* **CICIoT2023:** E. C. P. Neto et al., *"CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment,"* Sensors, vol. 23, no. 13, p. 5941, 2023.
* **Bot-IoT:** N. Koroniotis, N. Moustafa, E. Sitnikova, and B. Turnbull, *"Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset,"* Future Generation Computer Systems, vol. 100, pp. 779–796, 2019.
* **CIC-IDS-2017 & CSE-CIC-IDS-2018:** Canadian Institute for Cybersecurity (UNB) / Communications Security Establishment (CSE).
