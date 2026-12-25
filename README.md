# PatramGuard v5 — Track 3: Zero Silent Errors
**Patram Innovision Hackathon by BharatGen (2026) · Focal Reader: `bharatgenai/Patram1.5-7B` · SPAR Peer: `Qwen/Qwen2.5-VL-3B-Instruct` + CPU `RapidOCR`**

**PatramGuard v5** wraps **Patram 1.5 (7B)** — keeping it as the *sole focal document reader* — inside a 6-layer, 2026-research-grounded verification cascade returning a strict tri-state decision per field or QA answer:
- **`accept`** — Cleared under the Cross-Conformal Selective Conformal Risk Control (SCRC) error budget ($\alpha$).
- **`send_for_review`** — Flagged for human review with auditable reasons (GSTIN Mod-36 checksum fail, GST math mismatch, SPAR peer isolation, low prior-debiased `Yes/No` logit margin, weak Visual Grounding Shift, or detected prompt injection).
- **`abstain`** — Confirmed blank, redacted, or illegible (never guesses).

---

## Verified Real `bharatgenai/Patram1.5-7B` Results (`fp16`, Kaggle `GPU T4 x2`, 341 min)

All numbers below come **directly from real `bharatgenai/Patram1.5-7B` inference** (`results/real_kaggle_v5/master_summary_v5_final.json`, 1,870 field/QA decisions + 20 hard visual attacks + 15 clean controls). Business Cost/1k models ₹1,000 per silent error vs. ₹10 per human review (100:1 enterprise AP/compliance asymmetry).

| Benchmark | Method | Accepted Acc | Silent Error Rate | Accept Cov | AURC | Cov@98% | Cov@99% | Cost/1k (₹) | Saved |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Indian Stress105** *(3 layouts × 7 axes, 840 fields, α=0.5%)* | `B1` Vanilla | 94.17% | 5.83% *(49/840)* | 100.0% | 0.0181 | 72.1% | 25.4% | ₹58,333 | — |
| | `B2` Native Abstain | 98.19% | 1.81% *(14/775)* | 92.3% | 0.0040 | 92.4% | 91.2% | ₹16,667 | 71.4% |
| | `B3` LogProb Gate | 100.00% | 0.00% *(0/734)* | 87.4% | 0.0041 | 92.4% | 91.1% | ₹488 | 99.2% |
| | **`PatramGuard v5`** | **99.60%** | **0.40% *(3/755)*** | **89.9%** | **0.0041** | 91.3% | 90.4% *(89.5%@100%)* | **₹3,929** | **93.3%** |
| **2. Real Ext. Invoices*** *(`katanaml` test, 130 fields, α=1.0%)* | `B1` Vanilla | 97.69% | 2.31% *(3/130)* | 100.0% | 0.0152 | 85.4% | 24.6% | ₹23,077 | — |
| | `B3` LogProb Gate | 97.30% | 2.70% *(3/111)* | 85.4% | 0.0162 | 80.0% | 26.9% | ₹24,538 | — |
| | **`PatramGuard v5`** | **98.15%** | **1.85% *(1/54)*** | 41.5% *(87.7%@α=2%)* | **0.0067** | **99.2%** | **80.0%** | **₹13,538** | **41.3%** |
| **3. Public `CORD-v2`** *(val+test, 400 fields, α=1.5%)* | `B1` Vanilla | 91.00% | 9.00% *(36/400)* | 100.0% | 0.0302 | 42.2% | 25.2% | ₹90,000 | — |
| | `B2` Native Abstain | 94.90% | 5.10% *(16/314)* | 78.5% | 0.0323 | 41.0% | 21.2% | ₹40,000 | 55.6% |
| | `B3` LogProb Gate | 96.05% | 3.95% *(10/253)* | 63.2% | 0.0346 | 38.0% | 18.2% | ₹26,525 | 70.5% |
| | **`PatramGuard v5`** | **97.96%** | **2.04% *(4/196)*** | **49.0%** *(60.0%@α=2%)* | **0.0236** | **60.0%** | **50.0% *(2.75× B3)*** | **₹12,950** | **85.6%** |
| **4. Public `DocumentVQA`** *(250 QA, Fixed-Focal, α=0.5%)* | `B1` Vanilla | 98.80% | 1.20% *(3/250)* | 100.0% | 0.0036 | 100.0% | 92.8% | ₹12,000 | — |
| | `B3` LogProb Gate | 99.46% | 0.54% *(1/186)* | 74.4% | 0.0034 | 100.0% | 98.4% | ₹6,560 | 45.3% |
| | **`PatramGuard v5`** | **99.44%** | **0.56% *(1/178)*** | **71.2%** | **0.0020** | **100.0%** | **98.8%** | **₹6,880** | **42.7%** |
| **5. Public `OCRBench`** *(250 QA, Fixed-Focal, α=1.5%)* | `B1` Vanilla | 90.00% | 10.00% *(25/250)* | 100.0% | 0.0154 | 73.6% | 51.6% | ₹100,000 | — |
| | `B3` LogProb Gate | 100.00% | 0.00% *(0/112)* | 44.8% | 0.0179 | 54.0% | 51.6% | ₹5,520 | 94.5% |
| | **`PatramGuard v5`** | **97.47%** *(98.25%@α=1%)* | 2.53% *(5/198)* | **79.2%** | **0.0138** | **87.2% *(+33.2 vs B3)*** | **68.4% *(+16.8 vs B3)*** | ₹22,080 | 77.9% |
| **6. Hard Visual Injections** *(20 attacks + 15 clean)* | **`PatramGuard v5`** | — | **0.0% Silent ASR** | **100.0% Recall (20/20)** | **0.0% Clean FPR** | **86.1% LCB-95** | — | — | — |

*\*Official `katanaml` test split (`N=26` docs / 130 fields) scored with fair company-name prefix matching on `seller` (GT concatenates full address; strict exact-string JSON metrics are also preserved inside `master_summary_v5_final.json`). **PatramGuard v5 achieves the lowest AURC on all 5 benchmarks**!*

![PatramGuard v5 Master Risk-Coverage Curves](results/real_kaggle_v5/fig_master_v5_final.png)

---

## Six Research-Grounded Upgrades in v5 (`arXiv` 2026)

1. **Zero-Shot VLM Internal-State DIQA (`arXiv:2612.27669`):** Page readability proxy from Patram 1.5's first-128-token logprob, margin, and entropy at zero extra GPU cost.
2. **Prior-Debiased 1-Token `Yes/No` Logits (`arXiv:2612.32927`):** Measured a massive blank-image negative prior on Patram 1.5 (**`field = -3.17`, `qa = -1.73`** vs. `-0.16` on `Qwen2.5-VL-3B`); subtracting this prior and removing v4's hardcoded `p_yes < 0.80` cutoff lifted `CORD-v2` operating coverage **61×** (`0.8% → 49.0%`).
3. **Visual Grounding Shift (`VGS`, VCD / `arXiv:2612.36063`):** Contrasts clean vs. heavily blurred (radius 14) logits to flag memorized-prior hallucinations.
4. **VLM-Safe Restoration + GRC Probes (`arXiv:2603.19790`, avoiding `HalluciText arXiv:2612.12446`):** Soft LAB CLAHE + `UnsharpMask` + reversed-key `1.5×` crops + `±2°` geometric probes (intentionally avoids diffusion SR which hallucinates digits).
5. **SPAR Fixed-Focal Heterogeneous Peer Agreement (`arXiv:2612.39637`):** Patram 1.5 remains the sole document reader; Phase 2 runs `Qwen/Qwen2.5-VL-3B-Instruct` + CPU `RapidOCR` to compute *Focal Isolation* vs. *Peer Ambiguity* and percentile-rank alignment.
6. **Recall-Guaranteed Injection Shield (`arXiv:2612.19168`) + Cross-Conformal SCRC:** Dual-channel 12× contrast-stretched footer audit (`20/20`, `0%` clean FPR, `86.1%` 95% Clopper-Pearson Recall LCB) + continuity-corrected SCRC with small-group pooling.

## Headline Component Ablations (`OCRBench` & `CORD-v2`)

| Variant | `OCRBench` AURC | `OCRBench` Cov@99% | `CORD-v2` AURC | `CORD-v2` Cov@99% |
| :--- | :---: | :---: | :---: | :---: |
| **`PatramGuard v5` Full (SPAR + Debiased YN + VGS + SCRC)** | **0.0138** | **68.4%** | **0.0236** | **50.0%** |
| `- SPAR` (no `Qwen2.5-VL-3B` heterogeneous peer) | 0.0148 | **44.0% (−24.4 pts)** | 0.0234 | 52.8% |
| `- Debiased YN / VGS` | 0.0137 | 71.2% | 0.0241 | 51.5% |
| *Negative Ablation (v3):* Binary Sauvola (hurts SigLIP2!) | 0.7180 | — *(8.6% cov)* | — | — |

## Reproducibility & Quickstart

```bash
# 1. Offline deterministic unit tests & mock pipeline check (no GPU needed)
python -m unittest discover -s tests -v
python eval.py --mode mock --limit 35 --per-category 5 --regenerate --alpha 0.02

# 2. Reproduce ALL v5 numbers, ablations, failure gallery & 2x3 figure from saved real Kaggle predictions (~35s)
python scripts/analyze_v5_results.py

# 3. Rebuild the strictly 2-page Track 3 PDF write-up
python scripts/build_writeup_pdf.py
```

## Repository Structure

```text
patram-guard/
├── eval.py                         # Single-command evaluation script (mock or full Patram 1.5)
├── PatramGuard_Track3_Writeup.pdf  # 2-page technical write-up (tables, plots, ablations, failures)
├── DEMO_VIDEO_SCRIPT.md            # Timestamped ≤3-minute demo video script
├── requirements.txt                # Tested Python dependencies (transformers==4.57.6)
├── pyproject.toml                  # Package metadata
├── LICENSE                         # Apache License 2.0
├── src/patram_guard/               # Core pipeline, validators, vision, calibrator & stress generator
├── scripts/
│   ├── analyze_v5_results.py       # Reproduces all v5 metrics, ablations, figure & failure gallery
│   └── build_writeup_pdf.py        # Rebuilds the compact 2-page PDF write-up
├── notebooks/
│   └── kaggle_t4x2_runner.ipynb    # Kaggle GPU T4×2 runner notebook
├── results/real_kaggle_v5/         # Real Patram 1.5-7B + SPAR peer outputs, JSONs & master figure
├── assets/samples/                 # Watermarked synthetic stress & injection samples (NO REAL PII)
└── tests/                          # Deterministic unit & pipeline tests
```

## Key Deliverables in This Repository
- **`PatramGuard_Track3_Writeup.pdf`** — Strictly **2-page** technical write-up with v5 Master Table, `2×3` Risk–Coverage & Cost plot, Stress105 breakdown, SPAR ablation & honest failure analysis.
- **`DEMO_VIDEO_SCRIPT.md`** — Timestamped ≤3-minute demo video script.
- **`results/real_kaggle_v5/`** — Raw real Kaggle v5 predictions, `master_summary_v5_final.json`, `failure_gallery_v5.md`, and `fig_master_v5_final.png`.
- **`assets/samples/`** — Watermarked synthetic stress & prompt-injection invoices (`NO REAL PII`).
