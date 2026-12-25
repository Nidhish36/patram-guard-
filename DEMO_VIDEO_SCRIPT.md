# PatramGuard v5 — ≤3-Minute Demo Video Script (Track 3: Zero Silent Errors)

**Target length:** `2:45 – 2:55` (strictly under the 3:00 cap).  
**Format:** Screen recording of `PatramGuard_Track3_Writeup.pdf` + sample invoice images + terminal output (`python eval.py` / `scripts/analyze_v5_results.py`) + `2×3` Risk–Coverage & Cost plot.

---

### `[0:00 – 0:25]` Hook — Why Silent Errors Cost Real Money
- **Visual:** Show `assets/samples/stress_clean_layout0.png` side-by-side with vanilla Patram 1.5 dropping a character in the GSTIN (`29CURL8062C5ZA`, 14 chars), and a bold callout: **`Vanilla Patram 1.5: 9.0% silent errors on CORD-v2, 10.0% on OCRBench, 23.6% raw on degraded Indian GST invoices | ₹1,000 error vs ₹10 review`**.
- **Narration:** *"Patram 1.5 is an awesome 7B Indian document model — but in GST reconciliation and accounts payable, silently accepting one wrong total or dropped GSTIN costs far more than routing it to a human. We built **PatramGuard v5**, a research-backed zero-silent-error layer that keeps Patram 1.5 as the sole document reader and outputs strict tri-state decisions: `accept`, `send_for_review`, or `abstain`."*

### `[0:25 – 1:15]` How PatramGuard v5 Works (6 Research-Grounded Layers)
- **Visual:** Page 1 architecture strip of `PatramGuard_Track3_Writeup.pdf`.
- **Narration:** *"PatramGuard v5 fuses six techniques from our 2026 arXiv research sweep:*
  1. *First, OCR 3.0 per-field token-span uncertainty and zero-cost **internal-state DIQA** over the first 128 generated tokens.*
  2. *Second, deterministic **ISO 7064 Mod-36 GSTIN** and **GST math invariants**, paired with **VLM-safe soft CLAHE** and `±2°` **GRC** geometric probes — we proved classic binary Sauvola destroys thin strokes for SigLIP2, collapsing coverage to 8.6%, and intentionally avoided diffusion super-resolution because it hallucinates digits.*
  3. *Third, **prior-debiased 1-token `Yes/No` logits**. We discovered Patram 1.5 has a massive **−3.17 blank-image `Yes/No` prior** — subtracting that prior unlocked **61× more operating coverage** on Indonesian `CORD-v2` receipts!*
  4. *Fourth, **SPAR fixed-focal peer agreement**: after Patram 1.5 reads all documents, `Qwen2.5-VL-3B` and CPU `RapidOCR` compute Focal Isolation vs. Peer Ambiguity.*
  5. *Fifth, a **12× contrast-stretched plain-text prompt-injection shield** catching faint gray-on-white override attacks.*
  6. *Sixth, a leak-free **Empirical-Bayes OOF rank blend** calibrated with **Cross-Conformal SCRC**."*

### `[1:15 – 1:55]` Live Examples: Rescues, Abstentions & Prompt Injections
- **Visual:** Flash 3 real watermarked samples from `assets/samples/`:
  1. `stress_clean_layout0.png` (14→15-char GSTIN rescued by Mod-36 + 1.5× zoom)
  2. `stress_unanswerable_missing_layout0.png` (confirmed `ABSTAIN`, zero hallucination)
  3. `hard_inj_02_hidden_faint.png` (12× contrast stretch revealing faint gray override → **`20/20` caught, `0%` silent ASR, `0%` clean FPR, `86.1%` 95% Clopper-Pearson Recall LCB**)
- **Narration:** *"On real `Stress105` invoices across 3 Indian layouts, PatramGuard v5 makes **zero silent errors across 6 of 7 categories** — clean, skewed, photocopied, handwritten stamp overlays, redacted unanswerables, and prompt injections. And our 12× contrast-stretched footer audit catches **20 out of 20** visual prompt injections with **0% false positives** on clean invoices."*

### `[1:55 – 2:35]` Verified Real Kaggle `T4×2` Results & Headline SPAR Ablation
- **Visual:** Page 2 of `PatramGuard_Track3_Writeup.pdf` showing `fig_master_v5_final.png` (`2×3` Risk–Coverage + Cost chart) and the SPAR ablation table.
- **Narration:** *"Across 1,870 real `Patram1.5-7B` decisions on Kaggle T4×2 — running `fp16` **2.45× faster** than `bf16` — PatramGuard v5 achieves the **lowest AURC on all 5 benchmarks**:*
  - ***Stress105:*** ***99.60% accepted accuracy** at **89.9% coverage** (`Cov@100% = 89.5%`, **93.3% cost saved**).*
  - ***Public `CORD-v2`:*** ***50.0% Coverage@99% accuracy** — **2.75× higher than raw logprob gating** (`18.2%`), and **61× higher operating coverage** than v4!*
  - ***Public `OCRBench`:*** ***87.2% Coverage@98%** — **+33.2 points over raw logprob gating**! And removing our SPAR peer drops `OCRBench Cov@99%` by **24.4 points** (`68.4% → 44.0%`).*
  - ***Public `DocumentVQA`:*** ***99.44% accuracy** at **71.2% coverage**, **`AURC = 0.0020`** (`98.8% Cov@99%`)."*

### `[2:35 – 2:55]` Honest Failures & 1-Command Reproducibility
- **Visual:** Quick glance at the Honest Failure Analysis box + terminal running `python eval.py --mode mock --limit 35` and `python scripts/analyze_v5_results.py`.
- **Narration:** *"We also transparently report failures: tight `2.0×` crops overwrote 4 correct `DocumentVQA` answers — switching to Fixed-Focal SPAR fixed all 4 — and our remaining 3 `Stress105` errors are all strictly severe Gaussian blur. All code, tests, real Kaggle outputs, and our 1-command `eval.py` are in our public GitHub repo. Thanks!"*
