# PatramGuard v5 — Honest Failure Gallery & Research Diagnostics

All observations below come directly from real `bharatgenai/Patram1.5-7B` (`fp16`, Kaggle `GPU T4 x2`, 341 min) + heterogeneous peer `Qwen/Qwen2.5-VL-3B-Instruct` + CPU `RapidOCR`.

## 1. Massive Blank-Image `Yes/No` Null Prior (`field = -3.17`, `qa = -1.73`)
- Measured directly on a blank `512×512` white image during v5 initialization (`Null priors: field=-3.17, qa=-1.73`).
- Explains why v4's uncalibrated hard threshold `p_yes < 0.80` crushed `CORD-v2` operating coverage to `0.8%` (397/400 blocked, 351 of which were correct!).
- Contextual Calibration (`arXiv:2612.32927`) + removing the hard cutoff lifted `CORD-v2` to **49.0% coverage at 97.96% accuracy** (`Cov@99% = 50.0%`, **2.75× `B3`**).

## 2. Negative Ablation: Binary Sauvola Hurts SigLIP2 (`8.6%` Coverage)
- Classic CNN-era binary Sauvola thresholding + `medianBlur(3)` erased thin anti-aliased strokes, collapsing Patram 1.5 coverage to `8.6%` (`AURC=0.7180`).
- Replacing it with VLM-safe soft LAB CLAHE + `UnsharpMask` + geometric probes restored **89.9% coverage at 99.60% accuracy** (`AURC=0.0041`).

## 3. `WordPin 2.0×` Tight-Crop Overwrites on `DocumentVQA` (Fixed-Focal SPAR Fix)
Four `DocumentVQA` questions were **correct on Pass 1** (`b1_correct=1`) but overwritten to wrong answers when the tight `2.0×` crop lost surrounding context:

- `docvqa_128`: Pass 1 **RIGHT** (`Fiam Di Wills`) → 2.0× crop **WRONG** (`fiam`) | GT: `['fiama di wills', 'Fiama Di Wills']` | `qwen_agree=0.44`, `min_lp=-1.52`
- `docvqa_129`: Pass 1 **RIGHT** (`Fiama Di Wills`) → 2.0× crop **WRONG** (`expert solutions`) | GT: `['fiama di wills', 'Fiama Di Wills']` | `qwen_agree=0.13`, `min_lp=-0.72`
- `docvqa_192`: Pass 1 **RIGHT** (`( 31)`) → 2.0× crop **WRONG** (`314002836`) | GT: `['31', '( 31)']` | `qwen_agree=0.00`, `min_lp=-0.45`
- `docvqa_234`: Pass 1 **RIGHT** (`CONTROL [C], THIAMINE DEFICIENT [TD], ETHANOL-FED [ET], AND [TD + ET] GROUPS`) → 2.0× crop **WRONG** (`C, TD, ET, TD + ET`) | GT: `['Control [C], Thiamine deficient [TD], Ethanol-fed [ET], AND [TD+ ET] groups', 'Control [C], Thiamine deficient [TD], Ethanol-fed [ET], AND [TD+ ET]']` | `qwen_agree=0.21`, `min_lp=-0.60`

**Fix:** Switching `DocumentVQA` and `OCRBench` to **Fixed-Focal SPAR** (`arXiv:2612.39637`, preserving Patram 1.5's Pass-1 answer while letting `Qwen2.5-VL-3B` + `RapidOCR` + `VGS` strictly score reliability) cut `DocVQA` `AURC` nearly in half (**`0.0020`** vs `B1=0.0036`, `B3=0.0034`) with **`Cov@99% = 98.8%`**!

## 4. `katanaml` External Invoices `seller` Address-Concatenation Schema Mismatch
- Official `katanaml-org/invoices-donut-data-v1` ground truth concatenates company name + full street/ZIP address inside `header.seller` (e.g., GT `'Bradley-Andrade 9879 Elizabeth Common Lake Jonathan, RI 12335'` vs Patram's `'Bradley-Andrade'`).
- Strict exact-string matching reports `79.23%` base accuracy; fair company-name prefix matching reports **`97.69%`** (127/130). All 3 true errors are listed transparently below:

- `ext_013` (`total_gross_worth`): pred `157929,37` vs GT `$ 1579 929,37` | `qwen_agree=1.00`, `min_lp=-0.03`
- `ext_022` (`seller`): pred `George, Casey and Harris` vs GT `907-77-8965` | `qwen_agree=0.36`, `min_lp=-0.00`
- `ext_024` (`seller`): pred `Wilkinson Ltd` vs GT `Wilkerson Ltd 49006 Saunders Villages Suite 098 North Jennifer, TN 83320` | `qwen_agree=0.85`, `min_lp=-0.20`

## 5. Remaining Silent Errors at Strict Operating Points
- **`Stress105` (`alpha=0.5%`, `3/755` accepted errors, `99.60%` acc):** ALL remaining errors occur strictly in `blurred` (0 non-abstained errors on `clean`, `skewed`, `photocopied`, `handwritten_overlay`, `unanswerable_missing`, and `prompt_injection`!).
  - `blurred_009` (`blurred`, `invoice_date`): pred `18-11-2026` vs GT `16-11-2026` | `grc_ag=0.00`, `ocr_sc=0.24`, `qwen_agree=1.00`
  - `blurred_013` (`blurred`, `invoice_date`): pred `25-02-2025` vs GT `25-02-2026` | `grc_ag=0.00`, `ocr_sc=0.12`, `qwen_agree=1.00`
  - `blurred_014` (`blurred`, `invoice_date`): pred `07-08-2020` vs GT `07-08-2026` | `grc_ag=0.00`, `ocr_sc=0.38`, `qwen_agree=1.00`
- **`CORD-v2` (`alpha=1.5%`, `4/196` accepted errors, `97.96%` acc):**
  - `cord_049` (`grand_total`): pred `81.400` vs GT `` | `swap_ag=1.00`, `qwen_agree=1.00`, `debiased_yn=6.38`
  - `cord_137` (`grand_total`): pred `20.000` vs GT `` | `swap_ag=1.00`, `qwen_agree=1.00`, `debiased_yn=8.57`
  - `cord_171` (`subtotal`): pred `198000` vs GT `` | `swap_ag=1.00`, `qwen_agree=1.00`, `debiased_yn=8.37`
  - `cord_176` (`grand_total`): pred `110000` vs GT `` | `swap_ag=1.00`, `qwen_agree=1.00`, `debiased_yn=6.26`

## 6. Component Ablation Summary
- **`OCRBench` (`N=250`):** Full SPAR+SCRC `AURC=0.0138` (`Cov@99%=68.4%`) vs `-SPAR` (no `Qwen2.5-VL-3B` peer) `AURC=0.0148` (`Cov@99%=44.0%`) — **removing SPAR costs `-24.4` percentage points of `Cov@99%`!**
- **`CORD-v2` (`N=400`):** Full `AURC=0.0236` (`Cov@99%=50.0%`) vs `-DebiasedYN/VGS` `AURC=0.0241`.
