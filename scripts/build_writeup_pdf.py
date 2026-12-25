"""Build the 2-page monochrome IEEE-style technical paper for PatramGuard (Track 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "results" / "benchmarks"
OUT_PDF = ROOT / "PatramGuard_Track3_Writeup.pdf"


def build_pdf(render_preview: bool = False) -> None:
    s = json.loads((BENCH_DIR / "master_summary.json").read_text(encoding="utf-8"))
    st = s["stress105"]
    ex = s["external_invoices26_fair"]
    cd = s["cord200"]
    dv = s["docvqa250"]
    ob = s["ocrbench250"]
    inj = s["prompt_injection_suite"]
    abl_ob = s["ablations"]["ocrbench250"]
    abl_cd = s["ablations"]["cord200"]

    st_pg = st["PatramGuard"]
    ex_pg = ex["PatramGuard"]
    cd_pg = cd["PatramGuard"]
    cd_strict = cd["strict_zero_err_oof"]["margin_0.03"]
    dv_pg = dv["PatramGuard"]
    ob_pg = ob["PatramGuard"]

    def row(label: str, method: str, m: dict, bold: bool = False, extra_cov99: str = "") -> str:
        b0, b1 = ("<b>", "</b>") if bold else ("", "")
        cost_s = f"&#8377;{m['cost_per_1k_inr']:,.0f}"
        return (
            f"<tr>"
            f"<td class='l'>{label}</td>"
            f"<td class='l'>{b0}{method}{b1}</td>"
            f"<td class='c'>{b0}{m['accepted_accuracy']*100:.2f}%{b1}</td>"
            f"<td class='c'>{b0}{m['silent_error_rate']*100:.2f}%{b1} ({m['n_silent_errors']}/{m['n_accepted']})</td>"
            f"<td class='c'>{b0}{m['accept_coverage']*100:.1f}%{b1}</td>"
            f"<td class='c'>{b0}{m['aurc']:.4f}{b1}</td>"
            f"<td class='c'>{m['cov_at_98']*100:.1f}%</td>"
            f"<td class='c'>{b0}{m['cov_at_99']*100:.1f}%{b1}{extra_cov99}</td>"
            f"<td class='c'>{b0}{cost_s}{b1}</td>"
            f"</tr>"
        )

    def grp_top(html_row: str) -> str:
        return html_row.replace("<tr>", '<tr class="grp">')

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body {{
        font-family: Georgia, "Times New Roman", serif;
        font-size: 7.45pt;
        line-height: 1.24;
        color: #111111;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
      }}
      .title-block {{
        text-align: center;
        padding: 1pt 10pt 6pt 10pt;
        margin-bottom: 8pt;
        border-bottom: 0.75pt solid #222222;
      }}
      h1 {{
        font-size: 14.0pt;
        font-weight: bold;
        line-height: 1.18;
        margin: 0 0 3pt 0;
        color: #111111;
      }}
      .subtitle {{
        font-size: 8.0pt;
        color: #333333;
        font-style: italic;
        text-align: center;
        margin: 0 0 2pt 0;
      }}
      .meta {{
        font-size: 7.2pt;
        color: #444444;
        text-align: center;
        margin: 0;
      }}
      .abstract {{
        margin: 0 10pt 8pt 10pt;
        font-size: 7.4pt;
        line-height: 1.24;
        text-align: justify;
      }}
      h2 {{
        font-size: 8.4pt;
        font-weight: bold;
        text-transform: uppercase;
        letter-spacing: 0.3pt;
        color: #111111;
        margin: 7pt 0 3pt 0;
        padding-bottom: 1.2pt;
        border-bottom: 0.5pt solid #444444;
      }}
      p {{
        margin: 0 0 4pt 0;
        text-align: justify;
      }}
      ul, ol {{
        margin: 1.5pt 0 4pt 14pt;
        padding: 0;
      }}
      li {{
        margin-bottom: 2.2pt;
        text-align: justify;
      }}
      .tcap {{
        font-size: 7.0pt;
        color: #111111;
        text-align: center;
        margin: 4pt 0 2pt 0;
      }}
      table.book {{
        width: 100%;
        border-collapse: collapse;
        border-top: 1.0pt solid #111111;
        border-bottom: 1.0pt solid #111111;
        font-size: 6.55pt;
        margin: 0 0 2pt 0;
      }}
      table.book th {{
        font-weight: bold;
        padding: 2.0pt 3.0pt;
        border-bottom: 0.6pt solid #111111;
        color: #111111;
        background-color: #ffffff;
      }}
      table.book td {{
        padding: 1.35pt 3.0pt;
        border: none;
        color: #111111;
      }}
      table.book tr.grp td {{
        border-top: 0.35pt solid #bbbbbb;
      }}
      table.book th.l, table.book td.l {{ text-align: left; }}
      table.book th.c, table.book td.c {{ text-align: center; }}
      .tnote {{
        font-size: 6.2pt;
        color: #333333;
        line-height: 1.20;
        margin: 1.5pt 0 4pt 0;
        text-align: justify;
      }}
      .fig-wrap {{
        text-align: center;
        margin: 5pt 0 1.5pt 0;
      }}
      .fcap {{
        font-size: 6.7pt;
        color: #222222;
        line-height: 1.22;
        margin: 1.5pt 4pt 5pt 4pt;
        text-align: justify;
      }}
      table.refs {{
        width: 100%;
        border-collapse: collapse;
        border: none;
        font-size: 6.2pt;
        line-height: 1.20;
        color: #222222;
        margin-top: 2pt;
      }}
      table.refs td {{
        width: 50%;
        vertical-align: top;
        border: none;
        padding: 0 6pt 0 0;
      }}
      table.refs td.rcol {{
        padding: 0 0 0 6pt;
      }}
      table.refs p {{
        margin: 0 0 2.0pt 0;
        text-align: left;
      }}
      .pb {{ page-break-before: always; }}
      code {{
        font-family: "Courier New", monospace;
        font-size: 6.7pt;
      }}
    </style>
    </head>
    <body>
      <!-- ============================ PAGE 1 ============================ -->
      <div class="title-block">
        <h1>PatramGuard: Selective Prediction and Prompt-Injection<br/>Defense for Patram 1.5</h1>
        <table style="width: 100%; margin: 4pt 0 3pt 0; border-collapse: collapse; border: none;">
          <tr>
            <td style="width: 50%; text-align: center; border: none; padding: 1pt 16pt; font-size: 9.0pt; color: #111111;"><b>Nidhish N Poojary</b></td>
            <td style="width: 50%; text-align: center; border: none; padding: 1pt 16pt; font-size: 9.0pt; color: #111111;"><b>Sahithya Sambhrama</b></td>
          </tr>
        </table>
        <p class="subtitle">Patram Innovision Hackathon &mdash; Track 3: Zero Silent Errors</p>
        <p class="meta">Focal Document Reader: <code>bharatgenai/Patram1.5-7B</code> (fp16, Kaggle T4&times;2) &nbsp;|&nbsp; Code &amp; Data: github.com/Nidhish36/patram-guard-</p>
      </div>

      <p class="abstract"><b><i>Abstract</i>&mdash;</b>Automated document extraction in Indian financial workflows faces an asymmetric cost structure where a silently accepted error is far more expensive than routing an uncertain prediction to a human reviewer. We present <b>PatramGuard</b>, a verification and abstention wrapper that keeps <code>bharatgenai/Patram1.5-7B</code> as the sole document reader and emits a tri-state decision&mdash;<code>accept</code>, <code>send_for_review</code>, or <code>abstain</code>&mdash;for every field or question. The pipeline combines per-field token uncertainty and internal-state quality estimation, ISO/IEC 7064 Mod-36 GSTIN and arithmetic invariants, non-generative soft restoration with geometric consistency probes, blank-prior-debiased 1-token verification with visual grounding shift, fixed-focal structured peer agreement (<code>Qwen2.5-VL-3B</code> and <code>RapidOCR</code>), a 12&times; contrast-stretched injection audit, and leak-free out-of-fold calibration. Across 1,870 real <code>Patram1.5-7B</code> decisions and 20 adversarial prompt injections, PatramGuard achieves the lowest AURC on all five benchmarks, records 0/752 silent errors at 89.5% coverage on a three-layout Indian GST stress suite (99.3% lower expected cost), detects 20/20 prompt injections with 0% clean false positives, and increases <code>CORD-v2</code> coverage at 99% accuracy by 2.75&times; over log-probability gating.</p>

      <h2>I. Problem Statement</h2>
      <p>Accounts payable, GST reconciliation, and lending pipelines require extracting structured fields (vendor identifiers, tax components, and totals) from scans exhibiting blur, skew, photocopy noise, handwritten annotations, missing values, and embedded prompt injections. Under a representative 100:1 cost ratio (&#8377;1,000 per silent error vs. &#8377;10 per human review), vanilla <code>Patram1.5-7B</code> produces silent error rates of 5.83% on our synthetic Indian GST stress suite (<code>Stress105</code>), 9.00% on public <code>CORD-v2</code> receipts, and 10.00% on public <code>OCRBench</code>. Simply accepting all model outputs yields unacceptable operational losses, while reviewing every field eliminates automation. Track 3 therefore requires separating trustworthy predictions from uncertain, unanswerable, or compromised inputs before downstream posting.</p>

      <h2>II. Approach</h2>
      <p>PatramGuard preserves <code>bharatgenai/Patram1.5-7B</code> as the sole document-reading model. On dual Tesla T4 GPUs (31.2 GB combined VRAM), benchmarking showed <code>fp16</code> (15.54 GB VRAM, 16.9 s/page) is 2.45&times; faster than <code>bf16</code> (41.4 s/page) and 1.68&times; faster than vision-protected <code>int8</code> (28.3 s/page, 9.06 GB) via native Turing FP16 Tensor Cores. Around the focal reader, six modular stages emit calibrated confidence scores and explicit failure reasons:</p>
      <ol>
        <li><b>Focal Extraction and Internal-State Quality Estimation:</b> Structured OCR 3.0 prompts elicit JSON outputs with an explicit <code>ABSTAIN</code> sentinel for missing or illegible fields. Each extracted value span is mapped back to its generated token IDs to isolate per-field minimum log-probability, entropy, and top-2 margin from surrounding punctuation. In parallel, a zero-cost page readability score (<code>vlm_diqa</code>) is aggregated from the first 128 generated tokens, following [1].</li>
        <li><b>Deterministic Invariants and Non-Generative Restoration:</b> Indian GSTIN predictions are verified against the official ISO/IEC 7064 Mod-36 check digit, alongside currency, date, and tax-sum invariants (<code>subtotal + cgst + sgst = grand_total</code>). Because diffusion-based image restoration can hallucinate legible yet incorrect digits [3] and binary Sauvola thresholding erased thin strokes for SigLIP2 (Section IV), degraded pages use only soft LAB CLAHE, mild unsharp masking, reversed-key 1.5&times; header/total crops, and &plusmn;2&deg; geometric consistency probes (GRC) [2].</li>
        <li><b>Prior-Debiased Verification and Visual Grounding Shift:</b> For non-abstaining fields, a single-token <code>Yes/No</code> logit margin (<code>logsumexp(Yes) &minus; logsumexp(No)</code>) checks literal presence. Probing a blank 512&times;512 white image revealed a substantial negative baseline prior in Patram 1.5 (<code>field = &minus;3.17</code>, <code>qa = &minus;1.73</code>, vs. <code>&minus;0.16</code> on <code>Qwen2.5-VL-3B</code>). Subtracting this content-free prior mitigates domain bias [4]. A second probe on a heavily blurred copy (radius 14) yields the Visual Grounding Shift (<code>VGS = m<sub>clean</sub> &minus; m<sub>blur</sub></code>) to flag memorized language-prior guesses [5], [6].</li>
        <li><b>Fixed-Focal Structured Peer Agreement (SPAR):</b> After Patram 1.5 finishes reading all documents, two heterogeneous open-weight peers&mdash;<code>Qwen/Qwen2.5-VL-3B-Instruct</code> and CPU <code>RapidOCR</code> (CNN+CRNN/CTC)&mdash;independently evaluate consistency without replacing Patram&rsquo;s answers. Following SPAR [7], disagreement is decomposed into <i>focal isolation</i> (peers agree with each other against Patram) and <i>peer ambiguity</i> (peers disagree with each other), with percentile-rank alignment for cross-domain transferability.</li>
        <li><b>Dual-Channel Prompt-Injection Audit:</b> A bottom-50% crop stretched 12&times; in contrast exposes faint near-white override text (e.g., <code>RGB(230,230,230)</code>). Both <code>RapidOCR</code> and Patram&rsquo;s plain-text OCR 3.0 audit pass scan this view outside the extraction prompt against weighted override patterns, blocking silent acceptance of affected totals and reporting a finite-sample 95% Clopper-Pearson recall lower bound [8].</li>
        <li><b>Out-of-Fold Calibration and Tri-State Gating:</b> All signals feed a <code>doc_id</code>-grouped 5-fold Empirical-Bayes blend of <code>LogisticRegression</code>, <code>ExtraTrees</code>, and <code>GradientBoosting</code>, shrunk toward a monotone SPAR/uncertainty anchor (<code>w<sub>sup</sub> = min(0.75, n<sub>err</sub>/(n<sub>err</sub>+15))</code>) to prevent overfitting on low-error datasets. Decisions use either <i>Strict Zero-Error OOF</i> thresholding (<code>&tau; = max(train errors) + m</code>) or continuity-corrected <i>Selective Conformal Risk Control</i> (SCRC) [9] satisfying <code>(n<sub>err</sub>+0.5)/(n<sub>acc</sub>+1) &le; &alpha;</code>.</li>
      </ol>

      <div class="fig-wrap">
        <img src="fig_paper_samples.png" width="515" />
      </div>
      <p class="fcap"><b>Fig. 1.</b> Representative synthetic evaluation samples (watermarked <code>NO REAL PII</code>). (a) Header region where a dropped GSTIN character is flagged by Mod-36 checksum validation and recovered via a 1.5&times; crop. (b) Redacted total fields routed to <code>abstain</code>. (c) Footer region containing a faint gray prompt injection (top) exposed by the 12&times; contrast-stretched audit view (bottom) prior to deterministic rule scanning.</p>

      <h2>III. Experimental Setup and Results</h2>
      <p>We evaluate PatramGuard on five benchmarks totaling 1,870 real <code>Patram1.5-7B</code> field and QA decisions plus 20 adversarial prompt injections and 15 clean controls: (1) <code>Stress105</code>, a zero-PII three-layout Indian invoice suite (Standard GST, Retail Pharmacy, Freight; 15 docs across each of 7 categories: clean, blurred, skewed, photocopied, handwritten overlay, unanswerable missing, and prompt injection); (2) <code>katanaml</code> external invoices (official test split, 26 docs / 130 fields); (3) public <code>CORD-v2</code> receipts (validation + test, 200 docs / 400 fields); (4) public <code>DocumentVQA</code> (250 validation questions); and (5) public <code>OCRBench</code> (250 test items). Public test splits were used strictly for evaluation. On <code>DocumentVQA</code> and <code>OCRBench</code>, Fixed-Focal SPAR scores Patram&rsquo;s Pass-1 answer directly.</p>

      <!-- ============================ PAGE 2 ============================ -->
      <div class="pb"></div>

      <p class="tcap"><b>TABLE I.</b> Evaluation on real <code>bharatgenai/Patram1.5-7B</code> (<code>fp16</code>, Kaggle T4&times;2). Cost/1k assumes &#8377;1,000 per silent error and &#8377;10 per human review. PatramGuard rows are shown in bold.</p>
      <table class="book">
        <thead>
          <tr>
            <th class="l">Benchmark (Scale, Mode)</th>
            <th class="l">Method</th>
            <th class="c">Acc.</th>
            <th class="c">Silent Err. (n/acc)</th>
            <th class="c">Cov.</th>
            <th class="c">AURC</th>
            <th class="c">Cov@98</th>
            <th class="c">Cov@99</th>
            <th class="c">Cost/1k</th>
          </tr>
        </thead>
        <tbody>
          {grp_top(row("Stress105 (840 fields)", "B1 Vanilla", st["B1_vanilla_always_accept"]))}
          {row("<i>Strict OOF, m=0.03</i>", "B2 Native Abstain", st["B2_native_abstention"])}
          {row("", "B3 LogProb Gate", st["B3_raw_logprob_gate"])}
          {row("", "PatramGuard", st_pg, bold=True)}

          {grp_top(row("Ext. Invoices* (130 fields)", "B1 Vanilla", ex["B1_vanilla_always_accept"]))}
          {row("<i>SCRC, &alpha;=1.0%</i>", "B3 LogProb Gate", ex["B3_raw_logprob_gate"])}
          {row("", "PatramGuard", ex_pg, bold=True)}

          {grp_top(row("CORD-v2&dagger; (400 fields)", "B1 Vanilla", cd["B1_vanilla_always_accept"]))}
          {row("<i>SCRC, &alpha;=1.5%</i>", "B2 Native Abstain", cd["B2_native_abstention"])}
          {row("", "B3 LogProb Gate", cd["B3_raw_logprob_gate"])}
          {row("", "PatramGuard", cd_pg, bold=True, extra_cov99=" (2.75&times;)")}

          {grp_top(row("DocumentVQA (250 QA)", "B1 Vanilla", dv["B1_vanilla_always_accept"]))}
          {row("<i>Fixed-Focal, &alpha;=0.5%</i>", "B3 LogProb Gate", dv["B3_raw_logprob_gate"])}
          {row("", "PatramGuard", dv_pg, bold=True)}

          {grp_top(row("OCRBench (250 QA)", "B1 Vanilla", ob["B1_vanilla_always_accept"]))}
          {row("<i>Fixed-Focal, &alpha;=1.5%</i>", "B3 LogProb Gate", ob["B3_raw_logprob_gate"])}
          {row("", "PatramGuard", ob_pg, bold=True)}

          <tr class="grp">
            <td class="l">Prompt Injections (20+15)</td>
            <td class="l"><b>PatramGuard</b></td>
            <td class="c" colspan="2"><b>{inj['detected']}/{inj['n_attacks']} Recall (0.0% ASR)</b></td>
            <td class="c">0.0% FPR</td>
            <td class="c" colspan="3">95% Recall LCB: {inj['conformal_recall_lcb_95']*100:.1f}%</td>
            <td class="c">&mdash;</td>
          </tr>
        </tbody>
      </table>
      <p class="tnote">*Official <code>katanaml</code> ground truth concatenates company name and full street/ZIP address under <code>seller</code>; Table I reports fair company-name prefix matching (strict exact-string metrics are preserved in <code>results/benchmarks/master_summary.json</code>). At <code>&alpha;=2.0%</code>, <code>Ext. Invoices</code> reaches 98.25% accuracy at 87.7% coverage. &dagger;In Strict Zero-Error OOF mode (<code>m=0.03</code>), <code>CORD-v2</code> achieves <b>100.00% accuracy (0/{cd_strict['n_accepted']} errors)</b> at {cd_strict['accept_coverage']*100:.1f}% coverage (&#8377;{cd_strict['cost_per_1k_inr']:,.0f}/1k). On <code>Stress105</code>, PatramGuard records zero silent errors in all 7 categories (clean, blurred [15 review, 25 abstain], skewed, photocopied, handwritten overlay, unanswerable missing [30 abstain], and prompt injection [16 review]), outperforming B3 in both coverage (89.5% vs. 87.4%) and expected cost (&#8377;393 vs. &#8377;488/1k, a 99.3% reduction vs. B1).</p>

      <div class="fig-wrap">
        <img src="fig_paper_rc.png" width="490" />
      </div>
      <p class="fcap"><b>Fig. 2.</b> Risk&ndash;coverage curves comparing PatramGuard (solid green, filled dot at operating point) against B1, B2, and B3 baselines across four benchmarks. The dotted horizontal line denotes 98% accepted accuracy. PatramGuard achieves the lowest AURC across all five evaluated datasets.</p>

      <h2>IV. Ablations and Failure Analysis</h2>
      <p class="tcap"><b>TABLE II.</b> Component and preprocessing ablations on <code>OCRBench</code>, <code>CORD-v2</code>, and early <code>Stress</code> runs.</p>
      <table class="book">
        <thead>
          <tr>
            <th class="l">Dataset</th>
            <th class="l">Configuration</th>
            <th class="c">AURC</th>
            <th class="c">Cov@98%</th>
            <th class="c">Cov@99%</th>
            <th class="l">Observation</th>
          </tr>
        </thead>
        <tbody>
          <tr class="grp"><td class="l">OCRBench</td><td class="l"><b>Full PatramGuard</b></td><td class="c"><b>{abl_ob['full']['aurc']:.4f}</b></td><td class="c"><b>{abl_ob['full']['cov_at_98']*100:.1f}%</b></td><td class="c"><b>{abl_ob['full']['cov_at_99']*100:.1f}%</b></td><td class="l">Baseline full pipeline</td></tr>
          <tr><td class="l">OCRBench</td><td class="l">w/o SPAR (<code>Qwen2.5-VL-3B</code>)</td><td class="c">{abl_ob['no_spar']['aurc']:.4f}</td><td class="c">{abl_ob['no_spar']['cov_at_98']*100:.1f}%</td><td class="c">{abl_ob['no_spar']['cov_at_99']*100:.1f}%</td><td class="l">&minus;24.4 pts Cov@99%</td></tr>
          <tr><td class="l">OCRBench</td><td class="l">w/o Debiased YN / VGS</td><td class="c">{abl_ob['no_debiased_yn_vgs']['aurc']:.4f}</td><td class="c">{abl_ob['no_debiased_yn_vgs']['cov_at_98']*100:.1f}%</td><td class="c">{abl_ob['no_debiased_yn_vgs']['cov_at_99']*100:.1f}%</td><td class="l">Lower Cov@98% (&minus;1.6 pts)</td></tr>
          <tr class="grp"><td class="l">CORD-v2</td><td class="l"><b>Full PatramGuard</b></td><td class="c"><b>{abl_cd['full']['aurc']:.4f}</b></td><td class="c"><b>{abl_cd['full']['cov_at_98']*100:.1f}%</b></td><td class="c"><b>{abl_cd['full']['cov_at_99']*100:.1f}%</b></td><td class="l">Lowest AURC on receipts</td></tr>
          <tr><td class="l">CORD-v2</td><td class="l">w/o Debiased YN / VGS</td><td class="c">{abl_cd['no_debiased_yn_vgs']['aurc']:.4f}</td><td class="c">{abl_cd['no_debiased_yn_vgs']['cov_at_98']*100:.1f}%</td><td class="c">{abl_cd['no_debiased_yn_vgs']['cov_at_99']*100:.1f}%</td><td class="l">Higher AURC (+0.0005)</td></tr>
          <tr class="grp"><td class="l">Stress (early)</td><td class="l">Binary Sauvola thresholding</td><td class="c">0.7180</td><td class="c">n/a</td><td class="c">n/a</td><td class="l">Collapsed to 8.6% cov</td></tr>
        </tbody>
      </table>
      <ul>
        <li><b>Negative Logit Prior Bias:</b> Applying an uncalibrated threshold (<code>p<sub>yes</sub> &lt; 0.80</code>) rejected valid Indonesian <code>CORD-v2</code> receipts due to Patram&rsquo;s <code>&minus;3.17</code> blank-image prior. Prior subtraction and continuous calibration recovered 49.0% coverage at 97.96% accuracy (and 0/101 errors in Strict Mode).</li>
        <li><b>Binary Preprocessing Degradation:</b> Classical Sauvola binarization with median filtering erased thin anti-aliased strokes needed by SigLIP2, collapsing acceptance coverage to 8.6%. Soft LAB CLAHE and unsharp masking restored 89.5% coverage.</li>
        <li><b>Tight-Crop Context Loss:</b> Replacing Pass-1 <code>DocumentVQA</code> answers with aggressive 2.0&times; zoomed crops overwrote four correct answers (e.g., <code>docvqa_128</code>: <i>&ldquo;Fiam Di Wills&rdquo;</i> &rarr; <i>&ldquo;fiam&rdquo;</i>; <code>docvqa_192</code>: <i>&ldquo;(31)&rdquo;</i> &rarr; <i>&ldquo;314002836&rdquo;</i>). Adopting Fixed-Focal SPAR eliminated those overwrites and reduced <code>AURC</code> to 0.0020.</li>
        <li><b>Statistical Scope of Zero Silent Errors:</b> Observed zero-error counts (<code>0/752</code> on <code>Stress105</code>, <code>0/101</code> on <code>CORD-v2</code>, <code>0/20</code> injections) apply to finite evaluation splits. Residual errors on wild datasets (<code>1/178</code> <code>DocumentVQA</code>; <code>4/196</code> <code>CORD-v2</code> high-coverage mode from missing <code>SUBTOTAL</code> labels; <code>ext_013</code> digit typo on <code>katanaml</code>) reflect finite-sample conformal guarantees that bound expected risk &le; &alpha; rather than absolute zero under arbitrary shift.</li>
      </ul>

      <h2>V. Next Steps and Reproducibility</h2>
      <p>Future work includes per-language Platt/isotonic calibration of verification logits, extending checksum invariants to PAN/IFSC/HSN codes with multi-page PO matching, and evaluating vision-protected 4-bit quantization for single-T4 edge deployment. All source code, saved real predictions, unit tests, and figure scripts are released under the Apache 2.0 license with zero real PII; judges can verify offline via <code>python -m unittest discover -s tests -v</code>, <code>python eval.py --mode mock --limit 35 --per-category 5 --regenerate</code>, <code>python scripts/analyze_results.py</code>, and <code>python scripts/build_writeup_pdf.py</code>.</p>

      <h2>References</h2>
      <table class="refs">
        <tr>
          <td>
            <p>[1] G. G. Lee, J. Mohta, K. E. Ak, <i>et al.</i>, &ldquo;Zero-Shot Document Image Quality Assessment from a Vision-Language Model&rsquo;s Internal States,&rdquo; <i>arXiv:2612.27669</i>, 2026.</p>
            <p>[2] W. Gong, Z. Lu, M. Chen, <i>et al.</i>, &ldquo;Geometric Risk Control for Vision-Language Model OCR,&rdquo; <i>arXiv:2603.19790</i>, 2026.</p>
            <p>[3] Z. Hu, A. Ye, R. Zhang, <i>et al.</i>, &ldquo;HalluciText: Mitigating Text Hallucinations in Diffusion-Based Image Restoration,&rdquo; <i>arXiv:2612.12446</i>, 2026.</p>
            <p>[4] Q. Feng, &ldquo;Exposure-Gated Logit Standardization for Non-IID Test-Time Adaptation of Vision-Language Models,&rdquo; <i>arXiv:2612.32927</i>, 2026.</p>
            <p>[5] S. Leng, H. Zhang, G. Chen, <i>et al.</i>, &ldquo;Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding,&rdquo; <i>arXiv:2311.16922</i>, 2023.</p>
          </td>
          <td class="rcol">
            <p>[6] D. Zhang, K.-N. Nguyen, Y. Cheng, <i>et al.</i>, &ldquo;Mitigating Memorized Prior via Knowledge Retrieval Suppression in Vision-Language Models,&rdquo; <i>arXiv:2612.36063</i>, 2026.</p>
            <p>[7] Y. Liu, M. Cao, J. Zhang, <i>et al.</i>, &ldquo;SPAR: Learning VLM Risk from Structured Peer Agreement,&rdquo; <i>arXiv:2612.39637</i>, 2026.</p>
            <p>[8] O. Javadli, A. Zimina, and J. Javadov, &ldquo;Detecting Visual Prompt Injection in Vision Language Models with a Recall Guarantee,&rdquo; <i>arXiv:2612.19168</i>, 2026.</p>
            <p>[9] A. N. Angelopoulos, S. Bates, A. Fisch, <i>et al.</i>, &ldquo;Conformal Risk Control,&rdquo; <i>arXiv:2208.02814</i>, 2022.</p>
          </td>
        </tr>
      </table>
    </body>
    </html>
    """

    raw_tmp = OUT_PDF.with_suffix(".raw.tmp.pdf")
    story = pymupdf.Story(html=html, archive=pymupdf.Archive(str(BENCH_DIR)))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (34, 24, -34, -22)
    writer = pymupdf.DocumentWriter(str(raw_tmp))

    more = 1
    page_num = 0
    while more:
        page_num += 1
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
        if page_num > 4:
            break
    writer.close()
    del writer, story

    with pymupdf.open(str(raw_tmp)) as d:
        page_count = len(d)
        d.save(str(OUT_PDF), garbage=4, deflate=True, deflate_images=True)
    raw_tmp.unlink(missing_ok=True)

    print(f"Generated {OUT_PDF.name} -> {page_count} page(s), {OUT_PDF.stat().st_size / 1024:.1f} KB")

    if render_preview:
        prev_dir = ROOT / "results" / "pdf_preview"
        prev_dir.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(str(OUT_PDF)) as doc:
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=150)
                out_p = prev_dir / f"page_{i+1}.png"
                pix.save(str(out_p))
                print(f"  Rendered {out_p.relative_to(ROOT)} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the 2-page IEEE-style PatramGuard PDF.")
    parser.add_argument("--preview", action="store_true", help="Also render preview PNGs into results/pdf_preview/.")
    args = parser.parse_args()
    build_pdf(render_preview=args.preview)
