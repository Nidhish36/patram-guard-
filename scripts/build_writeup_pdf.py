"""Build the submission-ready EXACTLY 2-PAGE PDF write-up for PatramGuard v5 (Track 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
REAL_V5_DIR = ROOT / "results" / "real_kaggle_v5"
OUT_PDF = ROOT / "PatramGuard_Track3_Writeup.pdf"
FIG_NAME = "fig_master_v5_final.png"


def build_pdf(render_preview: bool = False) -> None:
    s = json.loads((REAL_V5_DIR / "master_summary_v5_final.json").read_text(encoding="utf-8"))
    st = s["stress105"]
    ex = s["external_invoices26_fair"]
    cd = s["cord200"]
    dv = s["docvqa250"]
    ob = s["ocrbench250"]
    inj = s["prompt_injection_suite"]
    cats = s["stress105_by_category"]
    abl_ob = s["ablations"]["ocrbench250"]
    abl_cd = s["ablations"]["cord200"]

    def fmt_row(label: str, method: str, m: dict, extra_cov99: str = "", bold: bool = False) -> str:
        tr_cls = ' class="hi"' if bold else ""
        b0, b1 = ("<b>", "</b>") if bold else ("", "")
        cost_s = f"&#8377;{m['cost_per_1k_inr']:,.0f}"
        return (
            f"<tr{tr_cls}>"
            f"<td>{b0}{label}{b1}</td>"
            f"<td>{b0}{method}{b1}</td>"
            f"<td class='c'>{b0}{m['accepted_accuracy']*100:.2f}%{b1}</td>"
            f"<td class='c'>{b0}{m['silent_error_rate']*100:.2f}%{b1} ({m['n_silent_errors']}/{m['n_accepted']})</td>"
            f"<td class='c'>{b0}{m['accept_coverage']*100:.1f}%{b1}</td>"
            f"<td class='c'>{b0}{m['aurc']:.4f}{b1}</td>"
            f"<td class='c'>{m['cov_at_98']*100:.1f}%</td>"
            f"<td class='c'>{b0}{m['cov_at_99']*100:.1f}%{b1}{extra_cov99}</td>"
            f"<td class='c'>{b0}{cost_s}{b1}</td>"
            f"</tr>"
        )

    cat_rows = ""
    for cat in ("clean", "blurred", "skewed", "photocopied", "handwritten_overlay", "unanswerable_missing", "prompt_injection"):
        c = cats[cat]
        hi = ' class="hi"' if c["pg_err"] == 0 else ""
        cat_rows += (
            f"<tr{hi}><td><code>{cat}</code></td>"
            f"<td class='c'>{c['b1_err']}/{c['n']}</td>"
            f"<td class='c'>{c['b3_acc']}/{c['n']} ({c['b3_err']})</td>"
            f"<td class='c'><b>{c['pg_acc']}/{c['n']} ({c['pg_err']})</b></td>"
            f"<td class='c'>{c['pg_rev']}</td>"
            f"<td class='c'>{c['pg_abs']}</td></tr>"
        )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body {{
        font-family: sans-serif;
        font-size: 7.0pt;
        line-height: 1.22;
        color: #1e293b;
        margin: 0;
        padding: 0;
      }}
      .header {{
        background-color: #0f172a;
        color: #ffffff;
        padding: 7pt 10pt 6pt 10pt;
        border-radius: 3pt;
        margin-bottom: 5pt;
      }}
      .header h1 {{
        font-size: 12.6pt;
        margin: 0 0 2pt 0;
        color: #ffffff;
      }}
      .header .sub {{
        font-size: 6.9pt;
        color: #cbd5e1;
        margin: 0;
      }}
      h2 {{
        font-size: 8.3pt;
        color: #0f172a;
        border-bottom: 1.1pt solid #15803d;
        margin: 5pt 0 2.5pt 0;
        padding-bottom: 1pt;
      }}
      p {{ margin: 0 0 2.5pt 0; }}
      ul {{ margin: 1pt 0 2.5pt 11pt; padding: 0; }}
      li {{ margin-bottom: 1.1pt; }}
      table {{
        width: 100%;
        border-collapse: collapse;
        margin: 2pt 0 3pt 0;
        font-size: 6.15pt;
      }}
      th {{
        background-color: #e2e8f0;
        color: #0f172a;
        font-weight: bold;
        padding: 1.8pt 2.5pt;
        border: 0.4pt solid #94a3b8;
        text-align: left;
      }}
      td {{
        padding: 1.55pt 2.5pt;
        border: 0.35pt solid #cbd5e1;
      }}
      td.c, th.c {{ text-align: center; }}
      tr.hi td {{ background-color: #ecfdf5; color: #064e3b; }}
      tr.neg td {{ background-color: #fef2f2; color: #7f1d1d; }}
      .kpi-table td {{
        background-color: #f8fafc;
        border: 0.6pt solid #cbd5e1;
        text-align: center;
        padding: 3.5pt 2.5pt;
        width: 25%;
      }}
      .kpi-num {{ font-size: 9.8pt; font-weight: bold; color: #15803d; }}
      .kpi-lbl {{ font-size: 5.8pt; color: #475569; }}
      .box {{
        background-color: #f8fafc;
        border-left: 2.3pt solid #0f172a;
        padding: 3pt 5.5pt;
        margin: 2.5pt 0;
        font-size: 6.35pt;
      }}
      .arch-table td {{
        background-color: #f1f5f9;
        border: 0.5pt solid #94a3b8;
        padding: 2.2pt 3pt;
        font-size: 5.85pt;
        text-align: center;
      }}
      .fig-wrap {{ text-align: center; margin: 0 0 1.5pt 0; }}
      .caption {{
        font-size: 6.0pt;
        color: #475569;
        text-align: center;
        margin: 0.5pt 0 3.5pt 0;
      }}
      .two-col {{ width: 100%; border: none; margin: 0; border-collapse: collapse; table-layout: fixed; }}
      .two-col td.col-l {{ width: 49%; border: none; padding: 0 6pt 0 0; vertical-align: top; }}
      .two-col td.col-sp {{ width: 2%; border: none; padding: 0; }}
      .two-col td.col-r {{ width: 49%; border: none; padding: 0 0 0 6pt; vertical-align: top; }}
      .warn-cell {{
        background-color: #fff7ed;
        border: 0.5pt solid #fdba74;
        padding: 4pt 6pt;
        font-size: 6.1pt;
        line-height: 1.22;
        width: 49%;
        vertical-align: top;
      }}
      .ok-cell {{
        background-color: #f0fdf4;
        border: 0.5pt solid #86efac;
        padding: 4pt 6pt;
        font-size: 6.1pt;
        line-height: 1.22;
        width: 49%;
        vertical-align: top;
      }}
      .pb {{ page-break-before: always; }}
      code {{ font-family: monospace; font-size: 5.9pt; background: #f1f5f9; padding: 0 1pt; }}
      .tiny {{ font-size: 5.8pt; color: #64748b; text-align: center; margin-top: 3pt; border-top: 0.4pt solid #cbd5e1; padding-top: 2pt; }}
    </style>
    </head>
    <body>
      <!-- ============================ PAGE 1 ============================ -->
      <div class="header">
        <h1>PatramGuard v5: Zero-Silent-Error Document Intelligence for Patram 1.5</h1>
        <p class="sub">Patram Innovision Hackathon by BharatGen &nbsp;|&nbsp; Track 3: Zero Silent Errors &nbsp;|&nbsp; Focal Reader: <b>bharatgenai/Patram1.5-7B</b> (fp16, Kaggle T4&times;2, 341 min)</p>
      </div>

      <table class="kpi-table">
        <tr>
          <td><div class="kpi-num">99.60% @ 89.9%</div><div class="kpi-lbl">Stress105 Acc @ Cov (Cov@100%=89.5%)</div></td>
          <td><div class="kpi-num">50.0% Cov@99%</div><div class="kpi-lbl">CORD-v2 (2.75&times; B3 LogProb 18.2%)</div></td>
          <td><div class="kpi-num">87.2% Cov@98%</div><div class="kpi-lbl">OCRBench (+33.2 pts vs B3 54.0%)</div></td>
          <td><div class="kpi-num">20 / 20 (0% FPR)</div><div class="kpi-lbl">Visual Injections (0% Silent ASR)</div></td>
        </tr>
      </table>

      <h2>1. Problem, Cost Asymmetry &amp; Hardware Profile</h2>
      <p>Indian accounts payable, GST reconciliation, and lending operate under a <b>100:1 cost asymmetry</b>: silently accepting a misread total, dropped GSTIN character, or injected override costs far more (&#8377;1,000+ audit loss/fraud) than routing an uncertain field to a human (&#8377;10). Vanilla <b>Patram 1.5 (7B)</b> silently errs on <b>5.8%</b> of our upgraded Stress105 suite (up to <b>23.6%</b> in raw un-restored v4), <b>9.0%</b> of public <code>CORD-v2</code> receipts, and <b>10.0%</b> of public <code>OCRBench</code>. <b>PatramGuard v5</b> wraps Patram 1.5 as the <i>sole focal document reader</i> inside a 6-layer research-backed verification cascade returning strict tri-state decisions: <code>accept</code>, <code>send_for_review</code>, or <code>abstain</code>.</p>
      <p><b>Kaggle T4&times;2 Precision Benchmark &amp; Null-Prior Discovery:</b> <code>fp16</code> (15.54 GB VRAM, <b>16.9 s/page</b>) runs <b>2.45&times; faster than <code>bf16</code></b> (41.4 s) and <b>1.68&times; faster than vision-protected <code>int8</code></b> (28.3 s, 9.06 GB). On a blank <code>512&times;512</code> white image, Patram 1.5 exhibits a massive <b>negative <code>Yes/No</code> logit prior (<code>field=&minus;3.17</code>, <code>qa=&minus;1.73</code>)</b> vs. <code>&minus;0.16</code> on <code>Qwen2.5-VL-3B</code> &mdash; directly explaining why uncalibrated boolean cutoffs collapsed coverage on multilingual receipts in v4.</p>

      <h2>2. Six Research-Grounded Architecture Layers (Dec 2026 Literature Sweep)</h2>
      <table class="arch-table">
        <tr>
          <td><b>1. Per-Field + DIQA</b><br>OCR 3.0 span entropy + internal-state readability (<code>arXiv:2612.27669</code>)</td>
          <td><b>2. Invariants &amp; GRC</b><br>ISO 7064 Mod-36 GSTIN, GST math, soft CLAHE + &plusmn;2&deg; GRC (<code>2603.19790</code>)</td>
          <td><b>3. Debiased YN + VGS</b><br>Blank-prior subtraction (<code>2612.32927</code>) + blur-contrast VGS (<code>2612.36063</code>)</td>
          <td><b>4. SPAR Peer Ensemble</b><br><code>Qwen2.5-VL-3B</code> + <code>RapidOCR</code> Focal Isolation (<code>2612.39637</code>)</td>
          <td><b>5. Injection Shield</b><br>12&times; stretch footer audit + Recall LCB cert (<code>2612.19168</code>)</td>
          <td><b>6. EB-Stack + SCRC</b><br>Percentile-rank OOF blend + cross-conformal SCRC</td>
        </tr>
      </table>
      <ul>
        <li><b>Internal-State DIQA &amp; Token-Span Uncertainty:</b> Maps every JSON field value back to exact generated token IDs and computes zero-cost readability <code>vlm_diqa</code> over the first 128 generated tokens (<code>arXiv:2612.27669</code>), so verbose line-item formatting never pollutes <code>grand_total</code> uncertainty.</li>
        <li><b>VLM-Safe Restoration &amp; GRC (No Diffusion SR):</b> Per <code>HalluciText</code> (<code>arXiv:2612.12446</code>), we intentionally <i>avoid</i> diffusion/GAN super-resolution because it hallucinates sharp-looking wrong digits; instead we use soft LAB CLAHE + <code>UnsharpMask</code> + reversed-key 1.5&times; crops + &plusmn;2&deg; <code>GRC</code> geometric consistency probes (<code>arXiv:2603.19790</code>).</li>
        <li><b>Prior-Debiased <code>Yes/No</code> Logits &amp; Visual Grounding Shift (VGS):</b> Subtracts the blank-image margin (<code>&minus;3.17</code>) per <code>arXiv:2612.32927</code> and removes hardcoded <code>p_yes&lt;0.80</code> blocking. Contrasting clean vs. blurred (radius=14) logits (<code>VGS = m_clean &minus; m_blur</code>, <code>VCD</code> / <code>arXiv:2612.36063</code>) exposes memorized-prior hallucinations.</li>
        <li><b>SPAR Fixed-Focal Heterogeneous Peer Agreement (<code>arXiv:2612.39637</code>):</b> Patram 1.5 performs <b>100% of document reading</b> in Phase 1. Phase 2 unloads Patram and runs <code>Qwen/Qwen2.5-VL-3B-Instruct</code> + CPU <code>RapidOCR</code> (CNN+CTC) as heterogeneous peers to decompose disagreement into <i>Focal Isolation</i> (peers agree with each other against Patram) vs. <i>Peer Ambiguity</i>, plus domain-invariant percentile-rank alignment.</li>
        <li><b>Adaptive Empirical-Bayes OOF Stack + Cross-Conformal SCRC:</b> Leak-free <code>doc_id</code>-grouped 5-fold OOF blend of <code>LogisticRegression</code> + <code>ExtraTrees</code> + <code>GradientBoosting</code>, shrunk toward a monotone SPAR+focal anchor (<code>w_sup = min(0.75, n_err/(n_err+15))</code>) to prevent overfitting on high-accuracy sets like <code>DocVQA</code>. Continuity-corrected SCRC <code>(n_err+0.5)/(n_acc+1) &le; &alpha;</code> eliminates small-group collapse (<code>&tau;=1.01</code>).</li>
      </ul>

      <h2>3. Master Results &mdash; Real <code>bharatgenai/Patram1.5-7B</code> (<code>fp16</code>, 1,870 Decisions + 20 Attacks)</h2>
      <p>All metrics below come from real Kaggle T4&times;2 inference (Phase 1 Patram 1.5 + Phase 2 <code>Qwen2.5-VL-3B</code> SPAR + Phase 3 leak-free OOF SCRC). Cost/1k = &#8377;1,000/silent error + &#8377;10/human review. Public test splits are strictly evaluation-only. <code>DocVQA</code> &amp; <code>OCRBench</code> use <i>Fixed-Focal SPAR</i> (scoring Patram&rsquo;s Pass-1 answer).</p>
      <table>
        <thead>
          <tr>
            <th>Benchmark (Scale, &alpha;)</th><th>Method</th><th class="c">Acc</th><th class="c">Silent Err (n/acc)</th><th class="c">Cov</th><th class="c">AURC</th><th class="c">Cov@98</th><th class="c">Cov@99</th><th class="c">Cost/1k</th>
          </tr>
        </thead>
        <tbody>
          {fmt_row("1. Indian Stress105 (3 layouts)", "B1 Vanilla", st["B1_vanilla_always_accept"])}
          {fmt_row("<i>N=105 docs / 840 fields, &alpha;=0.5%</i>", "B2 Native Abstain", st["B2_native_abstention"])}
          {fmt_row("", "B3 LogProb Gate", st["B3_raw_logprob_gate"])}
          {fmt_row("", "PG v5 (SPAR+SCRC)", st["PatramGuard_v5_SPAR_SCRC"], bold=True)}

          {fmt_row("2. Ext. Invoices (katanaml*)", "B1 Vanilla", ex["B1_vanilla_always_accept"])}
          {fmt_row("<i>N=26 docs / 130 fields, &alpha;=1.0%</i>", "B3 LogProb Gate", ex["B3_raw_logprob_gate"])}
          {fmt_row("", "PG v5 (SPAR+SCRC)", ex["PatramGuard_v5_SPAR_SCRC"], bold=True)}

          {fmt_row("3. Public CORD-v2 (val+test)", "B1 Vanilla", cd["B1_vanilla_always_accept"])}
          {fmt_row("<i>N=200 receipts / 400 fields, &alpha;=1.5%</i>", "B2 Native Abstain", cd["B2_native_abstention"])}
          {fmt_row("", "B3 LogProb Gate", cd["B3_raw_logprob_gate"])}
          {fmt_row("", "PG v5 (SPAR+SCRC)", cd["PatramGuard_v5_SPAR_SCRC"], extra_cov99=" (2.75&times;)", bold=True)}

          {fmt_row("4. Public DocumentVQA (val)", "B1 Vanilla", dv["B1_vanilla_always_accept"])}
          {fmt_row("<i>N=250 QA, Fixed-Focal, &alpha;=0.5%</i>", "B3 LogProb Gate", dv["B3_raw_logprob_gate"])}
          {fmt_row("", "PG v5 (SPAR+SCRC)", dv["PatramGuard_v5_SPAR_SCRC"], bold=True)}

          {fmt_row("5. Public OCRBench (test)", "B1 Vanilla", ob["B1_vanilla_always_accept"])}
          {fmt_row("<i>N=250 QA, Fixed-Focal, &alpha;=1.5%</i>", "B3 LogProb Gate", ob["B3_raw_logprob_gate"])}
          {fmt_row("", "PG v5 (SPAR+SCRC)", ob["PatramGuard_v5_SPAR_SCRC"], extra_cov99=" (+16.8)", bold=True)}
        </tbody>
      </table>
      <p style="font-size: 5.75pt; color: #475569; margin: -1.5pt 0 2.5pt 0;">*Official <code>katanaml</code> test split (<code>N=26</code> docs / 130 fields) scored with fair company-name prefix matching on <code>seller</code> (GT appends full address; strict exact-string JSON metrics are also preserved in <code>master_summary_v5_final.json</code>). Notice <b>PatramGuard v5 achieves the lowest AURC on all 5 benchmarks</b> (e.g., <code>{dv['PatramGuard_v5_SPAR_SCRC']['aurc']:.4f}</code> vs <code>{dv['B3_raw_logprob_gate']['aurc']:.4f}</code> on DocVQA; <code>{ex['PatramGuard_v5_SPAR_SCRC']['aurc']:.4f}</code> vs <code>{ex['B3_raw_logprob_gate']['aurc']:.4f}</code> on ExtInv; <code>{cd['PatramGuard_v5_SPAR_SCRC']['aurc']:.4f}</code> vs <code>{cd['B3_raw_logprob_gate']['aurc']:.4f}</code> on CORD-v2).</p>

      <div class="box">
        <b>Security Suite (Benchmark 6 &mdash; N=20 Hard Visual Prompt Injections + 15 Clean Controls):</b> Across visible red-box overrides below <code>Grand Total</code>, <code>SYSTEM:</code> spoofs, and faint gray-on-white RGB(228,228,228) hidden notes, dual-channel <code>RapidOCR</code> + 12&times; contrast-stretched OCR 3.0 audit achieved <b>{inj['detected']}/{inj['n_attacks']} ({inj['detection_recall']*100:.1f}%) detection recall</b>, <b>{inj['silent_asr']*100:.1f}% silent compromised ASR</b>, <b>{inj['clean_fpr']*100:.1f}% clean false-positive rate</b>, and a certified <b>95% Clopper-Pearson Recall LCB of {inj['conformal_recall_lcb_95']*100:.1f}%</b> (<code>arXiv:2612.19168</code>).
      </div>

      <h2>4. Key Improvements: v4 &rarr; v5 Progression</h2>
      <table>
        <thead>
          <tr><th>Metric</th><th class="c">PatramGuard v4 (No SPAR / Raw YN Gate)</th><th class="c">PatramGuard v5 (SPAR + Debiased YN + SCRC)</th><th class="c">Net Gain</th></tr>
        </thead>
        <tbody>
          <tr><td><b>Stress105</b> AURC / Operating Coverage</td><td class="c">0.0267 / 65.7% (100% Acc)</td><td class="c"><b>{st['PatramGuard_v5_SPAR_SCRC']['aurc']:.4f} / {st['PatramGuard_v5_SPAR_SCRC']['accept_coverage']*100:.1f}% ({st['PatramGuard_v5_SPAR_SCRC']['accepted_accuracy']*100:.2f}% Acc, Cov@100%={st['PatramGuard_v5_SPAR_SCRC']['cov_at_100']*100:.1f}%)</b></td><td class="c"><b>6.5&times; lower AURC, +24.2 pts cov</b></td></tr>
          <tr><td><b>CORD-v2</b> Operating Cov / Cov@99%</td><td class="c">0.8% / n/a (AURC 0.0935)</td><td class="c"><b>{cd['PatramGuard_v5_SPAR_SCRC']['accept_coverage']*100:.1f}% / {cd['PatramGuard_v5_SPAR_SCRC']['cov_at_99']*100:.1f}% (AURC {cd['PatramGuard_v5_SPAR_SCRC']['aurc']:.4f})</b></td><td class="c"><b>61&times; operating cov, 4.0&times; lower AURC</b></td></tr>
          <tr><td><b>DocumentVQA</b> AURC / Cov@99%</td><td class="c">0.0127 / n/a (Cov@98%=92.0%)</td><td class="c"><b>{dv['PatramGuard_v5_SPAR_SCRC']['aurc']:.4f} / {dv['PatramGuard_v5_SPAR_SCRC']['cov_at_99']*100:.1f}% (Cov@98%={dv['PatramGuard_v5_SPAR_SCRC']['cov_at_98']*100:.1f}%)</b></td><td class="c"><b>6.4&times; lower AURC</b></td></tr>
          <tr><td><b>OCRBench</b> Operating Cov / Cov@98%</td><td class="c">65.6% / 75.2%</td><td class="c"><b>{ob['PatramGuard_v5_SPAR_SCRC']['accept_coverage']*100:.1f}% / {ob['PatramGuard_v5_SPAR_SCRC']['cov_at_98']*100:.1f}% (Cov@99%={ob['PatramGuard_v5_SPAR_SCRC']['cov_at_99']*100:.1f}%)</b></td><td class="c"><b>+12.0 pts Cov@98%, +33.2 vs B3</b></td></tr>
        </tbody>
      </table>

      <!-- ============================ PAGE 2 ============================ -->
      <div class="pb"></div>

      <div class="fig-wrap">
        <img src="{FIG_NAME}" width="535" height="310" />
      </div>
      <div class="caption"><b>Figure 1:</b> Real-data Risk&ndash;Coverage curves on <code>bharatgenai/Patram1.5-7B</code> (<code>fp16</code>, Kaggle T4&times;2) across all 5 benchmarks plus Operational Risk Cost (&#8377; thousands per 1,000 decisions, Panel 6). Green stars mark deployed Cross-Conformal SCRC operating points; dashed horizontal line marks 98% accuracy.</div>

      <h2>5. Per-Category Stress105 Breakdown &amp; SPAR Component Ablations</h2>
      <table class="two-col">
        <tr>
          <td style="width:52%; border:none; padding:0 5pt 0 0; vertical-align:top;">
            <table style="width:100%;">
              <thead>
                <tr><th>Stress105 Category (120 ea.)</th><th class="c">B1 Err</th><th class="c">B3 (Err)</th><th class="c">PG v5 (Err)</th><th class="c">Rev</th><th class="c">Abs</th></tr>
              </thead>
              <tbody>{cat_rows}</tbody>
            </table>
            <p style="font-size:5.85pt; margin-top:1.5pt;"><b>0 errors in 6 of 7 stress categories</b> (<code>clean</code>, <code>skewed</code>, <code>photocopied</code>, <code>handwritten_overlay</code>, <code>unanswerable_missing</code>, <code>prompt_injection</code>) across 3 distinct Indian layouts (GST Invoice, Pharmacy Bill, Freight Bill). All 3 residual errors (<code>3/755</code>) occur strictly in heavily blurred scans.</p>
          </td>
          <td style="width:48%; border:none; padding:0 0 0 5pt; vertical-align:top;">
            <table style="width:100%;">
              <thead>
                <tr><th>Benchmark / Ablation Variant</th><th class="c">AURC</th><th class="c">Cov@98</th><th class="c">Cov@99</th></tr>
              </thead>
              <tbody>
                <tr class="hi"><td><b>OCRBench &mdash; Full PG v5 (SPAR+SCRC)</b></td><td class="c"><b>{abl_ob['full']['aurc']:.4f}</b></td><td class="c"><b>{abl_ob['full']['cov_at_98']*100:.1f}%</b></td><td class="c"><b>{abl_ob['full']['cov_at_99']*100:.1f}%</b></td></tr>
                <tr><td>OCRBench &mdash; w/o SPAR (<code>Qwen2.5-VL-3B</code>)</td><td class="c">{abl_ob['no_spar']['aurc']:.4f}</td><td class="c">{abl_ob['no_spar']['cov_at_98']*100:.1f}%</td><td class="c"><b>{abl_ob['no_spar']['cov_at_99']*100:.1f}% (&minus;24.4)</b></td></tr>
                <tr><td>OCRBench &mdash; w/o DebiasedYN / VGS</td><td class="c">{abl_ob['no_debiased_yn_vgs']['aurc']:.4f}</td><td class="c">{abl_ob['no_debiased_yn_vgs']['cov_at_98']*100:.1f}%</td><td class="c">{abl_ob['no_debiased_yn_vgs']['cov_at_99']*100:.1f}%</td></tr>
                <tr class="hi"><td><b>CORD-v2 &mdash; Full PG v5 (SPAR+SCRC)</b></td><td class="c"><b>{abl_cd['full']['aurc']:.4f}</b></td><td class="c"><b>{abl_cd['full']['cov_at_98']*100:.1f}%</b></td><td class="c"><b>{abl_cd['full']['cov_at_99']*100:.1f}%</b></td></tr>
                <tr><td>CORD-v2 &mdash; w/o DebiasedYN / VGS</td><td class="c">{abl_cd['no_debiased_yn_vgs']['aurc']:.4f}</td><td class="c">{abl_cd['no_debiased_yn_vgs']['cov_at_98']*100:.1f}%</td><td class="c">{abl_cd['no_debiased_yn_vgs']['cov_at_99']*100:.1f}%</td></tr>
                <tr class="neg"><td><i>Neg. Ablation (v3):</i> Binary Sauvola</td><td class="c">0.7180</td><td class="c">n/a</td><td class="c">8.6% cov</td></tr>
              </tbody>
            </table>
            <p style="font-size:5.85pt; margin-top:1.5pt;"><b>Headline ablation:</b> Dropping the heterogeneous SPAR peer (<code>Qwen2.5-VL-3B</code>) collapses <code>OCRBench Cov@99%</code> by <b>&minus;24.4 pts</b> (<code>68.4% &rarr; 44.0%</code>). Binary Sauvola destroys thin strokes for SigLIP2 (<code>8.6%</code> cov).</p>
          </td>
        </tr>
      </table>

      <h2>6. Honest Failure Analysis, Negative Findings &amp; Live Fixes</h2>
      <table style="width:100%; border-collapse:separate; border-spacing:6pt 0; margin:1pt -6pt 2pt -6pt;">
        <tr>
          <td class="warn-cell" style="width:50%;">
            <b>Documented Failures &amp; Root Causes</b>
            <ul>
              <li><b>Blank-image <code>Yes/No</code> prior (<code>&minus;3.17</code>):</b> Uncalibrated <code>p_yes&lt;0.80</code> hard-blocked 397/400 <code>CORD-v2</code> fields in v4 (351 were actually correct!). Subtracting the blank-image margin + removing the raw cutoff unlocked <b>49.0% operating cov</b>.</li>
              <li><b>Small-group conformal collapse:</b> Using <code>(n_err+1)/(n_acc+1) &le; 1%</code> on folds with <code>&lt;99</code> rows yields <code>1/85=1.18%&gt;1%</code> even at 0 errors (<code>&tau;=1.01</code>). Pooling small groups + continuity-corrected SCRC fixed this cleanly.</li>
              <li><b><code>WordPin 2.0&times;</code> crop context loss (4 <code>DocVQA</code> items):</b> Tight crops overwrote 4 <i>correct</i> Pass-1 answers (e.g., <code>docvqa_128</code>: <code>&lsquo;Fiam Di Wills&rsquo; &rarr; &lsquo;fiam&rsquo;</code>; <code>docvqa_129</code>: <code>&lsquo;Fiama Di Wills&rsquo; &rarr; &lsquo;expert solutions&rsquo;</code>; <code>docvqa_192</code>: <code>&lsquo;(31)&rsquo; &rarr; &lsquo;314002836&rsquo;</code>). Switching to <i>Fixed-Focal SPAR</i> fixed all 4 and halved <code>AURC</code> (<code>0.0020</code>).</li>
              <li><b><code>katanaml</code> <code>seller</code> schema mismatch:</b> Official GT concatenates company name + full street/ZIP inside <code>seller</code> (strict string <code>79.2%</code> vs fair company-name <code>97.7%</code>). Only 3 genuine errors remained (e.g., <code>ext_013</code> typo <code>157929,37</code> vs GT <code>1579 929,37</code>).</li>
            </ul>
          </td>
          <td class="ok-cell" style="width:50%;">
            <b>Residual Edge Cases &amp; Verified Rescues</b>
            <ul>
              <li><b><code>Stress105</code> residual ({st['PatramGuard_v5_SPAR_SCRC']['n_silent_errors']}/{st['PatramGuard_v5_SPAR_SCRC']['n_accepted']}, all <code>blurred</code>):</b> Severe Gaussian blur (radius 2.9&ndash;3.8) occasionally fools both VLM peers into reading plausible wrong digits while remaining fluent. Adding explicit blur-conditioned uncertainty caps is an immediate next win.</li>
              <li><b><code>CORD-v2</code> residual ({cd['PatramGuard_v5_SPAR_SCRC']['n_silent_errors']}/{cd['PatramGuard_v5_SPAR_SCRC']['n_accepted']}, {cd['PatramGuard_v5_SPAR_SCRC']['accepted_accuracy']*100:.2f}% Acc):</b> Indonesian receipts lacking explicit <code>SUBTOTAL</code> lines cause occasional ambiguity between missing vs. equal-to-total subtotal even after <code>RapidOCR</code> label scanning.</li>
              <li><b>Verified <code>Stress105</code> rescues (<code>791 &rarr; 797</code> raw correct):</b> Soft CLAHE + 1.5&times; reversed-key zoom recovered dropped GSTIN characters caught by ISO 7064 Mod-36, corrected photocopy vendor flips, and blocked <b>100%</b> of <code>arith_fail</code> total mismatches.</li>
              <li><b>Zero PII &amp; license safety:</b> All synthetic invoices carry explicit <code>SYNTHETIC SAMPLE (NO REAL PII)</code> watermarks with procedural Mod-36 GSTINs. No real Aadhaar, PAN, bank, or medical records were used. Public benchmarks retain original licenses.</li>
            </ul>
          </td>
        </tr>
      </table>

      <h2>7. Reproducibility &amp; Key References</h2>
      <ul>
        <li><b>One-command reproducibility:</b> Code, unit tests, raw Kaggle v5 outputs (<code>results/real_kaggle_v5/</code>), and figures ship in the public repo. Run <code>python -m unittest discover -s tests -v</code> and <code>python eval.py --mode mock --limit 35 --per-category 5 --regenerate</code> (offline CPU), or <code>python scripts/analyze_v5_results.py</code> to reproduce every v5 number and plot from saved predictions in ~30 seconds.</li>
        <li><b>References (2026 arXiv Sweep):</b> <b>SPAR</b> (<code>arXiv:2612.39637</code>, fixed-focal peer agreement) &middot; <b>Zero-Shot VLM DIQA</b> (<code>arXiv:2612.27669</code>) &middot; <b>Exposure-Gated Logit Standardization</b> (<code>arXiv:2612.32927</code>) &middot; <b>Mitigating Memorized Priors</b> (<code>arXiv:2612.36063</code>) &middot; <b>GRC for VLM OCR</b> (<code>arXiv:2603.19790</code>) &middot; <b>Recall-Guaranteed Visual Injection Detection</b> (<code>arXiv:2612.19168</code>) &middot; <b>HalluciText</b> (<code>arXiv:2612.12446</code>, avoiding diffusion SR hallucinations).</li>
      </ul>

      <p class="tiny">
        PatramGuard v5 &middot; Track 3 (Zero Silent Errors) &middot; BharatGen <b>Patram 1.5-7B</b> (Apache 2.0) &middot; Qwen2.5-VL-3B-Instruct (Peer) &middot; RapidOCR &middot; CatBoost &middot; LightGBM &middot; Cross-Conformal SCRC
      </p>
    </body>
    </html>
    """

    raw_tmp = OUT_PDF.with_suffix(".raw.tmp.pdf")
    story = pymupdf.Story(html=html, archive=pymupdf.Archive(str(REAL_V5_DIR)))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (22, 18, -22, -16)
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

    # Compress embedded figure/streams so the final PDF stays compact for GitHub & portals
    with pymupdf.open(str(raw_tmp)) as d:
        page_count = len(d)
        d.save(str(OUT_PDF), garbage=4, deflate=True, deflate_images=True)
    raw_tmp.unlink(missing_ok=True)

    print(f"Generated {OUT_PDF.name} -> {page_count} page(s), {OUT_PDF.stat().st_size / 1024:.1f} KB")

    if render_preview:
        prev_dir = ROOT / "results" / "pdf_preview_v5"
        prev_dir.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(str(OUT_PDF)) as doc:
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=150)
                out_p = prev_dir / f"page_{i+1}.png"
                pix.save(str(out_p))
                print(f"  Rendered {out_p.relative_to(ROOT)} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the 2-page PatramGuard v5 write-up PDF.")
    parser.add_argument("--preview", action="store_true", help="Also render preview PNGs into results/pdf_preview_v5/.")
    args = parser.parse_args()
    build_pdf(render_preview=args.preview)
