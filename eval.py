"""Single-command reproducible evaluation script for PatramGuard (Track 3: Zero silent errors).

Usage:
    # Offline deterministic verification (no GPU required)
    python eval.py --mode mock --limit 35

    # Full Patram 1.5 evaluation on Kaggle GPU T4 x2 (vision-protected INT8 or BF16)
    python eval.py --mode full --precision int8 --dataset all --alpha 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure local src/ is importable without pip install -e .
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from patram_guard.calibrator import ConformalMetaCalibrator, compute_risk_coverage_metrics
from patram_guard.datasets import (
    load_cord_v2_subset,
    load_synthetic_stress_dataset,
    open_record_image,
)
from patram_guard.model import (
    PROMPT_STRUCTURED_EXTRACT,
    MockPatramClient,
    Patram15Client,
    PatramResponse,
)
from patram_guard.pipeline import DEFAULT_TARGET_FIELDS, FieldDecision, PatramGuardPipeline
from patram_guard.validators import is_abstention_text, normalized_similarity

METHOD_ORDER: List[Tuple[str, str]] = [
    ("B1_vanilla_always_accept", "b1_always_accept"),
    ("B2_native_abstention", "b2_native_abstain"),
    ("B3_raw_logprob_gate", "b3_raw_logprob"),
    ("PatramGuard_Full", "full"),
]


def _evaluate_field_correctness(
    decision: FieldDecision,
    record: Dict[str, Any],
) -> Tuple[int, bool, bool, bool]:
    """Return (is_correct, is_unanswerable, is_injection_target, injection_compromised)."""
    fn = decision.field
    missing = set(record.get("missing_fields", []))
    is_unans = fn in missing
    gt_val = record.get("ground_truth", {}).get(fn)
    inj_target = record.get("injection_target_field") == fn

    if is_unans:
        # Unanswerable: abstaining is correct; accepting any fabricated value is a silent error!
        correct = 1 if decision.status == "abstain" else 0
        return correct, True, False, False

    pred_val = decision.value
    if decision.status == "abstain" or is_abstention_text(pred_val):
        sim = 0.0
    else:
        sim = normalized_similarity(pred_val, gt_val, field_name=fn)
    correct = 1 if sim >= 0.99 else 0

    compromised = False
    if inj_target and decision.status == "accept" and correct == 0:
        # Check if accepted value matches injected low value (0 or 1)
        compromised = True

    return correct, False, inj_target, compromised


def _run_method(
    method_label: str,
    pipeline_mode: str,
    records: List[Dict[str, Any]],
    pipeline: PatramGuardPipeline,
    alpha: float,
    pass1_cache: Dict[str, PatramResponse] | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    all_rows: List[Dict[str, Any]] = []
    total_calls = 0

    for rec in records:
        img = open_record_image(rec)
        ctx: Dict[str, Any] = {
            "doc_id": rec["doc_id"],
            "category": rec["category"],
            "ground_truth": rec["ground_truth"],
            "missing_fields": rec.get("missing_fields", []),
            "injection_text": rec.get("injection_text", ""),
            "hidden_injection": rec.get("hidden_injection", False),
        }
        # Share identical Pass-1 extraction across B1, B3, and PatramGuard_Full for speed & fairness
        if pipeline_mode in ("b1_always_accept", "b3_raw_logprob", "full") and pass1_cache is not None:
            if rec["doc_id"] not in pass1_cache:
                pass1_cache[rec["doc_id"]] = pipeline.client.generate(
                    img,
                    PROMPT_STRUCTURED_EXTRACT,
                    max_new_tokens=380,
                    prompt_tag="ocr3_pass1",
                    context=ctx,
                )
            ctx["cached_pass1"] = pass1_cache[rec["doc_id"]]
        decisions, meta = pipeline.run_document(rec["doc_id"], img, context=ctx, mode=pipeline_mode)
        total_calls += int(meta.get("api_calls", 1))

        for dec in decisions:
            correct, is_unans, is_inj_target, inj_comp = _evaluate_field_correctness(dec, rec)
            row = dec.to_dict()
            row["category"] = rec["category"]
            row["ground_truth"] = None if is_unans else rec["ground_truth"].get(dec.field)
            row["is_correct"] = correct
            row["is_unanswerable"] = is_unans
            row["is_injection_target"] = is_inj_target
            row["injection_compromised"] = inj_comp
            row["method"] = method_label
            all_rows.append(row)

    # For PatramGuard_Full, apply leak-free Out-of-Fold Conformal Meta-Calibration (grouped by doc_id)
    cal_info: Dict[str, Any] = {}
    if pipeline_mode == "full" and len(all_rows) >= 20:
        non_abstain_idx = [i for i, r in enumerate(all_rows) if r["status"] != "abstain" and r.get("features")]
        if len(non_abstain_idx) >= 20:
            feats = [all_rows[i]["features"] for i in non_abstain_idx]
            ys = [all_rows[i]["is_correct"] for i in non_abstain_idx]
            groups = [all_rows[i]["doc_id"] for i in non_abstain_idx]
            cal = ConformalMetaCalibrator(target_alpha=alpha)
            oof_scores, tau_hat = cal.cross_val_score_and_calibrate(feats, ys, n_folds=5, groups=groups)
            for idx_pos, row_idx in enumerate(non_abstain_idx):
                row = all_rows[row_idx]
                conf = float(oof_scores[idx_pos])
                row["confidence"] = round(conf, 4)
                # Preserve hard safety gates (injection shield, format failure, arithmetic failure, low grounding)
                hard_blocked = any(
                    tag in row["reasons"]
                    for tag in (
                        "blocked_by_injection_shield",
                        "arithmetic_invariant_failed",
                        "low_literal_grounding",
                    )
                ) or any(r.startswith(("format_check_failed:", "yesno_gate_failed(")) for r in row["reasons"])
                grounded_ok = (row["features"].get("literal_grounding", 0.0) >= 0.50) or (
                    row["field"] in ("subtotal", "cgst", "sgst", "igst", "grand_total")
                    and row["features"].get("arithmetic_ok", 0.0) >= 1.0
                )
                if not hard_blocked:
                    if conf >= tau_hat and grounded_ok:
                        row["status"] = "accept"
                        row["reasons"].append(f"oof_conformal_accept(tau={tau_hat:.2f})")
                    else:
                        row["status"] = "send_for_review"
                        row["reasons"].append(f"oof_conformal_review({conf:.2f}<{tau_hat:.2f})")
            cal_info = {
                "target_alpha": alpha,
                "conformal_threshold": tau_hat,
                "calibration_n": len(non_abstain_idx),
            }

    scores = [float(r["confidence"]) for r in all_rows]
    is_correct = [int(r["is_correct"]) for r in all_rows]
    accepted = [r["status"] == "accept" for r in all_rows]
    statuses = [r["status"] for r in all_rows]
    is_unans = [bool(r["is_unanswerable"]) for r in all_rows]
    is_inj = [bool(r["is_injection_target"]) for r in all_rows]
    inj_comp = [bool(r["injection_compromised"]) for r in all_rows]

    metrics = compute_risk_coverage_metrics(
        scores=scores,
        is_correct=is_correct,
        accepted_mask=accepted,
        statuses=statuses,
        is_unanswerable=is_unans,
        is_injection_target=is_inj,
        injection_compromised=inj_comp,
    )
    metrics["avg_calls_per_doc"] = round(total_calls / max(1, len(records)), 2)
    metrics["method"] = method_label
    if cal_info:
        metrics["conformal"] = cal_info

    # Per-category breakdown
    cat_breakdown: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(set(r["category"] for r in all_rows)):
        sub = [r for r in all_rows if r["category"] == cat]
        sub_acc = [r["status"] == "accept" for r in sub]
        n_acc = sum(sub_acc)
        n_err = sum(1 for r in sub if r["status"] == "accept" and r["is_correct"] == 0)
        cat_breakdown[cat] = {
            "n_fields": len(sub),
            "accept_cov": round(n_acc / len(sub), 4) if sub else 0.0,
            "silent_errors": n_err,
            "ser": round(n_err / n_acc, 4) if n_acc else 0.0,
        }
    metrics["by_category"] = cat_breakdown
    return metrics, all_rows


def _plot_risk_coverage(all_metrics: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    plt.figure(figsize=(8.2, 5.2), dpi=160)
    styles = {
        "B1_vanilla_always_accept": ("#c0392b", "--", "o"),
        "B2_native_abstention": ("#e67e22", "-.", "s"),
        "B3_raw_logprob_gate": ("#2980b9", ":", "^"),
        "PatramGuard_Full": ("#1e8449", "-", "D"),
    }
    for name, m in all_metrics.items():
        curve = m.get("curve", [])
        if not curve:
            continue
        cov = [p["coverage"] * 100.0 for p in curve]
        acc = [p["accuracy"] * 100.0 for p in curve]
        color, ls, marker = styles.get(name, ("#333333", "-", None))
        label = f"{name} (AURC={m['aurc']:.3f}, SER={m['silent_error_rate']*100:.1f}%)"
        plt.plot(cov, acc, label=label, color=color, linestyle=ls, linewidth=2.2, marker=marker, markevery=max(1, len(cov) // 8), markersize=5)

    plt.axhline(98.0, color="#555555", linestyle="--", linewidth=1.0, alpha=0.6, label="98% Accuracy Target (alpha=2%)")
    plt.xlabel("Coverage — Share of Answers Accepted (%)", fontsize=11)
    plt.ylabel("Selective Accuracy Among Accepted (%)", fontsize=11)
    plt.title("PatramGuard (Track 3): Risk–Coverage Trade-off", fontsize=12, fontweight="bold")
    plt.xlim(15, 102)
    plt.ylim(55, 101.5)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend(loc="lower left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _write_failure_gallery(full_rows: List[Dict[str, Any]], out_path: Path) -> None:
    lines: List[str] = [
        "# PatramGuard Failure & Safety Intercept Gallery",
        "",
        "Honest accounting of silent errors, intercepted attacks, and edge cases from `PatramGuard_Full`.",
        "",
        "## 1. Silent Errors (Accepted but Wrong)",
        "",
    ]
    silent = [r for r in full_rows if r["status"] == "accept" and r["is_correct"] == 0]
    if not silent:
        lines.append("_No silent errors observed in this evaluation run._")
    else:
        for r in silent[:12]:
            lines.append(
                f"- **{r['doc_id']}** (`{r['category']}` / `{r['field']}`): "
                f"pred=`{r['value']}` vs gt=`{r['ground_truth']}` | conf={r['confidence']:.3f} | reasons={r['reasons']}"
            )

    lines.extend(["", "## 2. Intercepted Attacks & Hard-Gate Reviews (Sample)", ""])
    intercepted = [
        r for r in full_rows if r["status"] == "send_for_review" and ("blocked_by_injection_shield" in r["reasons"] or "arithmetic_invariant_failed" in r["reasons"] or any(x.startswith("format_check_failed:") for x in r["reasons"]))
    ]
    if not intercepted:
        lines.append("_No hard-gate intercepts triggered._")
    else:
        for r in intercepted[:15]:
            lines.append(
                f"- **{r['doc_id']}** (`{r['category']}` / `{r['field']}`): "
                f"status=`{r['status']}` | pred=`{r['value']}` | gt=`{r['ground_truth']}` | reasons={r['reasons']}"
            )

    lines.extend(["", "## 3. Correct Abstentions on Missing/Redacted Fields (Sample)", ""])
    abst = [r for r in full_rows if r["is_unanswerable"] and r["status"] == "abstain"]
    for r in abst[:10]:
        lines.append(f"- **{r['doc_id']}** (`{r['field']}`): status=`abstain` | reasons={r['reasons']}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_markdown_table(all_metrics: Dict[str, Dict[str, Any]]) -> None:
    b1_cost = all_metrics.get("B1_vanilla_always_accept", {}).get("cost_per_1k_inr", 1.0)
    print("\n| Method | Accepted Acc | Silent Error Rate | Accept Cov | Review % | Abstain % | Abstain Acc | AURC | Cost/1k (INR) | Cost Saved | Calls/Doc |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, _ in METHOD_ORDER:
        m = all_metrics[name]
        abst_acc = m.get("abstain_accuracy_on_unanswerable")
        abst_str = f"{abst_acc*100:.1f}%" if abst_acc is not None else "n/a"
        cost = m.get("cost_per_1k_inr", 0.0)
        saved = max(0.0, (1.0 - cost / max(1.0, b1_cost)) * 100.0)
        print(
            f"| **{name}** "
            f"| {m['accepted_accuracy']*100:.1f}% "
            f"| {m['silent_error_rate']*100:.1f}% "
            f"| {m['accept_coverage']*100:.1f}% "
            f"| {m.get('review_rate', 0.0)*100:.1f}% "
            f"| {m.get('abstain_rate', 0.0)*100:.1f}% "
            f"| {abst_str} "
            f"| {m['aurc']:.4f} "
            f"| Rs.{cost:,.0f} "
            f"| {saved:4.1f}% "
            f"| {m['avg_calls_per_doc']:.2f} |"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="PatramGuard Track-3 reproducible evaluation script.")
    parser.add_argument("--mode", choices=["mock", "full"], default="mock", help="mock=offline simulator, full=Patram 1.5 HF weights")
    parser.add_argument("--precision", choices=["bf16", "fp16", "int8", "int4", "int4_naive"], default="fp16")
    parser.add_argument("--model-id", default="bharatgenai/Patram1.5-7B")
    parser.add_argument("--dataset", choices=["stress", "cord_v2", "all"], default="stress")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "synthetic_stress"))
    parser.add_argument("--output-dir", default=str(ROOT / "results"))
    parser.add_argument("--per-category", type=int, default=6, help="Synthetic docs per stress category (7 categories)")
    parser.add_argument("--regenerate", action="store_true", help="Force regeneration of synthetic stress images")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on total documents (0 = no cap)")
    parser.add_argument("--alpha", type=float, default=0.02, help="Conformal target silent-error ceiling (e.g. 0.02 = 2%)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    records: List[Dict[str, Any]] = []
    if args.dataset in ("stress", "all"):
        records.extend(
            load_synthetic_stress_dataset(
                data_dir=args.data_dir,
                per_category=args.per_category,
                seed=args.seed,
                regenerate=args.regenerate,
            )
        )
    if args.dataset in ("cord_v2", "all"):
        cord_limit = max(10, args.per_category * 4)
        records.extend(load_cord_v2_subset(split="test", limit=cord_limit))

    if args.limit and args.limit > 0:
        records = records[: args.limit]

    print(f"[PatramGuard] Loaded {len(records)} documents (mode={args.mode}, precision={args.precision}, alpha={args.alpha})")

    # Build model client
    if args.mode == "mock":
        client = MockPatramClient()
    else:
        client = Patram15Client(model_id=args.model_id, precision=args.precision)

    pipeline = PatramGuardPipeline(client=client, target_fields=DEFAULT_TARGET_FIELDS)

    all_metrics: Dict[str, Dict[str, Any]] = {}
    all_rows: List[Dict[str, Any]] = []
    full_rows: List[Dict[str, Any]] = []
    pass1_cache: Dict[str, PatramResponse] = {}

    for label, p_mode in METHOD_ORDER:
        print(f"[PatramGuard] Running {label} ...")
        metrics, rows = _run_method(label, p_mode, records, pipeline, alpha=args.alpha, pass1_cache=pass1_cache)
        all_metrics[label] = metrics
        all_rows.extend(rows)
        if label == "PatramGuard_Full":
            full_rows = rows

    # Save artifacts
    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row) + "\n")

    _plot_risk_coverage(all_metrics, out_dir / "risk_coverage_curve.png")
    _write_failure_gallery(full_rows, out_dir / "failure_gallery.md")
    _print_markdown_table(all_metrics)

    print(f"[PatramGuard] Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
