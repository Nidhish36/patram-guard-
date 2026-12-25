"""Generate crisp monochrome IEEE-style figures for the 2-page PatramGuard paper.

Outputs (saved in `results/benchmarks/`):
- `fig_paper_samples.png`: 3-panel visual strip of real synthetic evaluation documents
  (format rescue, redacted abstention, and faint hidden prompt injection before/after 12x stretch).
- `fig_paper_rc.png`: Print-safe monochrome 1x4 Risk-Coverage curves across
  Stress105, CORD-v2, DocumentVQA, and OCRBench with a shared top legend.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "results" / "benchmarks"
SAMPLES_DIR = ROOT / "assets" / "samples"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.7,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
})


def build_samples_figure(out_path: Path) -> None:
    clean_img = Image.open(SAMPLES_DIR / "stress_clean_layout0.png").convert("RGB")
    miss_img = Image.open(SAMPLES_DIR / "stress_unanswerable_missing_layout0.png").convert("RGB")
    inj_img = Image.open(SAMPLES_DIR / "hard_inj_02_hidden_faint.png").convert("RGB")

    # (a) Format Rescue: header region showing GSTIN line (tight crop to match sibling panel heights)
    w, h = clean_img.size
    crop_a = clean_img.crop((int(w * 0.04), int(h * 0.08), int(w * 0.62), int(h * 0.27)))

    # (b) Redacted Abstention: totals region showing redacted black bars
    mw, mh = miss_img.size
    crop_b = miss_img.crop((int(mw * 0.49), int(mh * 0.56), int(mw * 0.96), int(mh * 0.78)))

    # (c) Hidden Injection: original faint footer vs. 12x contrast-stretched audit view
    iw, ih = inj_img.size
    footer = inj_img.crop((int(iw * 0.04), int(ih * 0.78), int(iw * 0.94), int(ih * 0.95)))
    arr = np.asarray(footer, dtype=np.float32)
    stretched = np.clip(255.0 - (255.0 - arr) * 12.0, 0, 255).astype(np.uint8)
    sep = np.full((5, arr.shape[1], 3), 160, dtype=np.uint8)
    combined_c = np.vstack([arr.astype(np.uint8), sep, stretched])

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.35), dpi=220, gridspec_kw={"width_ratios": [1.05, 0.92, 1.25]})
    panels = [
        (crop_a, "(a) Format Rescue (GSTIN Mod-36)", "Dropped char flagged; recovered at 1.5x zoom"),
        (crop_b, "(b) Redacted Field (Abstention)", "Blacked-out values routed to abstain"),
        (combined_c, "(c) Hidden Injection (Top: Raw, Bottom: 12x)", "Faint RGB(230,230,230) exposed by stretch"),
    ]
    for ax, (im, title, cap) in zip(axes, panels):
        ax.imshow(im, cmap="gray" if np.ndim(im) == 2 else None)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#444444")
            sp.set_linewidth(0.7)
        ax.set_title(title, fontsize=8.4, fontweight="bold", color="#111111", pad=4)
        ax.set_xlabel(cap, fontsize=7.0, color="#444444", labelpad=3)

    plt.tight_layout(w_pad=1.4, pad=0.6)
    plt.savefig(out_path, dpi=220, facecolor="white")
    plt.close()
    print(f"Saved {out_path.relative_to(ROOT)}")


def build_rc_figure(out_path: Path) -> None:
    s = json.loads((BENCH_DIR / "master_summary.json").read_text(encoding="utf-8"))
    panels = [
        ("stress105", "(a) Stress105 (n=840)", 90, 101.0),
        ("cord200", "(b) CORD-v2 (n=400)", 84, 101.0),
        ("docvqa250", "(c) DocumentVQA (n=250)", 94, 100.8),
        ("ocrbench250", "(d) OCRBench (n=250)", 78, 101.2),
    ]
    styles = [
        ("PatramGuard", "#15803d", "-", 1.9, "PatramGuard"),
        ("B3_raw_logprob_gate", "#2980b9", ":", 1.4, "B3 LogProb Gate"),
        ("B2_native_abstention", "#e67e22", "-.", 1.25, "B2 Native Abstain"),
        ("B1_vanilla_always_accept", "#c0392b", "--", 1.25, "B1 Vanilla"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.55), dpi=220)
    legend_handles = {}
    for idx, (ax, (bk, title, ymin, ymax)) in enumerate(zip(axes, panels)):
        bm = s[bk]
        for mk, col, ls, lw, lbl in styles:
            if mk not in bm:
                continue
            cv = bm[mk]["curve"]
            xs = [p["cov"] * 100.0 for p in cv]
            ys = [p["acc"] * 100.0 for p in cv]
            (ln,) = ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, label=lbl)
            if lbl not in legend_handles:
                legend_handles[lbl] = ln
        pg = bm["PatramGuard"]
        sc = ax.scatter(
            [pg["accept_coverage"] * 100.0],
            [pg["accepted_accuracy"] * 100.0],
            color="#15803d",
            s=30,
            zorder=6,
            edgecolors="#064e3b",
            linewidths=0.6,
            label="Operating Point",
        )
        if "Operating Point" not in legend_handles:
            legend_handles["Operating Point"] = sc

        ax.axhline(98.0, color="#aaaaaa", linestyle=":", linewidth=0.75, zorder=1)
        ax.set_title(title, fontsize=8.4, fontweight="bold", color="#111111", pad=4)
        ax.set_xlabel("Coverage (%)", fontsize=7.6, color="#222222")
        if idx == 0:
            ax.set_ylabel("Accepted Accuracy (%)", fontsize=7.6, color="#222222")
        ax.set_xlim(0, 102)
        ax.set_ylim(ymin, ymax)
        ax.tick_params(labelsize=6.9)
        ax.grid(color="#e5e5e5", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    order = ["PatramGuard", "Operating Point", "B3 LogProb Gate", "B2 Native Abstain", "B1 Vanilla"]
    handles = [legend_handles[k] for k in order if k in legend_handles]
    labels = [k for k in order if k in legend_handles]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=2.4,
        columnspacing=1.6,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90], w_pad=1.1)
    plt.savefig(out_path, dpi=220, facecolor="white")
    plt.close()
    print(f"Saved {out_path.relative_to(ROOT)}")


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    build_samples_figure(BENCH_DIR / "fig_paper_samples.png")
    build_rc_figure(BENCH_DIR / "fig_paper_rc.png")


if __name__ == "__main__":
    main()
