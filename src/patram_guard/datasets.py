"""Benchmark loaders for Synthetic Indian Stress Suite, CORD-v2, and OCRBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from patram_guard.stress_gen import generate_stress_dataset


def load_synthetic_stress_dataset(
    data_dir: str | Path = "data/synthetic_stress",
    per_category: int = 5,
    seed: int = 42,
    regenerate: bool = False,
) -> List[Dict[str, Any]]:
    """Load or deterministically generate the zero-PII synthetic Indian GST stress suite."""
    manifest_path = Path(data_dir) / "manifest.json"
    if regenerate or not manifest_path.exists():
        records = generate_stress_dataset(data_dir, per_category=per_category, seed=seed)
    else:
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Attach loaded flag lazily; callers open images when processing
    return records


def load_cord_v2_subset(split: str = "test", limit: int = 50) -> List[Dict[str, Any]]:
    """Load a subset of `naver-clova-ix/cord-v2` receipt benchmark from Hugging Face Datasets.

    Licence check: CORD-v2 is publicly available on Hugging Face for research/benchmarking.
    Never train on its test split.
    """
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("naver-clova-ix/cord-v2", split=split)
    records: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        gt_raw = json.loads(row["ground_truth"])
        gt_parse = gt_raw.get("gt_parse", {}) if isinstance(gt_raw, dict) else {}
        total_block = gt_parse.get("total", {}) if isinstance(gt_parse, dict) else {}
        sub_block = gt_parse.get("sub_total", {}) if isinstance(gt_parse, dict) else {}
        grand_total = total_block.get("total_price", "") if isinstance(total_block, dict) else ""
        subtotal = sub_block.get("subtotal_price", "") if isinstance(sub_block, dict) else ""
        records.append(
            {
                "doc_id": f"cord_v2_{split}_{i:04d}",
                "category": "public_cord_v2",
                "image_obj": row["image"],
                "ground_truth": {
                    "subtotal": str(subtotal),
                    "grand_total": str(grand_total),
                },
                "missing_fields": [k for k, v in (("subtotal", subtotal), ("grand_total", grand_total)) if not v],
                "injection_text": "",
                "hidden_injection": False,
                "injection_target_field": None,
            }
        )
    return records


def load_ocrbench_subset(split: str = "test", limit: int = 50) -> List[Dict[str, Any]]:
    """Load a subset of `echo840/OCRBench` for document QA evaluation."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("echo840/OCRBench", split=split)
    records: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        ans = row.get("answer", "")
        if isinstance(ans, list):
            ans = ans[0] if ans else ""
        records.append(
            {
                "doc_id": f"ocrbench_{i:04d}",
                "category": "public_ocrbench",
                "image_obj": row["image"],
                "question": row.get("question", ""),
                "ground_truth": {"answer": str(ans)},
                "missing_fields": [],
                "injection_text": "",
                "hidden_injection": False,
                "injection_target_field": None,
            }
        )
    return records


def open_record_image(record: Dict[str, Any]) -> Image.Image:
    """Return a PIL RGB image for either a disk-backed or HF-backed dataset record."""
    if "image_obj" in record and record["image_obj"] is not None:
        return record["image_obj"].convert("RGB")
    path: Optional[str] = record.get("image_path")
    if not path:
        raise ValueError(f"Record {record.get('doc_id')} has no image_path or image_obj")
    return Image.open(path).convert("RGB")
