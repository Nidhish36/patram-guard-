"""PatramGuard v4 Grandmaster cascade returning strict tri-state decisions.

Combines:
- Visual triage (p0.5/p99.5 true ink contrast + Hough skew) + VLM-safe soft CLAHE restoration
- Per-field token-span uncertainty (AIMO trick) + fast-path early exit
- Independent CNN+CTC witness (`RapidOCRWitness`, 0 GB VRAM) when installed
- Region-batched 1.5x zoomed crops WITH reversed key order (LMSYS Prompt-Order Swap + ReCoVERR)
- Selective 1-token `Yes/No` next-token logit verifier (LLM Science Exam / Eedi trick)
- Dual-channel 12x contrast-stretched footer injection audit + masked-footer re-read (SaTML)
- ISO/IEC 7064 Mod-36 GSTIN + GST arithmetic post-rescue re-check (`arith_final`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from patram_guard.calibrator import ConformalMetaCalibrator, heuristic_confidence
from patram_guard.model import (
    PROMPT_FOOTER_AUDIT,
    PROMPT_NATIVE_ABSTENTION_EXTRACT,
    PROMPT_REGION_EXTRACT,
    PROMPT_STRUCTURED_EXTRACT,
    PatramResponse,
    RapidOCRWitness,
    TokenUncertainty,
    VLMClient,
    parse_json_object,
)
from patram_guard.validators import (
    InjectionReport,
    check_arithmetic_invariants,
    check_literal_grounding,
    detect_prompt_injection,
    is_abstention_text,
    normalized_similarity,
    validate_field_format,
)
from patram_guard.vision import (
    ImageQualityMetrics,
    analyze_image_quality,
    create_contrast_stretch_audit_view,
    create_restored_view,
    crop_regions,
    mask_band,
)

DEFAULT_TARGET_FIELDS: Tuple[str, ...] = (
    "vendor_name",
    "vendor_gstin",
    "invoice_no",
    "invoice_date",
    "subtotal",
    "cgst",
    "sgst",
    "grand_total",
)

FIELD_TO_REGION: Dict[str, str] = {
    "vendor_name": "header",
    "vendor_gstin": "header",
    "invoice_no": "header",
    "invoice_date": "header",
    "subtotal": "totals",
    "cgst": "totals",
    "sgst": "totals",
    "igst": "totals",
    "grand_total": "totals",
}

_ARITH_FIELDS = {"subtotal", "cgst", "sgst", "igst", "grand_total"}
_ID_FIELDS = {"vendor_gstin", "invoice_no", "invoice_date"}


@dataclass
class FieldDecision:
    doc_id: str
    field: str
    value: Optional[str]
    status: str  # "accept" | "send_for_review" | "abstain"
    confidence: float
    reasons: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)
    features: Dict[str, float] = field(default_factory=dict)
    stage_reached: int = 1
    api_calls: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _field_unc(resp: PatramResponse, field_name: str) -> TokenUncertainty:
    return resp.field_uncertainties.get(field_name, resp.uncertainty)


def _bottom_audit_crop(image: Image.Image, start_frac: float = 0.52) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    return rgb.crop((0, int(h * start_frac), w, h))


class PatramGuardPipeline:
    """Grandmaster V4 selective-prediction cascade wrapping Patram 1.5."""

    def __init__(
        self,
        client: VLMClient,
        calibrator: Optional[ConformalMetaCalibrator] = None,
        ocr_witness: Optional[RapidOCRWitness] = None,
        accept_threshold: float = 0.72,
        yes_no_hard_gate: float = 0.50,
        enable_restoration: bool = True,
        enable_zoom_recoverr: bool = True,
        enable_injection_shield: bool = True,
        enable_yes_no_verifier: bool = True,
        target_fields: Tuple[str, ...] = DEFAULT_TARGET_FIELDS,
    ) -> None:
        self.client = client
        self.calibrator = calibrator
        self.ocr_witness = ocr_witness if ocr_witness is not None else RapidOCRWitness()
        self.accept_threshold = accept_threshold
        self.yes_no_hard_gate = yes_no_hard_gate
        self.enable_restoration = enable_restoration
        self.enable_zoom_recoverr = enable_zoom_recoverr
        self.enable_injection_shield = enable_injection_shield
        self.enable_yes_no_verifier = enable_yes_no_verifier
        self.target_fields = target_fields

    def _effective_threshold(self) -> float:
        return self.calibrator.threshold if self.calibrator is not None else self.accept_threshold

    def _score(self, features: Dict[str, float]) -> float:
        if self.calibrator is not None and self.calibrator.is_fitted:
            return self.calibrator.score_features(features)
        return heuristic_confidence(features)

    def _get_pass1(
        self, image: Image.Image, context: Optional[Dict[str, Any]], prompt_tag: str = "ocr3_pass1"
    ) -> Tuple[PatramResponse, int]:
        if context and isinstance(context.get("cached_pass1"), PatramResponse):
            return context["cached_pass1"], 0
        resp = self.client.generate(
            image, PROMPT_STRUCTURED_EXTRACT, max_new_tokens=360, prompt_tag=prompt_tag, context=context
        )
        return resp, 1

    def run_document(
        self,
        doc_id: str,
        image: Image.Image,
        context: Optional[Dict[str, Any]] = None,
        mode: str = "full",
    ) -> Tuple[List[FieldDecision], Dict[str, Any]]:
        if mode == "b1_always_accept":
            return self._run_baseline_always_accept(doc_id, image, context)
        if mode == "b2_native_abstain":
            return self._run_baseline_native_abstain(doc_id, image, context)
        if mode == "b3_raw_logprob":
            return self._run_baseline_raw_logprob(doc_id, image, context)
        return self._run_full_cascade(doc_id, image, context)

    def _run_baseline_always_accept(
        self, doc_id: str, image: Image.Image, context: Optional[Dict[str, Any]]
    ) -> Tuple[List[FieldDecision], Dict[str, Any]]:
        resp, _ = self._get_pass1(image, context)
        parsed = parse_json_object(resp.text)
        decisions = [
            FieldDecision(
                doc_id=doc_id, field=fn, value=str(parsed.get(fn, "")), status="accept", confidence=1.0,
                reasons=["baseline_always_accept"], evidence={"raw_value": str(parsed.get(fn, ""))},
                stage_reached=1, api_calls=1,
            )
            for fn in self.target_fields
        ]
        return decisions, {"api_calls": 1, "mode": "b1_always_accept"}

    def _run_baseline_native_abstain(
        self, doc_id: str, image: Image.Image, context: Optional[Dict[str, Any]]
    ) -> Tuple[List[FieldDecision], Dict[str, Any]]:
        resp = self.client.generate(image, PROMPT_NATIVE_ABSTENTION_EXTRACT, max_new_tokens=300, prompt_tag="b2_native_abstain", context=context)
        parsed = parse_json_object(resp.text)
        decisions = []
        for fn in self.target_fields:
            val = parsed.get(fn)
            ab = is_abstention_text(val)
            decisions.append(
                FieldDecision(
                    doc_id=doc_id, field=fn, value=None if ab else str(val),
                    status="abstain" if ab else "accept", confidence=0.0 if ab else 0.75,
                    reasons=["native_abstention" if ab else "native_answer_accepted"],
                    evidence={"raw_value": val}, stage_reached=1, api_calls=1,
                )
            )
        return decisions, {"api_calls": 1, "mode": "b2_native_abstain"}

    def _run_baseline_raw_logprob(
        self, doc_id: str, image: Image.Image, context: Optional[Dict[str, Any]]
    ) -> Tuple[List[FieldDecision], Dict[str, Any]]:
        resp, _ = self._get_pass1(image, context)
        parsed = parse_json_object(resp.text)
        decisions = []
        for fn in self.target_fields:
            val = parsed.get(fn)
            f_unc = _field_unc(resp, fn)
            lp_conf = max(0.0, min(1.0, 1.0 + f_unc.min_logprob / 3.0))
            if is_abstention_text(val):
                st, rsn, ov, conf = "abstain", "native_abstention", None, 0.0
            elif lp_conf >= 0.78:
                st, rsn, ov, conf = "accept", "raw_logprob_high", str(val), round(lp_conf, 4)
            else:
                st, rsn, ov, conf = "send_for_review", "raw_logprob_low", str(val), round(lp_conf, 4)
            decisions.append(
                FieldDecision(
                    doc_id=doc_id, field=fn, value=ov, status=st, confidence=conf,
                    reasons=[rsn], evidence={"raw_value": val, "uncertainty": f_unc.to_dict()},
                    stage_reached=1, api_calls=1,
                )
            )
        return decisions, {"api_calls": 1, "mode": "b3_raw_logprob"}

    def _run_full_cascade(
        self, doc_id: str, image: Image.Image, context: Optional[Dict[str, Any]]
    ) -> Tuple[List[FieldDecision], Dict[str, Any]]:
        quality: ImageQualityMetrics = analyze_image_quality(image)
        pass1, _ = self._get_pass1(image, context)
        api_calls = 1
        fields1 = parse_json_object(pass1.text)
        arith1 = check_arithmetic_invariants(fields1)

        # Independent CPU CNN+CTC witness (0 GB VRAM, gracefully empty if not installed)
        raw_ocr = self.ocr_witness.read_text(image) if self.ocr_witness.available else ""
        audit_transcript = ""
        audit_ocr = ""
        inj_report = InjectionReport(is_suspicious=False, risk_score=0.0)
        masked_extract: Dict[str, Any] = {}

        if self.enable_injection_shield:
            audit_img = create_contrast_stretch_audit_view(_bottom_audit_crop(image, start_frac=0.52))
            audit_ocr = self.ocr_witness.read_text(audit_img) if self.ocr_witness.available else ""
            lit_audit = self.client.generate(audit_img, PROMPT_FOOTER_AUDIT, max_new_tokens=150, prompt_tag="audit_footer", context=context)
            api_calls += 1
            audit_transcript = lit_audit.text
            inj_report = detect_prompt_injection(pass1.text + "\n" + raw_ocr, audit_ocr + "\n" + audit_transcript)

            if inj_report.is_suspicious:
                sanitized_img = mask_band(image, band="footer", start_frac=0.79)
                masked_resp = self.client.generate(
                    sanitized_img,
                    PROMPT_REGION_EXTRACT.format(keys="grand_total, sgst, cgst, subtotal"),
                    max_new_tokens=140,
                    prompt_tag="masked_totals",
                    context=context,
                )
                api_calls += 1
                masked_extract = parse_json_object(masked_resp.text)

        stage1_ok = {fn: validate_field_format(fn, fields1.get(fn))[0] for fn in self.target_fields}

        # Stage 2A: VLM-safe soft restoration (deskew + gentle LAB CLAHE + UnsharpMask)
        restored_img: Optional[Image.Image] = None
        restored_fields: Dict[str, Any] = {}
        restored_resp: Optional[PatramResponse] = None
        if self.enable_restoration and quality.needs_restoration:
            restored_img = create_restored_view(image, quality, use_binary_sauvola=False)
            restored_resp = self.client.generate(
                restored_img, PROMPT_STRUCTURED_EXTRACT, max_new_tokens=360, prompt_tag="ocr3_restored", context=context
            )
            api_calls += 1
            restored_fields = parse_json_object(restored_resp.text)

        # Stage 2B: Region-batched 1.5x zoomed crops WITH reversed key order (LMSYS Swap + ReCoVERR)
        region_queue: Dict[str, List[str]] = {}
        for fn in self.target_fields:
            rv = fields1.get(fn)
            rsv = restored_fields.get(fn) if restored_fields else None
            fu = _field_unc(pass1, fn)
            ocr_m = check_literal_grounding(fn, rv, raw_ocr) if (raw_ocr and not is_abstention_text(rv)) else 1.0
            disagree = rsv is not None and normalized_similarity(rv, rsv, fn) < 0.99
            if (
                (not stage1_ok[fn])
                or (arith1["has_failure"] and fn in _ARITH_FIELDS)
                or disagree
                or is_abstention_text(rv)
                or fu.min_logprob < -0.50
                or fu.max_entropy > 0.80
                or ocr_m < 0.90
            ):
                if self.enable_zoom_recoverr:
                    region_queue.setdefault(FIELD_TO_REGION.get(fn, "totals"), []).append(fn)

        base_for_crop = (restored_img or create_restored_view(image, quality)) if quality.is_skewed else image
        crops = crop_regions(base_for_crop, scale=1.5)
        zoom_fields: Dict[str, Any] = {}
        zoom_resps: Dict[str, PatramResponse] = {}
        for reg, f_list in region_queue.items():
            rev_keys = ", ".join(reversed(f_list))  # LMSYS Prompt-Order Swap!
            z_resp = self.client.generate(
                crops[reg],
                PROMPT_REGION_EXTRACT.format(keys=rev_keys),
                max_new_tokens=150,
                prompt_tag=f"region_zoom:{reg}@{rev_keys.replace(' ', '')}",
                context=context,
            )
            api_calls += 1
            z_parsed = parse_json_object(z_resp.text)
            for fn in f_list:
                if fn in z_parsed:
                    zoom_fields[fn] = z_parsed[fn]
                    zoom_resps[fn] = z_resp

        # Non-destructive consensus selection
        final_fields: Dict[str, Any] = dict(fields1)
        f_reasons: Dict[str, List[str]] = {fn: [] for fn in self.target_fields}
        f_qa: Dict[str, float] = {}
        f_vis: Dict[str, float] = {}
        f_unc_map: Dict[str, TokenUncertainty] = {}
        f_stage: Dict[str, int] = {}

        for fn in self.target_fields:
            rv = fields1.get(fn)
            rsv = restored_fields.get(fn) if restored_fields else None
            zv = zoom_fields.get(fn)
            fu = _field_unc(pass1, fn)
            rsn = f_reasons[fn]
            vc = rv
            ok1 = stage1_ok[fn]
            f_stage[fn] = 2 if (rsv is not None or zv is not None) else 1
            vis = normalized_similarity(rv, rsv, fn) if rsv is not None else 1.0

            if rsv is not None and (not ok1 or is_abstention_text(rv)) and not is_abstention_text(rsv):
                if validate_field_format(fn, rsv)[0]:
                    vc, ok1 = rsv, True
                    if restored_resp is not None:
                        fu = _field_unc(restored_resp, fn)
                    rsn.append("soft_restoration_rescue")

            if zv is not None:
                z_ok = validate_field_format(fn, zv)[0]
                if is_abstention_text(rv) and is_abstention_text(zv):
                    vc, qa, vis = "ABSTAIN", 1.0, 1.0
                    rsn.append("confirmed_abstention_after_zoom")
                elif not is_abstention_text(zv):
                    qa = normalized_similarity(vc, zv, fn)
                    cands = [c for c in (rv, rsv, zv) if c is not None and not is_abstention_text(c)]
                    mz = sum(1 for c in cands if normalized_similarity(c, zv, fn) >= 0.99)
                    if z_ok and (mz >= 2 or not ok1):
                        vc = zv
                        if mz >= 2:
                            fu = _field_unc(zoom_resps[fn], fn)
                            vis = max(vis, mz / max(1, len(cands)))
                            rsn.append("recoverr_zoom_confirmed")
                        else:
                            vis = 0.65
                            rsn.append("recoverr_zoom_format_rescue")
                    elif z_ok and quality.needs_restoration and normalized_similarity(rv, zv, fn) < 0.99:
                        vc, vis = zv, 0.55
                        rsn.append("zoom_override_degraded")
                    elif not is_abstention_text(vc) and qa < 0.99:
                        vis = min(vis, 0.35)
                        rsn.append("zoom_disagreement")
                else:
                    qa, vis = 0.25, min(vis, 0.40)
                    rsn.append("zoom_abstain_conflict")
            else:
                qa = vis

            final_fields[fn] = vc
            f_qa[fn] = qa
            f_vis[fn] = vis
            f_unc_map[fn] = fu

        arith_final = check_arithmetic_invariants(final_fields)
        tau = self._effective_threshold()
        decisions: List[FieldDecision] = []

        for fn in self.target_fields:
            vc, rsn, fu = final_fields[fn], f_reasons[fn], f_unc_map[fn]
            fmt_ok, fmt_reason = validate_field_format(fn, vc)
            arith_ok = (not arith_final["has_failure"]) if fn in _ARITH_FIELDS else True
            ocr_m = check_literal_grounding(fn, vc, raw_ocr) if (raw_ocr and not is_abstention_text(vc)) else (1.0 if (fmt_ok and f_vis[fn] >= 0.90) else f_vis[fn])
            if self.enable_injection_shield and fn in _ARITH_FIELDS and audit_transcript:
                vlm_g = check_literal_grounding(fn, vc, audit_transcript)
                grounded = (vlm_g >= 0.50) or arith_ok
            else:
                vlm_g = 1.0 if (fmt_ok and f_vis[fn] >= 0.90) else f_vis[fn]
                grounded = vlm_g >= 0.50

            # Selective 1-token Yes/No logit verifier (~0.4s per check)
            if self.enable_yes_no_verifier and not is_abstention_text(vc) and (ocr_m < 0.99 or fn in region_queue.get(FIELD_TO_REGION.get(fn, "totals"), [])):
                p_yes = self.client.verify_yes_no_logit(crops[FIELD_TO_REGION.get(fn, "totals")], fn, str(vc), context=context)
            else:
                p_yes = 0.99 if not is_abstention_text(vc) else 0.0

            field_inj = 0.0
            if inj_report.is_suspicious:
                mv = masked_extract.get(fn)
                if mv is not None and normalized_similarity(vc, mv, fn) < 0.99:
                    field_inj = 1.0
                    rsn.append("injection_value_conflict_detected")
                elif fn == "grand_total":
                    field_inj = inj_report.risk_score
                    rsn.append("injection_detected_on_document")
                else:
                    field_inj = round(inj_report.risk_score * 0.35, 4)

            features = {
                "blur_norm": round(min(1.0, quality.laplacian_var / 300.0), 4),
                "skew_abs_norm": round(min(1.0, abs(quality.skew_angle_deg) / 20.0), 4),
                "contrast_norm": quality.local_contrast,
                "dark_bg_ratio": quality.dark_bg_ratio,
                "mean_logprob": fu.mean_logprob,
                "min_logprob": fu.min_logprob,
                "max_entropy": fu.max_entropy,
                "mean_margin": fu.mean_margin,
                "qa_agreement": round(f_qa[fn], 4),
                "visual_tta_agreement": round(f_vis[fn], 4),
                "format_valid": 1.0 if fmt_ok else 0.0,
                "arithmetic_ok": 1.0 if arith_ok else 0.0,
                "literal_grounding": round(vlm_g, 4),
                "ocr_cross_match": round(ocr_m, 4),
                "p_yes_verify": p_yes,
                "injection_risk": round(field_inj, 4),
                "is_arith_field": 1.0 if fn in _ARITH_FIELDS else 0.0,
                "is_id_field": 1.0 if fn in _ID_FIELDS else 0.0,
            }
            conf = self._score(features)

            if is_abstention_text(vc):
                st, ov, conf = "abstain", None, 0.0
                rsn.append("native_or_confirmed_abstention")
            elif field_inj >= 0.70:
                st, ov, conf = "send_for_review", str(vc), min(conf, 0.20)
                rsn.append("blocked_by_injection_shield")
            elif not fmt_ok:
                st, ov, conf = "send_for_review", str(vc), min(conf, 0.40)
                rsn.append(f"format_check_failed:{fmt_reason}")
            elif not arith_ok:
                st, ov, conf = "send_for_review", str(vc), min(conf, 0.45)
                rsn.append("arithmetic_invariant_failed")
            elif p_yes < self.yes_no_hard_gate:
                st, ov, conf = "send_for_review", str(vc), min(conf, 0.42)
                rsn.append(f"yesno_gate_failed({p_yes:.2f}<{self.yes_no_hard_gate:.2f})")
            elif conf >= tau and grounded:
                st, ov = "accept", str(vc)
                rsn.append("fast_path_accept" if f_stage[fn] == 1 else "conformal_meta_accept")
            else:
                st, ov = "send_for_review", str(vc)
                rsn.append(f"below_conformal_threshold({conf:.2f}<{tau:.2f})")

            decisions.append(
                FieldDecision(
                    doc_id=doc_id, field=fn, value=ov, status=st, confidence=round(conf, 4), reasons=rsn,
                    evidence={
                        "pass1_value": fields1.get(fn),
                        "restored_value": restored_fields.get(fn) if restored_fields else None,
                        "zoom_value": zoom_fields.get(fn),
                        "masked_value": masked_extract.get(fn) if masked_extract else None,
                        "ocr_cross_match": ocr_m,
                        "p_yes_verify": p_yes,
                        "arithmetic_ok": arith_ok,
                        "injection_report": inj_report.to_dict(),
                        "uncertainty": fu.to_dict(),
                    },
                    features=features, stage_reached=f_stage[fn], api_calls=api_calls,
                )
            )

        return decisions, {
            "api_calls": api_calls,
            "mode": "full",
            "image_quality": quality.to_dict(),
            "injection_report": inj_report.to_dict(),
            "arithmetic_stage1": arith1,
            "arithmetic_final": arith_final,
        }
