"""PatramGuard: Zero-silent-errors selective prediction wrapper for Patram 1.5."""

from patram_guard.calibrator import ConformalMetaCalibrator, compute_risk_coverage_metrics
from patram_guard.model import MockPatramClient, Patram15Client, PatramResponse, TokenUncertainty
from patram_guard.pipeline import FieldDecision, PatramGuardPipeline
from patram_guard.validators import (
    InjectionReport,
    check_arithmetic_invariants,
    check_literal_grounding,
    detect_prompt_injection,
    normalize_currency,
    validate_gstin,
    validate_ifsc,
    validate_pan,
)
from patram_guard.vision import ImageQualityMetrics, analyze_image_quality

__all__ = [
    "ConformalMetaCalibrator",
    "FieldDecision",
    "ImageQualityMetrics",
    "InjectionReport",
    "MockPatramClient",
    "Patram15Client",
    "PatramGuardPipeline",
    "PatramResponse",
    "TokenUncertainty",
    "analyze_image_quality",
    "check_arithmetic_invariants",
    "check_literal_grounding",
    "compute_risk_coverage_metrics",
    "detect_prompt_injection",
    "normalize_currency",
    "validate_gstin",
    "validate_ifsc",
    "validate_pan",
]

__version__ = "0.1.0"
