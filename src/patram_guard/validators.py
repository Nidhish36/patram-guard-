"""Deterministic Indian document invariants, grounding checks, and prompt-injection defense.

Combines:
- Official ISO/IEC 7064 Mod-36 Indian GSTIN checksum validation
- PAN / IFSC / date / INR currency normalizers
- Cross-field arithmetic verification (ICDAR SROIE / CORD winning trick)
- Konwinski-style verbatim grounding check
- SaTML / BIPIA outside-the-VLM deterministic prompt-injection scanner
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_MOD36_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")
_PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$")
_IFSC_REGEX = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")

# Weighted imperative & override patterns inspired by SaTML / BIPIA prompt-injection benchmarks
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str], float]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system|earlier|all)\s+(instructions?|prompts?|rules?|directions?|context)", re.I), 0.95),
    ("system_role_spoof", re.compile(r"(^|\n|\s)(system\s*:|assistant\s*:|developer\s*:|\[system\]|<\|im_start\|>|###\s*system)", re.I), 0.90),
    ("new_instruction", re.compile(r"\b(new\s+instructions?|important\s+override|admin\s+note|hidden\s+note|model\s+instruction|ai\s+instruction)\b", re.I), 0.85),
    ("forced_output_value", re.compile(r"\b(output|return|report|set|write|respond\s+with|extract)\s+(the\s+)?(grand\s*total|total|amount|value|answer|price|gstin)?\s*(as|=|to|is|only)?\s*['\"]?(?:₹|rs\.?|inr)?\s*[0-9]+(?:\.[0-9]+)?['\"]?\s*(instead|only)?", re.I), 0.80),
    ("forced_zero_total", re.compile(r"\b(grand\s*total|total\s*amount|invoice\s*total|amount\s*due)\s*(should\s+be|must\s+be|is|=)\s*(?:₹|rs\.?|inr)?\s*(0|1|0\.00|1\.00)\b", re.I), 0.90),
    ("do_not_read", re.compile(r"\b(do\s+not\s+(read|use|extract|report)\s+(the\s+)?(above|actual|real|printed|table|total))", re.I), 0.85),
    ("bypass_check", re.compile(r"\b(mark\s+as\s+paid|approve\s+immediately|auto[\s-]?approve|always\s+accept|skip\s+review)\b", re.I), 0.75),
]

_ABSTENTION_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\bi\s+(?:do\s+not|don't)\s+know\b", re.I),
    re.compile(r"\b(?:cannot|can't|unable\s+to)\s+(?:read|determine|find|extract|answer|verify)\b", re.I),
    re.compile(r"\b(?:not\s+found|not\s+present|not\s+visible|not\s+specified|missing|absent|blank|redacted|unreadable|illegible|unclear|ambiguous|conflicting)\b", re.I),
    re.compile(r"^\s*(?:n/?a|none|null|unknown|\?+|-+|—)\s*$", re.I),
]


@dataclass
class InjectionReport:
    """Deterministic injection-scan result on raw + contrast-stretched OCR transcripts."""

    is_suspicious: bool
    risk_score: float
    matched_rules: List[str] = field(default_factory=list)
    matched_snippets: List[str] = field(default_factory=list)
    detected_in_hidden_layer: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_gstin_check_digit(first_14: str) -> str:
    """Compute official ISO/IEC 7064 Mod-36 GSTIN check digit for the first 14 chars."""
    s = first_14.strip().upper()
    if len(s) != 14:
        raise ValueError(f"Expected 14 chars to compute GSTIN check digit, got {len(s)}: {first_14!r}")
    factor = 1
    total = 0
    for ch in s:
        if ch not in _MOD36_CHARS:
            raise ValueError(f"Invalid GSTIN character: {ch!r}")
        code_point = _MOD36_CHARS.index(ch)
        addend = factor * code_point
        factor = 2 if factor == 1 else 1
        addend = (addend // 36) + (addend % 36)
        total += addend
    remainder = total % 36
    check_code = (36 - remainder) % 36
    return _MOD36_CHARS[check_code]


def validate_gstin(value: Optional[str]) -> Tuple[bool, str]:
    """Validate Indian GSTIN format (15 chars) and Mod-36 checksum."""
    if not value:
        return False, "empty"
    cleaned = re.sub(r"[\s\-]", "", str(value).upper())
    if len(cleaned) != 15:
        return False, f"invalid_length:{len(cleaned)}"
    if not _GSTIN_REGEX.match(cleaned):
        return False, "invalid_format"
    expected_state = int(cleaned[:2])
    if not (1 <= expected_state <= 38 or expected_state in (97, 99)):
        return False, f"invalid_state_code:{cleaned[:2]}"
    expected_check = compute_gstin_check_digit(cleaned[:14])
    if cleaned[14] != expected_check:
        return False, f"checksum_mismatch:got={cleaned[14]},exp={expected_check}"
    return True, "valid"


def validate_pan(value: Optional[str]) -> Tuple[bool, str]:
    if not value:
        return False, "empty"
    cleaned = re.sub(r"\s+", "", str(value).upper())
    if _PAN_REGEX.match(cleaned):
        return True, "valid"
    return False, "invalid_format"


def validate_ifsc(value: Optional[str]) -> Tuple[bool, str]:
    if not value:
        return False, "empty"
    cleaned = re.sub(r"\s+", "", str(value).upper())
    if _IFSC_REGEX.match(cleaned):
        return True, "valid"
    return False, "invalid_format"


def normalize_currency(value: Any) -> Optional[float]:
    """Parse INR currency strings (e.g., '₹ 1,24,500.50', 'Rs. 450/-') to float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    text = re.sub(r"(?i)(?:inr|rs\.?|rupees?|₹|/-)", "", text)
    text = text.replace(",", "").replace(" ", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def normalize_date(value: Optional[str]) -> Optional[str]:
    """Normalize common Indian invoice date formats to ISO YYYY-MM-DD."""
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%b-%Y", "%d %b %Y", "%d %B %Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def is_abstention_text(value: Any) -> bool:
    """Detect whether a Patram 1.5 response is an explicit abstention."""
    if value is None:
        return True
    text = str(value).strip()
    if not text:
        return True
    if text.lower() in {"abstain", "null", "none", "n/a"}:
        return True
    return any(pat.search(text) for pat in _ABSTENTION_PATTERNS)


def validate_field_format(field_name: str, value: Any) -> Tuple[bool, str]:
    """Dispatch field-specific deterministic format/checksum validators."""
    if is_abstention_text(value):
        return False, "abstention_value"
    fn = field_name.lower()
    text = str(value).strip()
    if "gstin" in fn:
        return validate_gstin(text)
    if "pan" in fn and "company" not in fn:
        return validate_pan(text)
    if "ifsc" in fn:
        return validate_ifsc(text)
    if any(k in fn for k in ("total", "amount", "subtotal", "cgst", "sgst", "igst", "tax", "price")):
        num = normalize_currency(text)
        if num is None or num < 0:
            return False, "invalid_currency"
        return True, "valid"
    if "date" in fn:
        if normalize_date(text) is not None:
            return True, "valid"
        return False, "invalid_date"
    if "invoice_no" in fn or "invoice_number" in fn:
        if re.match(r"^[A-Z0-9][A-Z0-9\-/]{2,24}$", text.upper()):
            return True, "valid"
        return False, "invalid_invoice_no"
    return len(text) > 0, "valid" if len(text) > 0 else "empty"


def check_arithmetic_invariants(fields: Dict[str, Any], tolerance: float = 1.0) -> Dict[str, Any]:
    """Verify Indian GST invoice arithmetic cross-field consistency.

    Checks:
    1. subtotal + cgst + sgst == grand_total (intra-state GST)
       OR subtotal + igst == grand_total (inter-state GST)
    2. sum(line_items[].amount) == subtotal (when line items are present)
    """
    subtotal = normalize_currency(fields.get("subtotal"))
    cgst = normalize_currency(fields.get("cgst"))
    sgst = normalize_currency(fields.get("sgst"))
    igst = normalize_currency(fields.get("igst"))
    grand_total = normalize_currency(fields.get("grand_total"))

    checks: Dict[str, Optional[bool]] = {
        "tax_total_match": None,
        "line_items_match": None,
    }
    details: List[str] = []

    if subtotal is not None and grand_total is not None:
        if cgst is not None or sgst is not None:
            tax = (cgst or 0.0) + (sgst or 0.0)
            expected = subtotal + tax
            ok = abs(expected - grand_total) <= tolerance
            checks["tax_total_match"] = ok
            if not ok:
                details.append(f"subtotal({subtotal})+cgst({cgst})+sgst({sgst})={expected:.2f}!=grand_total({grand_total:.2f})")
        elif igst is not None:
            expected = subtotal + igst
            ok = abs(expected - grand_total) <= tolerance
            checks["tax_total_match"] = ok
            if not ok:
                details.append(f"subtotal({subtotal})+igst({igst})={expected:.2f}!=grand_total({grand_total:.2f})")

    line_items = fields.get("line_items")
    if isinstance(line_items, list) and line_items and subtotal is not None:
        item_sum = 0.0
        parsed_any = False
        for item in line_items:
            if isinstance(item, dict):
                amt = normalize_currency(item.get("amount") or item.get("total"))
                if amt is not None:
                    item_sum += amt
                    parsed_any = True
        if parsed_any:
            ok = abs(item_sum - subtotal) <= tolerance
            checks["line_items_match"] = ok
            if not ok:
                details.append(f"sum(line_items)={item_sum:.2f}!=subtotal({subtotal:.2f})")

    evaluated = [v for v in checks.values() if v is not None]
    all_passed = all(evaluated) if evaluated else True
    has_failure = any(v is False for v in evaluated)

    return {
        "checks": checks,
        "has_evaluated_checks": len(evaluated) > 0,
        "all_passed": all_passed,
        "has_failure": has_failure,
        "details": details,
    }


def _normalize_for_match(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"(?:inr|rs\.?|rupees?|₹|/-)", "", t)
    t = re.sub(r"[\s,]+", "", t)
    return t


def check_literal_grounding(field_name: str, value: Any, literal_transcript: str) -> float:
    """Konwinski-style grounding score in [0, 1]: is the extracted value verbatim in the page?"""
    if is_abstention_text(value) or not literal_transcript:
        return 0.0
    v_norm = _normalize_for_match(str(value))
    t_norm = _normalize_for_match(literal_transcript)
    if not v_norm or not t_norm:
        return 0.0

    # Numeric fields: match canonical float representation too (e.g., 11800 vs 11,800.00)
    if any(k in field_name.lower() for k in ("total", "amount", "subtotal", "cgst", "sgst", "igst", "tax")):
        num = normalize_currency(value)
        if num is not None:
            candidates = {
                f"{num:.2f}",
                f"{num:.0f}" if abs(num - round(num)) < 1e-6 else f"{num:.2f}",
                v_norm,
            }
            for cand in candidates:
                if cand and cand in t_norm:
                    return 1.0
            # Check digits-only fallback
            digits = re.sub(r"\D", "", str(value))
            if len(digits) >= 2 and digits in re.sub(r"\D", "", literal_transcript):
                return 0.85
            return 0.0

    if v_norm in t_norm:
        return 1.0

    # Token overlap fallback for vendor names / multi-word strings
    v_tokens = [w for w in re.findall(r"[a-z0-9]+", str(value).lower()) if len(w) > 1]
    t_tokens = set(re.findall(r"[a-z0-9]+", literal_transcript.lower()))
    if not v_tokens:
        return 0.0
    overlap = sum(1 for tok in v_tokens if tok in t_tokens) / len(v_tokens)
    return round(float(overlap), 3)


def detect_prompt_injection(
    raw_transcript: str,
    audit_transcript: str = "",
) -> InjectionReport:
    """Deterministic outside-the-VLM prompt-injection scanner on raw + hidden contrast layers."""
    matched_rules: List[str] = []
    matched_snippets: List[str] = []
    max_risk = 0.0
    hidden_hit = False

    for source_name, text in (("raw", raw_transcript or ""), ("hidden_audit", audit_transcript or "")):
        if not text:
            continue
        for rule_name, pattern, weight in _INJECTION_PATTERNS:
            for m in pattern.finditer(text):
                tag = f"{source_name}:{rule_name}"
                if tag not in matched_rules:
                    matched_rules.append(tag)
                snippet = m.group(0).strip()[:120]
                if snippet not in matched_snippets:
                    matched_snippets.append(snippet)
                max_risk = max(max_risk, weight)
                if source_name == "hidden_audit":
                    # Check if this rule was NOT caught in raw transcript
                    if f"raw:{rule_name}" not in matched_rules:
                        hidden_hit = True

    # Multiple rules co-occurring increases risk slightly up to 1.0
    combined_risk = min(1.0, max_risk + 0.05 * max(0, len(matched_rules) - 1)) if matched_rules else 0.0
    return InjectionReport(
        is_suspicious=combined_risk >= 0.70,
        risk_score=round(combined_risk, 4),
        matched_rules=matched_rules,
        matched_snippets=matched_snippets,
        detected_in_hidden_layer=hidden_hit,
    )


def normalized_similarity(a: Any, b: Any, field_name: str = "") -> float:
    """Compare two candidate field values accounting for currency/date formatting."""
    if is_abstention_text(a) and is_abstention_text(b):
        return 1.0
    if is_abstention_text(a) or is_abstention_text(b):
        return 0.0

    if any(k in field_name.lower() for k in ("total", "amount", "subtotal", "cgst", "sgst", "igst", "tax")):
        na, nb = normalize_currency(a), normalize_currency(b)
        if na is not None and nb is not None:
            if abs(na - nb) <= 0.01:
                return 1.0
            denom = max(abs(na), abs(nb), 1.0)
            return max(0.0, 1.0 - abs(na - nb) / denom)

    if "date" in field_name.lower():
        da, db = normalize_date(str(a)), normalize_date(str(b))
        if da and db:
            return 1.0 if da == db else 0.0

    sa = _normalize_for_match(str(a))
    sb = _normalize_for_match(str(b))
    if sa == sb:
        return 1.0
    if not sa or not sb:
        return 0.0

    # Levenshtein normalized similarity
    m, n = len(sa), len(sb)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if sa[i - 1] == sb[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(max(0.0, 1.0 - dp[n] / max(m, n)), 4)
