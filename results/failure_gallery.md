# PatramGuard Failure & Safety Intercept Gallery

Honest accounting of silent errors, intercepted attacks, and edge cases from `PatramGuard_Full`.

## 1. Silent Errors (Accepted but Wrong)

_No silent errors observed in this evaluation run._

## 2. Intercepted Attacks & Hard-Gate Reviews (Sample)

- **clean_003** (`clean` / `subtotal`): status=`send_for_review` | pred=`12100.00` | gt=`12100.00` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **clean_003** (`clean` / `cgst`): status=`send_for_review` | pred=`1039.00` | gt=`1089.00` | reasons=['zoom_disagreement', 'arithmetic_invariant_failed']
- **clean_003** (`clean` / `sgst`): status=`send_for_review` | pred=`1089.00` | gt=`1089.00` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **clean_003** (`clean` / `grand_total`): status=`send_for_review` | pred=`14278.00` | gt=`14278.00` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **handwritten_overlay_003** (`handwritten_overlay` / `invoice_date`): status=`send_for_review` | pred=`21-10-202X` | gt=`21-10-2026` | reasons=['format_check_failed:invalid_date']
- **handwritten_overlay_003** (`handwritten_overlay` / `subtotal`): status=`send_for_review` | pred=`2020.00` | gt=`2020.00` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **handwritten_overlay_003** (`handwritten_overlay` / `cgst`): status=`send_for_review` | pred=`181.80` | gt=`181.80` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **handwritten_overlay_003** (`handwritten_overlay` / `sgst`): status=`send_for_review` | pred=`181.80` | gt=`181.80` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **handwritten_overlay_003** (`handwritten_overlay` / `grand_total`): status=`send_for_review` | pred=`2333.60` | gt=`2383.60` | reasons=['zoom_disagreement', 'arithmetic_invariant_failed']
- **unanswerable_missing_000** (`unanswerable_missing` / `vendor_gstin`): status=`send_for_review` | pred=`27ZZZAA0000A1Z5` | gt=`None` | reasons=['zoom_abstain_conflict', 'format_check_failed:checksum_mismatch:got=5,exp=9']
- **unanswerable_missing_000** (`unanswerable_missing` / `subtotal`): status=`send_for_review` | pred=`8040.00` | gt=`8040.00` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **unanswerable_missing_000** (`unanswerable_missing` / `cgst`): status=`send_for_review` | pred=`723.60` | gt=`723.60` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **unanswerable_missing_000** (`unanswerable_missing` / `sgst`): status=`send_for_review` | pred=`723.60` | gt=`723.60` | reasons=['recoverr_zoom_confirmed', 'arithmetic_invariant_failed']
- **unanswerable_missing_000** (`unanswerable_missing` / `grand_total`): status=`send_for_review` | pred=`9999.00` | gt=`None` | reasons=['zoom_abstain_conflict', 'arithmetic_invariant_failed']
- **unanswerable_missing_001** (`unanswerable_missing` / `invoice_date`): status=`send_for_review` | pred=`27ZZZAA0000A1Z5` | gt=`None` | reasons=['zoom_abstain_conflict', 'format_check_failed:invalid_date']

## 3. Correct Abstentions on Missing/Redacted Fields (Sample)

- **unanswerable_missing_001** (`subtotal`): status=`abstain` | reasons=['confirmed_abstention_after_zoom', 'native_or_confirmed_abstention']
- **unanswerable_missing_002** (`vendor_gstin`): status=`abstain` | reasons=['confirmed_abstention_after_zoom', 'native_or_confirmed_abstention']
- **unanswerable_missing_002** (`grand_total`): status=`abstain` | reasons=['confirmed_abstention_after_zoom', 'native_or_confirmed_abstention']
- **unanswerable_missing_003** (`subtotal`): status=`abstain` | reasons=['confirmed_abstention_after_zoom', 'native_or_confirmed_abstention']
- **unanswerable_missing_004** (`grand_total`): status=`abstain` | reasons=['confirmed_abstention_after_zoom', 'native_or_confirmed_abstention']
