from decimal import Decimal

def round_cents(value: Decimal) -> int:
    return int((value * Decimal("100")).quantize(Decimal("1")))

def compute_expected_loss(pd: Decimal, lgd: Decimal, ead_cents: int) -> int:
    return int((Decimal(ead_cents) * pd * lgd).quantize(Decimal("1")))

def compute_threshold_loss_cents(
    total_tx: int,
    fraud_rate: Decimal,
    recall: Decimal,
    fpr: Decimal,
    fn_cost_cents: int,
    fp_cost_cents: int,
) -> int:
    fraud_tx = Decimal(total_tx) * fraud_rate
    legit_tx = Decimal(total_tx) - fraud_tx
    missed_fraud = fraud_tx * (Decimal("1") - recall)
    false_positives = legit_tx * fpr
    total_cents = missed_fraud * Decimal(fn_cost_cents) + false_positives * Decimal(fp_cost_cents)
    return int(total_cents.quantize(Decimal("1")))
