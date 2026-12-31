from decimal import Decimal
from payment_fraud_sentinel.engine import compute_expected_loss, compute_threshold_loss_cents

def test_expected_loss_exact_decimal() -> None:
    assert compute_expected_loss(Decimal("0.05"), Decimal("0.40"), 100000) == 2000

def test_threshold_loss_cents_matches_baseline() -> None:
    loss = compute_threshold_loss_cents(
        total_tx=100000,
        fraud_rate=Decimal("0.0025"),
        recall=Decimal("0.78"),
        fpr=Decimal("0.0045"),
        fn_cost_cents=14000,
        fp_cost_cents=1200,
    )
    assert loss == 1308650
