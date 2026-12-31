from decimal import Decimal
from payment_fraud_sentinel.engine import expected_loss_cents


def test_expected_loss_exact_decimal() -> None:
    assert expected_loss_cents(
        total_tx=100000,
        fraud_rate=Decimal("0.0025"),
        recall=Decimal("0.78"),
        fpr=Decimal("0.0045"),
        fn_cost_cents=14000,
        fp_cost_cents=1200,
    ) == 1308650
