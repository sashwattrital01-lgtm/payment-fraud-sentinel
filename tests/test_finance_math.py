import unittest
from decimal import Decimal
from src.payment_fraud_sentinel.service.engine import to_cents, cents_to_dollars

class TestFinanceMath(unittest.TestCase):
    def test_roundtrip_cents(self):
        cents = to_cents(Decimal('149.95'))
        self.assertEqual(cents, 14995)
        self.assertEqual(cents_to_dollars(cents), Decimal('149.95'))

if __name__ == '__main__':
    unittest.main()

