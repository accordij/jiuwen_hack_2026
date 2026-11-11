import unittest

import mylib as m


class T(unittest.TestCase):
    def test_qty_price(self):
        self.assertEqual(m.line_cents("Gauze 2 x 3.50"), 700)

    def test_parens_price(self):
        self.assertEqual(m.line_cents("Gauze 2 x (3.50)"), -700)

    def test_trailing_minus(self):
        self.assertEqual(m.line_cents("Rebate 1.25-"), -125)

    def test_whole_dollars(self):
        self.assertEqual(m.line_cents("Bolt 1 x 2"), 200)

    def test_zero_qty(self):
        self.assertEqual(m.line_cents("Note 0 x 4.00"), 0)

    def test_single_token(self):
        self.assertEqual(m.line_cents("Donation 12"), 1200)

    def test_paren_single(self):
        self.assertEqual(m.line_cents("Credit (0.40)"), -40)

    def test_comma_price(self):
        self.assertEqual(m.line_cents("Crate 3 x 1,200.00"), 360000)

    def test_minus_with_qty(self):
        self.assertEqual(m.line_cents("Return 4 x 2.00-"), -800)


if __name__ == '__main__':
    unittest.main()
