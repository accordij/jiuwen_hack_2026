import unittest

import mylib as m


class T(unittest.TestCase):
    def test_dollars_with_sign(self):
        self.assertEqual(m.parse_money("$12"), 1200)

    def test_bare_dollars(self):
        self.assertEqual(m.parse_money("12"), 1200)

    def test_parens(self):
        self.assertEqual(m.parse_money("(12.50)"), -1250)

    def test_commas(self):
        self.assertEqual(m.parse_money("$1,234.50"), 123450)

    def test_half_dollar(self):
        self.assertEqual(m.parse_money("0.5"), 50)

    def test_paren_cents(self):
        self.assertEqual(m.parse_money("(0.05)"), -5)

    def test_padded(self):
        self.assertEqual(m.parse_money("  $8 "), 800)

    def test_paren_commas(self):
        self.assertEqual(m.parse_money("(1,000.00)"), -100000)

    def test_zero_dollars(self):
        self.assertEqual(m.parse_money("0"), 0)

    def test_two_and_a_half(self):
        self.assertEqual(m.parse_money("2.5"), 250)

    def test_leading_minus(self):
        self.assertEqual(m.parse_money("-3"), -300)

    def test_minus_cents(self):
        self.assertEqual(m.parse_money("-$0.10"), -10)

    def test_one_debit(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "10.00"}]), 1000)

    def test_debit_and_credit(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "10.00"}, {"id": "2", "kind": "credit", "amount": "3.00"}]), 700)

    def test_void_the_debit(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "10.00"}, {"id": "3", "kind": "void", "amount": "0", "ref": "1"}]), 0)

    def test_void_the_credit(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "10.00"}, {"id": "2", "kind": "credit", "amount": "4.00"}, {"id": "3", "kind": "void", "amount": "4.00", "ref": "2"}]), 1000)

    def test_void_first_of_two(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "5.00"}, {"id": "2", "kind": "debit", "amount": "7.00"}, {"id": "3", "kind": "void", "amount": "5.00", "ref": "1"}]), 700)

    def test_void_unknown_ref(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "5.00"}, {"id": "9", "kind": "void", "amount": "5.00", "ref": "missing"}]), 500)

    def test_bare_amount_debit(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "6"}]), 600)

    def test_void_paren_amount(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "(2.00)"}, {"id": "2", "kind": "void", "amount": "0", "ref": "1"}]), 0)

    def test_two_voids(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "debit", "amount": "8.00"}, {"id": "2", "kind": "debit", "amount": "1.00"}, {"id": "3", "kind": "void", "amount": "0", "ref": "1"}, {"id": "4", "kind": "void", "amount": "0", "ref": "2"}]), 0)

    def test_credit_only(self):
        self.assertEqual(m.posting_balance([{"id": "1", "kind": "credit", "amount": "1.25"}]), -125)

    def test_tax_tie(self):
        self.assertEqual(m.tax_cents(105, 10), 11)

    def test_tax_tie_high(self):
        self.assertEqual(m.tax_cents(115, 10), 12)

    def test_tax_three_quarters(self):
        self.assertEqual(m.tax_cents(250, 7.5), 19)

    def test_tax_exact(self):
        self.assertEqual(m.tax_cents(100, 10), 10)

    def test_tax_half_cent(self):
        self.assertEqual(m.tax_cents(1, 50), 1)

    def test_tax_point_nine(self):
        self.assertEqual(m.tax_cents(999, 10), 100)

    def test_tax_five_at_ten(self):
        self.assertEqual(m.tax_cents(5, 10), 1)

    def test_tax_quarter_tie(self):
        self.assertEqual(m.tax_cents(20, 2.5), 1)

    def test_tax_zero(self):
        self.assertEqual(m.tax_cents(0, 20), 0)

    def test_tax_large(self):
        self.assertEqual(m.tax_cents(1999, 7.5), 150)

    def test_window_both_ends(self):
        self.assertEqual(m.sum_between([("2024-01-01", 5), ("2024-01-02", 7), ("2024-01-03", 11)], "2024-01-01", "2024-01-03"), 23)

    def test_window_one_day(self):
        self.assertEqual(m.sum_between([("2024-01-01", 5), ("2024-01-02", 7)], "2024-01-02", "2024-01-02"), 7)

    def test_window_left_edge(self):
        self.assertEqual(m.sum_between([("2024-01-01", 5), ("2024-01-02", 7), ("2024-01-03", 11)], "2024-01-01", "2024-01-02"), 12)

    def test_window_right_edge(self):
        self.assertEqual(m.sum_between([("2024-01-01", 5), ("2024-01-02", 7), ("2024-01-03", 11)], "2024-01-02", "2024-01-03"), 18)

    def test_window_outside(self):
        self.assertEqual(m.sum_between([("2024-01-02", 7)], "2024-01-01", "2024-01-01"), 0)

    def test_window_single_row(self):
        self.assertEqual(m.sum_between([("2024-05-01", 42)], "2024-05-01", "2024-05-01"), 42)

    def test_window_gap(self):
        self.assertEqual(m.sum_between([("2024-01-01", 5), ("2024-01-09", 9)], "2024-01-01", "2024-01-09"), 14)

    def test_window_negatives(self):
        self.assertEqual(m.sum_between([("2024-02-01", -4), ("2024-02-02", 10)], "2024-02-01", "2024-02-02"), 6)


if __name__ == '__main__':
    unittest.main()
