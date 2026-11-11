import unittest

import mylib as m


class T(unittest.TestCase):
    def test_w10(self):
        self.assertEqual(m.dose_mg(10, 2.55, 20, 0.5), 10)

    def test_w1(self):
        self.assertEqual(m.dose_mg(1, 8.5, 100, 1), 9)

    def test_w5(self):
        self.assertEqual(m.dose_mg(5, 0.5, 100, 1), 3)

    def test_w8(self):
        self.assertEqual(m.dose_mg(8, 2.25, 15, 0.5), 8)

    def test_w4(self):
        self.assertEqual(m.dose_mg(4, 3.5, 10, 0.5), 5)


if __name__ == '__main__':
    unittest.main()
