import unittest

import mylib as m


class T(unittest.TestCase):
    def test_mon_to_fri(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-08", []), 5)

    def test_one_monday(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-04", []), 1)

    def test_holiday_then_sunday(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-10", ["2024-03-06"]), 4)

    def test_midweek_holiday(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-08", ["2024-03-06"]), 4)

    def test_weekend_only(self):
        self.assertEqual(m.teaching_days("2024-03-09", "2024-03-10", []), 0)

    def test_the_day_is_a_holiday(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-04", ["2024-03-04"]), 0)

    def test_two_fridays_off(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-15", ["2024-03-08", "2024-03-15"]), 8)

    def test_holiday_on_saturday(self):
        self.assertEqual(m.teaching_days("2024-03-04", "2024-03-10", ["2024-03-09"]), 5)


if __name__ == '__main__':
    unittest.main()
