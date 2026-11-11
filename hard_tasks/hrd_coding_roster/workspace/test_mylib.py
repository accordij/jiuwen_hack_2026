import unittest

import mylib as m


class T(unittest.TestCase):
    def test_day_shift(self):
        self.assertEqual(m.duration_minutes("09:00", "17:00"), 480)

    def test_night_shift(self):
        self.assertEqual(m.duration_minutes("22:00", "06:00"), 480)

    def test_full_day(self):
        self.assertEqual(m.duration_minutes("00:00", "00:00"), 1440)

    def test_one_minute(self):
        self.assertEqual(m.duration_minutes("10:00", "10:01"), 1)

    def test_across_midnight_short(self):
        self.assertEqual(m.duration_minutes("23:30", "00:15"), 45)

    def test_rest_same_day(self):
        self.assertEqual(m.rest_minutes("08:00", "20:00"), 720)

    def test_rest_overnight(self):
        self.assertEqual(m.rest_minutes("17:00", "04:00"), 660)

    def test_rest_full_day(self):
        self.assertEqual(m.rest_minutes("06:00", "06:00"), 1440)

    def test_exact_twelve_hours(self):
        self.assertTrue(m.roster_ok([("08:00", "20:00")]))

    def test_twelve_plus(self):
        self.assertFalse(m.roster_ok([("08:00", "20:01")]))

    def test_exact_eleven_rest(self):
        self.assertTrue(m.roster_ok([("08:00", "17:00"), ("04:00", "10:00")]))

    def test_short_rest(self):
        self.assertFalse(m.roster_ok([("08:00", "18:00"), ("04:00", "09:00")]))

    def test_night_then_day(self):
        self.assertTrue(m.roster_ok([("20:00", "04:00"), ("16:00", "22:00")]))

    def test_two_exact_limits(self):
        self.assertTrue(m.roster_ok([("07:00", "19:00"), ("06:00", "12:00")]))


if __name__ == '__main__':
    unittest.main()
