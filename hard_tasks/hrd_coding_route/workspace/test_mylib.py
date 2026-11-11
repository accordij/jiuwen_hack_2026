import unittest

import mylib as m


class T(unittest.TestCase):
    def test_wait_for_open(self):
        self.assertEqual(m.wait_start(100, 120, 180), 120)

    def test_start_at_close(self):
        self.assertEqual(m.wait_start(180, 120, 180), 180)

    def test_missed(self):
        self.assertIsNone(m.wait_start(181, 120, 180))

    def test_already_inside(self):
        self.assertEqual(m.wait_start(150, 120, 180), 150)

    def test_finish_after_wait(self):
        self.assertEqual(m.finish_minute(100, 120, 180, 10), 130)

    def test_finish_past_close(self):
        self.assertEqual(m.finish_minute(180, 120, 180, 5), 185)

    def test_finish_missed(self):
        self.assertIsNone(m.finish_minute(181, 120, 180, 5))

    def test_finish_inside(self):
        self.assertEqual(m.finish_minute(150, 120, 180, 10), 160)

    def test_open_equals_close(self):
        self.assertEqual(m.finish_minute(50, 90, 90, 15), 105)


if __name__ == '__main__':
    unittest.main()
