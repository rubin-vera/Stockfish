import unittest
from verify import parse, summarize


class Verification(unittest.TestCase):
    def test_reversal(self):
        out = " 1 100 101 +1\n 2 102 100 -2\nP(speedup > 0) = 0.5"
        self.assertEqual(parse(out, 2, True), [(101,100),(100,102)])
        with self.assertRaises(ValueError):
            parse(out, 3, False)

    def test_screen(self):
        self.assertFalse(summarize([(100,100)]*29+[(50,100)])["passed"])
        self.assertTrue(summarize([(100,101)]*30)["passed"])

    def test_confirmation(self):
        for rows, expected in [
            ([(100,100)]*200, False),
            ([(1000,1002)]*200, False),
            ([(100,99)]*200, False),
            ([(100,103)]*100+[(100,99)]*100, False),
            ([(100,101),(100,100)]*100, True),
            ([(100,101)]*190+[(100,90)]*10, False),
            ([(1000,1001)]*190+[(100,110)]*10, False),
        ]:
            self.assertEqual(summarize(rows)["passed"],expected)


if __name__ == "__main__":
    unittest.main()
