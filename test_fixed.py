import random, tempfile, unittest, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter
import fixed


class TestFixed(unittest.TestCase):
    def test_schedule(self):
        for n in (30,200):
            plan = list(fixed.schedule(n,random.Random(9)))
            self.assertEqual(len(plan),n)
            self.assertEqual(sum(b for a,b in plan),n//2)
            self.assertTrue(all(a==i%2 for i,(a,b) in enumerate(plan)))
            if n==200:
                for i in range(0,n,20):
                    self.assertEqual(sorted(Counter(plan[i:i+20]).values()),[5]*4)

    def test_parse(self):
        self.assertEqual(fixed.parse(b"Nodes searched  : 1234\nNodes/second : 987"),(1234,987))
        with self.assertRaises(ValueError):
            fixed.parse(b"Nodes searched: 0")

    def test_order(self):
        starts = [k for s,k in fixed.schedule(200,random.Random(1))]
        self.assertTrue(fixed.report([(100,101)]*200,starts)["passed"])
        self.assertFalse(fixed.report([(100,100)]*200,starts)["passed"])
        self.assertFalse(fixed.report([(100,105 if k else 99) for k in starts],starts)["passed"])

    @patch("fixed.pair")
    def test_control(self,pair):
        pair.return_value = [(42,100),(42,100)]
        args = SimpleNamespace(seed=1,depth=15,cpus=[8,12])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertFalse(fixed.phase(args,"a","a",p))
            self.assertEqual(pair.call_count,205)
            self.assertNotIn("passed",json.loads((p/"confirm.json").read_text()))
            pair.return_value = [(42,100),(43,100)]
            with self.assertRaises(SystemExit):
                fixed.phase(args,"a","b",p)


if __name__ == "__main__":
    unittest.main()
