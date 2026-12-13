import unittest, random, threading, tempfile, json
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import parallel as p

class Tests(unittest.TestCase):
    def test_schedule(self):
        for n in [4,16]:
            plan=list(p.schedule(n,random.Random(42)))
            for wave in plan:
                self.assertEqual(set(wave),{(0,0),(0,1),(1,0),(1,1)})
                self.assertTrue(all(wave.count(x)==4 for x in wave))
            for lane in zip(*plan):
                self.assertTrue(all(lane.count(x)==n//4 for x in lane))
                self.assertTrue(all(x[0]!=y[0] for x,y in zip(lane,lane[1:])))

    def test_full_load(self):
        barrier=threading.Barrier(16,timeout=10)
        def pair(exes,cpus,swap,first,depth):
            barrier.wait()
            return [(42,100),(42,100)]
        with tempfile.TemporaryDirectory() as d, patch.object(p,"pair",pair):
            args=SimpleNamespace(cpus=list(range(32)),depth=15,seed=1)
            folder=Path(d)
            self.assertFalse(p.phase(args,"a","a",folder))
            data=[json.loads(line) for line in (folder/"confirm.jsonl").read_text().splitlines()]
            self.assertEqual(len(data),288)
            self.assertEqual(sum(not x["warmup"] for x in data),256)
            for i in range(0,288,16):
                self.assertEqual(len({x[k] for x in data[i:i+16] for k in ("base_cpu","test_cpu")}),32)
            self.assertNotIn("passed",json.loads((folder/"confirm.json").read_text()))

    def test_gate(self):
        for n in (64,256):
            for value,ok in [(101,True),(99,False),(100,False)]:
                self.assertEqual(p.report([(100,value,i%2) for i in range(n)],n==64)["passed"],ok)
        self.assertFalse(p.report([(100,110 if i<32 else 100,i%2) for i in range(256)],False)["passed"])

if __name__=="__main__":
    unittest.main()
