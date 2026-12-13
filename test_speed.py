import io
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch, Mock
from speed import measure


class Gates(unittest.TestCase):
    def test_boundaries(self):
        for gain, stage, expected in [(49,1,False),(50,1,False),(51,1,True),
                                      (99,2,False),(100,2,True),(149,3,False),
                                      (150,3,True),(-40,1,False)]:
            text = "".join(f"{i} 10000 {10000+gain} {gain:+}\n" for i in (1,2))
            text += "P(speedup > 0) = 0.99"
            self.assertEqual(measure(text, 2, stage)["passed"], expected)
            with self.assertRaises(ValueError):
                measure(text, 4, stage)
            with self.assertRaises(ValueError):
                measure(text.split("P(")[0], 2, stage)

    def test_promotion(self):
        import os
        import tempfile
        import json
        from pathlib import Path
        from speed import main, git
        start = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                git("init", "-q", "-b", "trial")
                git("config", "user.name", "Test")
                git("config", "user.email", "test@example.org")
                git("commit", "--allow-empty", "-qm", "root")
                root = git("rev-parse", "HEAD")
                git("branch", "speed-baseline")
                lab = Path(".git/speed-lab")
                lab.mkdir()
                tool = lab / "pyshbench"
                tool.write_text("print('1 10000 10060 +60\\n2 10000 10070 +70\\nP(speedup > 0) = 1')")
                (lab / "config.json").write_text(json.dumps(dict(
                    root=root, nodes=123, runs=2, tool=git("hash-object", str(tool)))))
                with patch.dict(sys.modules, {"fcntl":Mock(LOCK_EX=2, LOCK_NB=4)}), \
                     patch.object(sys, "argv", ["speed.py","test","HEAD"]), \
                     patch("speed.build", return_value="fake"), \
                     patch("speed.signature", return_value=123), redirect_stdout(io.StringIO()):
                    git("commit","--allow-empty","-qm","first")
                    main()
                    first = git("rev-parse","HEAD")
                    self.assertEqual(git("rev-parse","speed-baseline"), first)
                    git("commit","--allow-empty","-qm","second")
                    main()
                    self.assertEqual(git("rev-parse","speed-baseline"), first)
                    git("commit","--allow-empty","-qm","stacked")
                    with self.assertRaises(SystemExit):
                        main()
            finally:
                os.chdir(start)

    def test_real_parser(self):
        import os
        path = os.environ.get("PYSHBENCH")
        if not path:
            self.skipTest("Set PYSHBENCH to the pinned script")
        samples = iter([1000000,1006000,1000000,1007000])
        def launch(*args, **kwargs):
            return Mock(stderr=io.BytesIO(f"Nodes/second : {next(samples)}".encode()))
        out = io.StringIO()
        with patch.dict(sys.modules, {"psutil":Mock(cpu_count=Mock(return_value=4))}), \
             patch("subprocess.Popen", launch), patch.object(sys, "argv", [path,"a","b","2"]), \
             patch("platform.processor", return_value="mock"), redirect_stdout(out):
            runpy.run_path(path)
        self.assertEqual(measure(out.getvalue(), 2, 1)["gain_pct"], 0.65)


if __name__ == "__main__":
    unittest.main()
