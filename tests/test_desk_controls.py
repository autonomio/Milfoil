"""The desk's notebook, readings, rerun and futures controls, driven in node with a small DOM stand-in."""

from pathlib import Path
import shutil
import subprocess
import unittest

HERE = Path(__file__).parent


class DeskControlTests(unittest.TestCase):
    def test_controls_never_tell_the_reader_something_untrue(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        run = subprocess.run([node, str(HERE / "desk_controls.mjs")], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)


if __name__ == "__main__":
    unittest.main()
