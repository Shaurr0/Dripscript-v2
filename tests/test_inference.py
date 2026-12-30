"""Model scheduling and profile tests. No ML libraries or wardrobe files needed."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from backend import inference
from backend import local_vlm


class Scheduling(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, DS_ML_LOCK="", DS_MODEL_PROFILE="auto")
        env.start()
        self.addCleanup(env.stop)

    def test_profiles(self):
        with patch.object(local_vlm, "WEIGHTS", self.root):
            for file in (local_vlm.SMOL, local_vlm.SMOL_PROJ, local_vlm.SMALL_TEXT):
                self.assertEqual(local_vlm.profile(), "full")
                (self.root/file).touch()
            self.assertEqual(local_vlm.vision_name(), "SmolVLM")
            self.assertEqual(local_vlm.text_weights().name, local_vlm.SMALL_TEXT)
            os.environ["DS_MODEL_PROFILE"] = "full"
            self.assertEqual(local_vlm.vision_name(), "Qwen")
            os.environ["DS_MODEL_PROFILE"] = "invalid"
            with self.assertRaises(ValueError):
                local_vlm.profile()

    def test_nested_and_failed_requests(self):
        waiting, entered = threading.Event(), threading.Event()
        def other():
            waiting.set()
            with inference.slot():
                entered.set()
        thread = threading.Thread(target=other, daemon=True)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with inference.slot(), inference.slot():
                thread.start()
                self.assertTrue(waiting.wait(5))
                self.assertFalse(entered.wait(.1))
                raise RuntimeError("failed")
        thread.join(5)
        self.assertTrue(entered.is_set())

    @unittest.skipUnless(sys.platform=="linux", "Compose uses Linux flock")
    def test_process_lock_and_cleanup(self):
        os.environ["DS_ML_LOCK"] = str(self.root/"shared.lock")
        script = """from backend import inference
print('ready', flush=True)
with inference.slot():
    print('entered')
"""
        with patch.object(inference,"release_models") as release, patch.object(inference,"discard_weights"):
            with self.assertRaisesRegex(RuntimeError,"failed"):
                with inference.slot():
                    with inference.slot():
                        pass
                    release.assert_not_called()
                    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
                    self.addCleanup(child.stdout.close)
                    self.addCleanup(child.wait, 5)
                    self.addCleanup(child.kill)
                    self.assertEqual(child.stdout.readline().strip(), "ready")
                    with self.assertRaises(subprocess.TimeoutExpired):
                        child.wait(.2)
                    raise RuntimeError("failed")
            release.assert_called_once()
            self.assertEqual(child.wait(5), 0)
            self.assertEqual(child.stdout.read().strip(), "entered")


if __name__=="__main__":
    unittest.main()
