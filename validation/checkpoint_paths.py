"""Exercise the quick-start directory permissions and the links in a staged model card."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import checkpoint


class CheckpointPaths(unittest.TestCase):
    def test_quick_start_under_group_writable_umask(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            model = root / "models/bf16"
            previous = os.umask(0o002)
            try:
                # The test exercises directory creation without downloading the model.
                with patch.dict(checkpoint.FILES, {}, clear=True):
                    checkpoint.fetch(model)
                out = root / "models/converted/tinyllama.mgwi"
                with patch.object(checkpoint.subprocess, "run") as converter:
                    checkpoint.pack(model, out)
                    converter.assert_called_once()
            finally:
                os.umask(previous)
            for path in (model.parent, model, out.parent):
                self.assertEqual(path.stat().st_mode & 0o777, 0o755)
            shared = root / "shared outputs"
            shared.mkdir()
            shared.chmod(0o775)
            with self.assertRaisesRegex(SystemExit, "chmod go-w"):
                checkpoint.pack(model, shared / "tinyllama.mgwi")
            self.assertEqual(shared.stat().st_mode & 0o777, 0o775)

    def test_staged_card_uses_the_selected_revision(self):
        repo = "https://github.com/example/int-llm"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            model = root / "input.mgwi"
            model.write_bytes(b"fixture")
            with patch.object(checkpoint, "PACKED", hashlib.sha256(model.read_bytes()).hexdigest()):
                for source, revision in [(repo, "HEAD"), (repo + "/tree/release/test", "release/test")]:
                    output = root / revision
                    checkpoint.stage(model, output, source)
                    card = (output / "README.md").read_text()
                    self.assertIn(f"]({source})", card)
                    self.assertIn(f"]({repo}/blob/{revision}/RESULTS.md)", card)
                    self.assertNotIn("{{CODE", card)


if __name__ == "__main__":
    unittest.main()
