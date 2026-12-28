"""Run with python3 .github/test_cran_site.py (no network or credentials)."""

import tempfile
import unittest
from pathlib import Path

from cran_site import cran_version, needs_update, verify_release


class SiteTest(unittest.TestCase):
    def test_index(self):
        index = "Package: foo\nVersion: 1.2.0\n\nPackage: fooR\nVersion: 1.2.1\n"
        self.assertIsNone(cran_version("bar", index))
        self.assertEqual(cran_version("foo", index), "1.2.0")
        for bad in ("<html>error</html>", index * 2, index.replace("1.2.0", "../bad")):
            with self.assertRaises(ValueError):
                cran_version("foo", bad)

    def test_transition(self):
        home = '<small class="nav-text text-muted">1.9.0</small>'
        self.assertTrue(needs_update("1.10.0", home))
        self.assertFalse(needs_update("1.9.0", home + '<meta name="cran-release" content="1.9.0">'))
        self.assertFalse(needs_update("1.9.0", home))
        with self.assertRaises(ValueError):
            needs_update("1.8.0", home)
        with self.assertRaises(ValueError):
            needs_update("1.9.0", "<html>error</html>")

    def test_published_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            pin = Path(tmp) / "cran-1.9.0.yaml"
            pin.write_text("  SHA256: " + "a" * 64 + "\n")
            release = dict(tag_name="v1.9.0", draft=False, prerelease=False,
                           assets=[dict(name="foo_1.9.0.tar.gz", digest="sha256:" + "a" * 64)])
            verify_release("foo", "1.9.0", release, pin)
            for change in [dict(draft=True), dict(prerelease=True), dict(tag_name="v1.8.0"),
                           dict(assets=[])]:
                with self.assertRaises(ValueError):
                    verify_release("foo", "1.9.0", {**release, **change}, pin)
            pin.write_text("  SHA256: " + "b" * 64 + "\n")
            with self.assertRaises(ValueError):
                verify_release("foo", "1.9.0", release, pin)


if __name__ == "__main__":
    unittest.main()
