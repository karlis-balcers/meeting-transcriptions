"""Offline release checks in a disposable repository. Never contact GitHub."""

from hashlib import sha256
import os
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest

import version


PUBLISH = Path(__file__).resolve().with_name("publish.sh")
MAIN = "refs/heads/main"


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(work.name)
        version.git("init", "--quiet", "-b", "main")
        version.git("config", "user.name", "Release tests")
        version.git("config", "user.email", "test@example.invalid")
        version.git("config", "commit.gpgsign", "false")
        version.git("config", "tag.gpgsign", "false")
        self.commit()
        package = 'name = "meeting-transcriptions"\nversion = "3.0.0"\n'
        Path("Cargo.toml").write_text("[package]\n" + package)
        Path("Cargo.lock").write_text('[[package]]\nname = "other"\nversion = "1.0.0"\n[[package]]\n' + package)
        Path("packaging").mkdir()
        Path("packaging/Info.plist").write_bytes(plistlib.dumps({"CFBundleName": "App"}))

    def commit(self):
        version.git("commit", "--quiet", "--allow-empty", "-m", "Merge")

    def test_numeric_patch_and_new_series(self):
        self.assertEqual(version.plan(MAIN, "push"), "v3.0.0")
        version.git("tag", "v2.1.1")
        self.commit()
        self.assertEqual(version.plan(MAIN, "push"), "v3.0.0")
        for tag in ["v3.0.9", "v3.0.10", "v4.0.0-rc.1", "other"]:
            version.git("tag", tag)
        self.commit()
        self.assertEqual(version.plan(MAIN, "push"), "v3.0.11")
        version.stamp("v3.1.0")
        self.assertEqual(version.plan(MAIN, "push"), "v3.1.0")
        self.assertIn('version = "3.1.0"', Path("Cargo.lock").read_text())
        self.assertIn('version = "1.0.0"', Path("Cargo.lock").read_text())
        info = plistlib.loads(Path("packaging/Info.plist").read_bytes())
        self.assertEqual(info["CFBundleVersion"], "3.1.0")
        self.assertEqual(info["CFBundleShortVersionString"], "3.1.0")

    def test_retry_reuses_tag_and_stale_runs_skip(self):
        self.commit()
        version.git("tag", "-a", "v3.0.1", "-m", "Release")
        self.assertEqual(version.plan(MAIN, "push"), "v3.0.1")
        self.assertEqual(version.plan("refs/tags/v3.2.0", "push"), "v3.2.0")
        with self.assertRaises(ValueError):
            version.plan("refs/tags/v3.2.0-rc.1", "push")
        version.git("checkout", "--quiet", "--detach", "HEAD^")
        self.assertEqual(version.plan(MAIN, "push"), "")

    def test_publication_requires_matching_assets_and_commit(self):
        Path("dist").mkdir()
        files = ["MeetingTranscriptions-macos-arm64.zip", "MeetingTranscriptions-windows-x64.zip",
                 "MeetingTranscriptions-windows-x64-setup.exe"]
        for name in files:
            Path("dist", name).write_bytes(name.encode())
        sums = "".join(f"{sha256(name.encode()).hexdigest()}  {name}\n" for name in files)
        Path("dist/SHA256SUMS").write_text(sums)
        # Simulate the GitHub CLI. A published release must never be replaced.
        Path("gh").write_text("""#!/bin/sh
echo "$*" >> calls
if [ "$1 $2" = "release view" ]; then
    [ -n "$DRAFT" ] || exit 1
    echo "$DRAFT"
fi
""")
        Path("gh").chmod(0o755)
        commit = version.git("rev-parse", "HEAD")

        def publish(draft="", success=True):
            Path("calls").write_text("")
            env = dict(os.environ, PATH=f"{Path.cwd()}:{os.environ['PATH']}", DRAFT=draft,
                       GITHUB_REPOSITORY="example/app", GITHUB_SHA=version.git("rev-parse", "HEAD"),
                       RELEASE_TAG="v3.0.0")
            result = subprocess.run(["bash", PUBLISH], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
            return Path("calls").read_text()

        calls = publish()
        self.assertIn(f"ref=refs/tags/v3.0.0 -f sha={commit}", calls)
        self.assertIn("release create v3.0.0", calls)
        for name in [*files, "SHA256SUMS"]:
            self.assertIn(f"dist/{name}", calls)
        version.git("tag", "v3.0.0")
        self.assertEqual(len(publish("false").splitlines()), 1)
        self.assertIn("release edit v3.0.0", publish("true"))
        Path("dist", files[0]).write_bytes(b"corrupt")
        self.assertEqual(publish(success=False), "")
        Path("dist", files[0]).write_bytes(files[0].encode())
        self.commit()
        self.assertEqual(publish(success=False), "")
