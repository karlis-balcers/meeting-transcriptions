"""Plan a release from stable Git tags, then stamp only the CI build checkout."""

import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys


STABLE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
PACKAGE = re.compile(r'(^name = "meeting-transcriptions"\nversion = ")([^"]+)(")', re.M)


def number(tag):
    match = STABLE.fullmatch(tag)
    if not match:
        raise ValueError(f"Expected a stable vMAJOR.MINOR.PATCH tag, got {tag!r}")
    return tuple(map(int, match.groups()))


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def plan(ref, event):
    base = "v" + PACKAGE.search(Path("Cargo.toml").read_text()).group(2)
    number(base)
    if ref.startswith("refs/tags/"):
        tag = ref[len("refs/tags/"):]
        number(tag)
        return tag

    tags = [t for t in git("tag", "--list", "v*").splitlines() if STABLE.fullmatch(t)]
    if not tags:
        return base
    latest = max(tags, key=number)
    if event == "push" and ref == "refs/heads/main":
        # Reuse a tag left by a failed upload. Never publish an older run
        # on top of a release made from a descendant of that commit.
        if git("rev-parse", f"refs/tags/{latest}^{{commit}}") == git("rev-parse", "HEAD"):
            return latest
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", "HEAD", f"refs/tags/{latest}"])
        if ancestor.returncode == 0:
            return ""
        if ancestor.returncode != 1:
            ancestor.check_returncode()
    if number(base) > number(latest):
        return base
    major, minor, patch = number(latest)
    return f"v{major}.{minor}.{patch + 1}"


def stamp(tag):
    number(tag)
    version = tag[1:]
    for path in (Path("Cargo.toml"), Path("Cargo.lock")):
        data, count = PACKAGE.subn(lambda m: m[1] + version + m[3], path.read_text())
        if count != 1:
            raise ValueError(f"Expected exactly one app version in {path}")
        path.write_text(data)
    path = Path("packaging/Info.plist")
    info = plistlib.loads(path.read_bytes())
    info["CFBundleShortVersionString"] = info["CFBundleVersion"] = version
    path.write_bytes(plistlib.dumps(info))


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        print(plan(os.environ["GITHUB_REF"], os.environ["GITHUB_EVENT_NAME"]))
    elif len(sys.argv) == 3 and sys.argv[1] == "stamp":
        stamp(sys.argv[2])
    else:
        sys.exit("Usage: version.py plan | stamp vMAJOR.MINOR.PATCH")
