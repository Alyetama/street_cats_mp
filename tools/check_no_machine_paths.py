#!/usr/bin/env python3
"""Fail if a file git would commit names something only true of one machine.

A home directory, a mounted drive, a private-network address, an absolute
interpreter path, or one of the names this deployment keeps for itself: none
of them belongs in a tracked file. They belong in dashboard/local.json, which
git ignores (see dashboard/catreview/local.py).

    python tools/check_no_machine_paths.py            # what git would commit now
    python tools/check_no_machine_paths.py --history  # every version ever committed

Run it before every push; --history before the first one, and after any
rewrite of history. Exit 0 clean, 1 with a file:line list. No network.

The scan is of what git would commit (tracked files, plus untracked ones that
are not ignored), read from the working tree, so a leak is caught before the
commit and not after. The vendored bundles under static/vendor/ are upstream's
text and are skipped, as are binary files.
"""
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SKIP_DIRS = ("dashboard/catreview/static/vendor/",)
SKIP_EXT = (".png", ".jpg", ".jpeg", ".ico", ".gif", ".webp", ".pt", ".engine",
            ".parquet", ".sqlite", ".npz", ".gz", ".zst", ".tar")

# Matched against source text, so they fire in comments and docs too: an
# example with a real home directory in it is as wrong as a constant.
PATTERNS = (
    ("home directory", re.compile(r"/home/[a-z_][a-z0-9_-]*/", re.I)),
    ("mounted drive", re.compile(r"/(?:media|Volumes)/[a-z_][a-z0-9_-]*/", re.I)),
    # 100.64/10, the carrier-grade NAT range private overlay networks hand
    # out: matched on shape alone, it never looks like a version number
    ("overlay-network address",
     re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    # a private address is flagged only where it is used as a host: a bare
    # dotted quad is far more often a version
    ("private address used as a host",
     re.compile(r"(?:://|\bhost[= ]|--host[= ])\s*"
                r"(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b",
                re.I)),
    ("absolute interpreter path", re.compile(r"/(?:mini|ana)(?:forge|conda)\d*/envs/")),
)

# A line that describes a pattern rather than being one says so.
ALLOW = re.compile(r"<user>|<path-to|<public-host>|path-check: allow")


def local_names():
    """The deployment's own names (its site, its service account), from the
    local settings file when this machine has one. They are whole words, so
    a longer word that merely starts with one is not a hit."""
    try:
        with open(os.environ.get("CATDASH_LOCAL")
                  or os.path.join(REPO, "dashboard", "local.json"), encoding="utf-8") as fh:
            got = json.load(fh).get("reserved_usernames") or []
    except (OSError, ValueError, AttributeError):
        return ()
    names = [re.escape(n.strip()) for n in got if isinstance(n, str) and len(n.strip()) >= 3]
    if not names:
        return ()
    return (("a name of this deployment",
             re.compile(r"(?<![A-Za-z0-9])(?:%s)(?![A-Za-z0-9])" % "|".join(names), re.I)),)


def git(*args):
    return subprocess.run(("git", "-C", REPO) + args, check=True,
                          stdout=subprocess.PIPE).stdout


def skipped(path):
    return path.startswith(SKIP_DIRS) or path.lower().endswith(SKIP_EXT)


def scan(text, where, patterns, hits):
    for n, line in enumerate(text.splitlines(), 1):
        if ALLOW.search(line):
            continue
        for name, rx in patterns:
            m = rx.search(line)
            if m:
                hits.append("%s:%d: %s: %s" % (where, n, name, m.group(0)))


def working_tree(patterns):
    hits, n = [], 0
    out = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for path in sorted(set(p for p in out.decode().split("\0") if p)):
        if skipped(path):
            continue
        try:
            with open(os.path.join(REPO, path), "rb") as fh:
                raw = fh.read()
        except OSError:
            continue                      # deleted in the working tree
        if b"\0" in raw[:8192]:
            continue
        n += 1
        scan(raw.decode("utf-8", "replace"), path, patterns, hits)
    return hits, "%d files git would commit" % n


def history(patterns):
    """Every blob reachable from any branch or tag, each once, and every
    commit message."""
    hits, seen = [], {}
    for line in git("rev-list", "--objects", "--all").decode().splitlines():
        sha, _, path = line.partition(" ")
        if path and sha not in seen and not skipped(path):
            seen[sha] = path
    n = 0
    for sha, path in seen.items():
        if git("cat-file", "-t", sha).strip() != b"blob":
            continue
        raw = git("cat-file", "blob", sha)
        if b"\0" in raw[:8192]:
            continue
        n += 1
        scan(raw.decode("utf-8", "replace"), "%s@%s" % (path, sha[:8]), patterns, hits)
    commits = git("log", "--all", "--format=%H").decode().split()
    trailer = (("a trailer or session link in a commit message",
                re.compile(r"^(?:co-authored-by|claude-session):|claude\.ai/", re.I)),)
    for c in commits:
        scan(git("log", "-1", "--format=%B", c).decode("utf-8", "replace"),
             "commit %s" % c[:8], patterns + trailer, hits)
        who = git("log", "-1", "--format=%ae %ce", c).decode().split()
        for mail in who:
            if not mail.endswith("@users.noreply.github.com"):
                hits.append("commit %s: an address that is not a noreply one: %s" % (c[:8], mail))
    return hits, "%d file versions and %d commit messages" % (n, len(commits))


def main():
    patterns = PATTERNS + local_names()
    hits, what = history(patterns) if "--history" in sys.argv[1:] else working_tree(patterns)
    if hits:
        print("\n".join(hits))
        print("\nFAIL: %d line(s) name this machine, in %s" % (len(hits), what))
        return 1
    print("clean: %s, %d patterns" % (what, len(patterns)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
