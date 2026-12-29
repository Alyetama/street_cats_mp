"""What is only true of one machine, read from a file git does not track.

Where the photos are mounted, which interpreter can train, which names this
deployment keeps for itself: none of that belongs in a tracked file, where it
names somebody's account and drives to everyone who can read the repository.
It lives in ``dashboard/local.json`` (or the file ``$CATDASH_LOCAL`` names),
beside ``local.example.json``, which shows the keys:

    image_roots          directories pictures may be served from
    train_python         the interpreter that can train (never this one)
    reserved_usernames   names nobody may register, besides the built-in ones
    dogs_repo            the dog project's checkout, for the selftest's
                         "nothing was written there" check

A missing file is an empty one: a fresh checkout runs, and serves pictures
only from its own project root. A file that is there and cannot be read is an
error, not an empty one -- quietly dropping the image roots turns every
picture into a 403 and says nothing about why.
"""
import json
import os
from pathlib import Path

ENV_LOCAL = "CATDASH_LOCAL"
DEFAULT_LOCAL = Path(__file__).resolve().parents[1] / "local.json"


def path():
    return Path(os.environ.get(ENV_LOCAL) or DEFAULT_LOCAL)


def load():
    """The file's object, or {} when there is no file."""
    p = path()
    try:
        with open(p, encoding="utf-8") as fh:
            got = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise RuntimeError("cannot read the local settings file %s: %s" % (p, e))
    if not isinstance(got, dict):
        raise RuntimeError("the local settings file %s must hold one JSON object" % p)
    return got


def strings(key):
    """A key's list of non-empty strings; () when it is absent."""
    got = load().get(key) or ()
    if isinstance(got, str):
        got = (got,)
    return tuple(str(x) for x in got if isinstance(x, str) and x.strip())


def string(key):
    got = load().get(key)
    return got.strip() if isinstance(got, str) else ""
