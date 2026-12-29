"""Configuration for the standalone cat review dashboard."""
import os
from pathlib import Path

from . import local

# The checkout this file is in. Nothing here names a directory of one
# machine: what is only true of the host it runs on (where the photos are
# mounted, which interpreter can train) is read from dashboard/local.json,
# which git does not track -- see local.py.
DEFAULT_ROOT = str(Path(__file__).resolve().parents[2])

# Port 8611 is the cat dashboard. The street_dogs_mp dashboard uses 8050 —
# these must never collide; both may run at the same time on this host.
DEFAULT_PORT = 8611
DOGS_DASHBOARD_PORT = 8050

# The interpreter that can train. Deliberately NOT the one running this app:
# the dashboard environment has flask and pyarrow and no torch, and it should
# stay that way -- this process must never import ultralytics. Training runs
# as a detached job under the interpreter $CATDASH_TRAIN_PYTHON or the local
# settings file names; there is no default, because an absolute interpreter
# path is one machine's.

# Directories images may be served from. Anything outside these is refused.
#
# This is a real boundary -- it is what stops a queue file from pointing the
# server at arbitrary paths on disk -- so entries are added deliberately, one
# directory at a time, never a parent "just in case".
#
# The list is this deployment's, so it is not written here: it is the
# "image_roots" of the local settings file (local.py), plus anything in
# $CATDASH_IMAGE_ROOTS, plus the project root. Kept in a file rather than only
# in an environment variable because a queue that goes dark whenever someone
# forgets a prefix is worse than an explicit, reviewed entry: the 682 frames
# of the `other_animals_frames` queue answered 403 on every picture, and
# nothing said why, until their directory was listed.


def as_db_path(value, what="database path"):
    """A filesystem path, or a TypeError naming what was handed over instead.

    Both stores used to do ``str(db_path)``, which turns ANY object into its
    repr without complaint. ``Accounts(cfg)`` -- rather than
    ``Accounts(cfg.accounts_db)`` -- therefore opened a perfectly working
    SQLite database in the process's working directory called
    "<catreview.config.Config object at 0x7f...>", created its schema, and
    left the real accounts file untouched. No exception, no accounts, and the
    only symptom was a login that did not know anybody. Seven of those files
    were still sitting in dashboard/ when this was written, one per run.

    str and os.PathLike only, so that mistake is a TypeError at the call site
    rather than a database nobody meant to create. bytes are refused too:
    sqlite3 would accept them, but nothing here passes them and a mistyped
    bytes path is likelier than a deliberate one.
    """
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        raise TypeError(
            "%s must be a str or os.PathLike, not %s -- pass the path itself "
            "(cfg.db_path, cfg.accounts_db), not the Config object."
            % (what, type(value).__name__))
    if not value.strip():
        raise TypeError("%s is empty" % what)
    return value


class Config:
    def __init__(self, root=None, cache_dir=None, port=None, image_roots=None):
        self.root = Path(root or os.environ.get("CATDASH_ROOT", DEFAULT_ROOT)).resolve()
        self.data_dir = self.root / "data"
        self.queue_dir = self.data_dir / "candidates"
        self.labels_dir = self.data_dir / "labels"
        # Auth lives beside the annotation data, not inside it: password
        # hashes have no business in a database that is copied to make
        # backups and slices and whose schema is a shared interface.
        self.auth_dir = self.data_dir / "auth"
        self.accounts_db = self.auth_dir / "accounts.sqlite"
        self.session_key_path = self.auth_dir / "session.key"
        self.db_path = self.labels_dir / "labels.sqlite"
        self.journal_path = self.labels_dir / "label_journal.jsonl"
        self.export_dir = self.labels_dir / "exports"
        # Datasets built for the detector, training runs, and the job records
        # that drive both. models/ is where ultralytics writes a run; the
        # dashboard only ever reads it.
        self.detect_dir = self.data_dir / "detect"
        self.models_dir = self.root / "models"
        self.runs_dir = self.models_dir / "runs"
        # The cat detector sweep's store (tools/catsweep/catsweep.py): the dog
        # sweep's layout, written by the dog repo's sweep.py run against it.
        # The Sweep tab only ever reads it.
        self.sweep_dir = self.data_dir / "sweep"
        self.jobs_dir = self.data_dir / "jobs"
        self.train_python = (os.environ.get("CATDASH_TRAIN_PYTHON")
                             or local.string("train_python"))
        # ultralytics keeps its settings in ~/.config/Ultralytics/settings.json
        # and resolves a relative `data:` path against the datasets_dir it
        # finds there. On this box that key points at an unrelated project, so
        # a run started from here is given its own config directory and an
        # absolute dataset path, and never reads that file.
        self.train_config_dir = self.data_dir / "train" / "ultralytics"
        # Own asset cache. Deliberately NOT shared with any other dashboard.
        self.cache_dir = Path(
            cache_dir or os.environ.get("CATDASH_CACHE", str(self.root / "dashboard" / "cache"))
        ).resolve()
        self.port = int(port or os.environ.get("CATDASH_PORT", DEFAULT_PORT))
        roots = image_roots or os.environ.get("CATDASH_IMAGE_ROOTS", "")
        if isinstance(roots, str):
            roots = [r for r in roots.split(os.pathsep) if r]
        self.image_roots = tuple(
            Path(p).resolve() for p in (tuple(roots) + local.strings("image_roots")
                                        + (str(self.root),))
        )
        # Subtrees no picture may ever come from, whatever the roots say.
        #
        # The project root is an image root -- a queue may legitimately point at
        # frames anywhere under it -- and that alone made data/auth, which holds
        # the accounts database and the session signing key, an allowed
        # directory. `path_allowed` is the boundary the /img routes trust, so
        # the deny list is checked there and takes precedence: an operator who
        # adds a broad CATDASH_IMAGE_ROOTS cannot re-open these by accident.
        self.denied_roots = tuple(Path(p).resolve() for p in (
            self.auth_dir,                       # password hashes, session.key
            self.labels_dir,                     # labels.sqlite + journal + exports
            self.root / "dashboard",             # the source, and the render cache
            self.root / "logs",
            self.root / "models",
            self.data_dir / "jobs",              # job records and their logs
            self.data_dir / "train",             # the trainer's own config dir
            self.data_dir / "archive",           # retired runs and exports
        ))
        # Browsing view sizes.
        self.grid_thumb_px = 320      # contact-sheet tile
        self.crop_view_px = 640
        self.frame_view_px = 1600
        self.pano_view_px = 2400
        self.context_pad_frac = 3.0   # context window = box +/- 3x box size
        self.jpeg_quality = 86

    def ensure_dirs(self):
        # 0750, not the 0775 this box's umask produces: the queue files, the
        # annotation database, the exports and the rendered crops are all
        # derived from participant imagery, and none of them has a reader
        # outside the lab group.
        for d in (self.queue_dir, self.labels_dir, self.export_dir, self.cache_dir,
                  self.jobs_dir, self.train_config_dir):
            d.mkdir(parents=True, exist_ok=True)
            try:
                d.chmod(0o750)
            except OSError:
                pass
        self.auth_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.auth_dir.chmod(0o700)
        except OSError:
            pass

    # What /img may ever hand back. A picture route that will serve any
    # extension is a file-read primitive wearing an <img> tag.
    IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})

    def path_allowed(self, p):
        try:
            rp = Path(p).resolve()
        except OSError:
            return False
        if rp.suffix.lower() not in self.IMAGE_SUFFIXES:
            return False
        for bad in self.denied_roots:
            try:
                rp.relative_to(bad)
                return False             # deny wins over any allow below
            except ValueError:
                continue
        for root in self.image_roots:
            try:
                rp.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def as_dict(self):
        return {
            "root": str(self.root), "db_path": str(self.db_path),
            "runs_dir": str(self.runs_dir), "jobs_dir": str(self.jobs_dir),
            "sweep_dir": str(self.sweep_dir),
            "train_python": self.train_python,
            "queue_dir": str(self.queue_dir), "cache_dir": str(self.cache_dir),
            "export_dir": str(self.export_dir), "port": self.port,
            "accounts_db": str(self.accounts_db),
            "grid_thumb_px": self.grid_thumb_px,
        }
