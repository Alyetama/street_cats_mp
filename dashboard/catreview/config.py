"""Configuration for the standalone cat review dashboard."""
import os
from pathlib import Path

DEFAULT_ROOT = "<path-to-repo>"

# Port 8611 is the cat dashboard. The street_dogs_mp dashboard uses 8050 —
# these must never collide; both may run at the same time on this host.
DEFAULT_PORT = 8611
DOGS_DASHBOARD_PORT = 8050

# Directories images may be served from. Anything outside these is refused.
#
# This is a real boundary -- it is what stops a queue file from pointing the
# server at arbitrary paths on disk -- so entries are added deliberately, one
# directory at a time, never a parent "just in case".
#
# other_animals: the 682 frames of the `other_animals_frames` queue live here
# rather than on the four image drives. Until this entry existed the whole
# queue answered 403 on every picture and nothing said why. Kept as a default
# rather than an environment variable because a queue that goes dark whenever
# someone forgets a prefix is worse than an explicit, reviewed entry.
DEFAULT_IMAGE_ROOTS = (
    "<path-to-home>/capybara/street_dogs_mp_capybara/grid_runs",
    "<path-to-home>/dogs_detection/other_animals",
    "<path-to-drives>/bobcat/street_dogs/mp/grid_runs",
    "<path-to-drives>/jackal/street_dogs_mp_jackal/grid_runs",
    "<path-to-drives>/lynx/street_dogs_mp_lynx/grid_runs",
)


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
        # Own asset cache. Deliberately NOT shared with any other dashboard.
        self.cache_dir = Path(
            cache_dir or os.environ.get("CATDASH_CACHE", str(self.root / "dashboard" / "cache"))
        ).resolve()
        self.port = int(port or os.environ.get("CATDASH_PORT", DEFAULT_PORT))
        roots = image_roots or os.environ.get("CATDASH_IMAGE_ROOTS", "")
        if isinstance(roots, str):
            roots = [r for r in roots.split(os.pathsep) if r]
        self.image_roots = tuple(
            Path(p).resolve() for p in (tuple(roots) + DEFAULT_IMAGE_ROOTS + (str(self.root),))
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
        for d in (self.queue_dir, self.labels_dir, self.export_dir, self.cache_dir):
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
            "queue_dir": str(self.queue_dir), "cache_dir": str(self.cache_dir),
            "export_dir": str(self.export_dir), "port": self.port,
            "accounts_db": str(self.accounts_db),
            "grid_thumb_px": self.grid_thumb_px,
        }
