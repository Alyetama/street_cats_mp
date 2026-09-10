"""Accounts for the cat review dashboard: users, invites, login throttling.

Its own SQLite file, not `labels.sqlite`. Password hashes have no business in
the annotation database: that file is the study's data, it is copied to make
backups and slices, and its schema is an interface shared with the mining
track. Auth lives beside it and moves separately.

THE FILE IS 0600 AND SO ARE ITS SIBLINGS. sqlite writes -wal and -shm next to
the database, drops them on last close and recreates them on the next write,
so their mode is not something set once -- `connect()` re-asserts it every
time. This box's umask is 002, and a group-readable file of password hashes is
an offline cracking target sitting in a directory that gets rsynced.

Password hashes are scrypt with a per-row salt and their parameters written
next to the digest, in the same self-describing encoding the street_dogs_mp
dashboard uses:

    scrypt$n=32768,p=1,r=8$<salt b64url>$<digest b64url>

Self-describing so the cost can be raised later without invalidating anyone's
login -- `needs_rehash()` upgrades a weak old hash the next time its owner
signs in. Sharing the encoding is also what lets an existing account be seeded
here from its hash alone, with no plaintext password in the middle.

An invite is stored as the SHA-256 of its token; the token itself is returned
exactly once, by `create_invite`, and is then gone. A copy of this database is
not a set of working invite links.

Nothing here is imported from the street_dogs_mp repository, and nothing is
ever written into it.
"""
import base64
import binascii
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time

SCHEMA_VERSION = 1

ROLES = ("owner", "admin", "member")
RANK = {"owner": 2, "admin": 1, "member": 0}

# The surfaces a delegated target can be set against. They are the review
# pages, because "do 500" only means something if it says 500 of what.
SURFACES = ("any", "crop", "grid", "frames")
SURFACE_LABEL = {"any": "any review", "crop": "crop review",
                 "grid": "grid triage", "frames": "frame boxes"}
TARGET_MAX = 1_000_000

# scrypt at 32 MiB. maxmem MUST be passed: OpenSSL defaults it to 32MB, which
# n=2**15,r=8 exceeds by a few hundred kilobytes, and the call then raises
# "memory limit exceeded" rather than quietly using less.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 1 << 15, 8, 1
SCRYPT_MAXMEM = 96 * 1024 * 1024
PBKDF2_ROUNDS = 600_000          # only where the build has no scrypt
SALT_BYTES, DK_BYTES = 16, 32
TOKEN_BYTES = 32                 # 256 bits of CSPRNG

# A username is also an `annotator` value written into every label, so the
# character set is deliberately narrow: it ends up in filenames, parquet
# columns and CSV exports.
USERNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,30}[A-Za-z0-9])?$")
# Names a stranger would read as staff, plus the values the label vocabulary
# and the filters already use. An "owner" in the members list who is not the
# owner is the same trick as an "admin" who is not an admin.
RESERVED = frozenset({
    "all", "none", "anon", "unknown", "null", "me", "nobody", "everyone",
    "admin", "admins", "administrator", "root", "staff", "support",
    "moderator", "mod", "system", "security", "help", "official",
    "owner", "owners", "dashboard", "catreview", "streetcats", "<user>",
})

PASSWORD_MIN = 10
COMMON_PASSWORDS = frozenset("""
password password1 password123 12345678 123456789 1234567890 qwertyuiop
letmein00 iloveyou1 welcome123 admin1234 dashboard changeme1 sunshine1
football1 baseball1 trustno1! monkey1234 dragon1234 passw0rd! qwerty1234
""".split())

# How stale "last seen" may get before a request writes it again. Every
# request resolves a session and so already holds the row; the read is free
# and only the UPDATE costs anything. A write per image request would be a
# write per thumbnail on a sheet of sixty.
SEEN_THROTTLE = 120

INVITE_TTL_DEFAULT = 48 * 3600
INVITE_TTL_MIN, INVITE_TTL_MAX = 300, 30 * 24 * 3600

# Failed-login backoff, per source. Free attempts first, then a doubling lock.
THROTTLE_FREE = 5
THROTTLE_BASE = 5
THROTTLE_MAX = 900
THROTTLE_WINDOW = 3600
THROTTLE_MAX_ROWS = 4096


class AccountError(ValueError):
    """Something the caller can show a person verbatim."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version    INTEGER PRIMARY KEY,
    applied_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL,
    username_norm TEXT    NOT NULL UNIQUE,
    pw_hash       TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'member'
                          CHECK (role IN ('owner','admin','member')),
    active        INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0,1)),
    created_at    INTEGER NOT NULL,
    last_login_at INTEGER,
    -- when they were last HERE, which is not when they last typed a password:
    -- a session lasts a week and an invited account never verifies one at all
    last_seen_at  INTEGER,
    -- bumped to log every existing session out (password change, disable)
    session_epoch INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS invites (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash TEXT    NOT NULL UNIQUE,
    created_by INTEGER NOT NULL REFERENCES users(id),
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    used_at    INTEGER,
    used_by    INTEGER REFERENCES users(id),
    revoked_at INTEGER,
    role       TEXT    NOT NULL DEFAULT 'member'
                       CHECK (role IN ('owner','admin','member')),
    note       TEXT
);
CREATE TABLE IF NOT EXISTS assignments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES users(id),
    surface      TEXT    NOT NULL
                         CHECK (surface IN ('any','crop','grid','frames')),
    target       INTEGER NOT NULL CHECK (target > 0),
    -- progress is counted from here, so raising somebody's target does not
    -- retroactively credit work they did last month
    start_at     INTEGER NOT NULL,
    created_at   INTEGER NOT NULL,
    created_by   INTEGER NOT NULL REFERENCES users(id),
    due_at       INTEGER,
    note         TEXT    NOT NULL DEFAULT '',
    done_at      INTEGER,
    cancelled_at INTEGER
);
-- One open delegation per person per surface, enforced by the database. Two
-- admins both passing a read-then-write check is exactly the hole a partial
-- unique index does not have.
CREATE UNIQUE INDEX IF NOT EXISTS assignments_one_open
    ON assignments(user_id, surface)
    WHERE done_at IS NULL AND cancelled_at IS NULL;
CREATE INDEX IF NOT EXISTS assignments_user ON assignments(user_id);

CREATE TABLE IF NOT EXISTS throttle (
    source       TEXT    PRIMARY KEY,
    fails        INTEGER NOT NULL DEFAULT 0,
    first_at     INTEGER NOT NULL,
    last_at      INTEGER NOT NULL,
    locked_until INTEGER NOT NULL DEFAULT 0
);
"""


# ── encoding ──────────────────────────────────────────────────────────────
def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text):
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


# ── password hashing ──────────────────────────────────────────────────────
def _scrypt_available():
    """True where OpenSSL was built with scrypt. Some minimal builds are not."""
    try:
        hashlib.scrypt(b"x", salt=b"y", n=2, r=1, p=1, dklen=1, maxmem=1 << 20)
        return True
    except (ValueError, AttributeError):
        return False


def _derive(algo, params, password, salt):
    pw = (password or "").encode("utf-8")
    if algo == "scrypt":
        return hashlib.scrypt(pw, salt=salt, n=int(params["n"]), r=int(params["r"]),
                              p=int(params["p"]), dklen=DK_BYTES, maxmem=SCRYPT_MAXMEM)
    if algo == "pbkdf2_sha256":
        return hashlib.pbkdf2_hmac("sha256", pw, salt, int(params["i"]), dklen=DK_BYTES)
    raise ValueError("unknown algorithm %r" % (algo,))


def current_params():
    if _scrypt_available():
        return "scrypt", {"n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P}
    return "pbkdf2_sha256", {"i": PBKDF2_ROUNDS}


def _encode(algo, params, salt, digest):
    body = ",".join("%s=%d" % (k, params[k]) for k in sorted(params))
    return "$".join((algo, body, _b64(salt), _b64(digest)))


def parse_hash(encoded):
    """(algo, params, salt, digest). Raises on anything malformed."""
    parts = (encoded or "").split("$")
    if len(parts) != 4:
        raise ValueError("malformed password hash")
    algo, body, salt_b64, dk_b64 = parts
    if algo not in ("scrypt", "pbkdf2_sha256"):
        raise ValueError("unknown algorithm %r" % (algo,))
    params = {}
    for piece in body.split(","):
        k, _, v = piece.partition("=")
        params[k] = int(v)               # ValueError on junk, which is the point
    return algo, params, _unb64(salt_b64), _unb64(dk_b64)


def hash_password(password):
    """Encode a password. A fresh random salt every time, no exceptions.

    A shared or derived salt means two people who chose the same password get
    the same digest, which turns "did anyone here use hunter2" into a lookup.
    """
    algo, params = current_params()
    salt = secrets.token_bytes(SALT_BYTES)
    return _encode(algo, params, salt, _derive(algo, params, password, salt))


def verify_hash(encoded, password):
    """Does this password produce this hash? Constant-time in the comparison.

    A hash that will not parse still costs a full derivation before returning
    False, so a row whose hash got truncated cannot be told apart from a wrong
    password by how long the answer took.
    """
    try:
        algo, params, salt, want = parse_hash(encoded)
    except (ValueError, TypeError, binascii.Error):
        algo, params = current_params()
        _derive(algo, params, password or "", b"\x00" * SALT_BYTES)
        return False
    try:
        got = _derive(algo, params, password or "", salt)
    except (ValueError, OverflowError, MemoryError):
        return False                     # parameters this build cannot honour
    return hmac.compare_digest(got, want)


def needs_rehash(encoded):
    try:
        algo, params, salt, _ = parse_hash(encoded)
    except (ValueError, TypeError, binascii.Error):
        return True                      # unreadable counts as stale, not fine
    want_algo, want_params = current_params()
    return (algo != want_algo or params != want_params or len(salt) < SALT_BYTES)


_DUMMY = {"hash": None}


def _dummy_hash():
    """A hash of a password nobody knows, for logins with no user behind them.

    Answering an unknown username without deriving anything makes "does this
    account exist" a stopwatch question.
    """
    if _DUMMY["hash"] is None:
        _DUMMY["hash"] = hash_password(_b64(secrets.token_bytes(32)))
    return _DUMMY["hash"]


# ── names and passwords ───────────────────────────────────────────────────
def normalise_username(name):
    return (name or "").strip().casefold()


def check_username(name):
    n = (name or "").strip()
    if not n:
        raise AccountError("Pick a username.")
    if len(n) > 32:
        raise AccountError("That username is longer than 32 characters.")
    if not USERNAME_RE.match(n):
        raise AccountError(
            "A username may use letters, digits, dot, dash and underscore, and "
            "has to start and end with a letter or digit.")
    if normalise_username(n) in RESERVED:
        raise AccountError("That username is reserved. Pick another.")
    return n


def check_password(password, username=None):
    pw = password or ""
    if len(pw) < PASSWORD_MIN:
        raise AccountError("Use at least %d characters." % PASSWORD_MIN)
    if len(pw) > 1024:
        raise AccountError("That password is longer than 1024 characters.")
    low = pw.casefold()
    if low in COMMON_PASSWORDS:
        raise AccountError("That is one of the first passwords anybody tries.")
    if username and normalise_username(username) and normalise_username(username) in low:
        raise AccountError("Do not put your username in your password.")
    if len(set(pw)) < 5:
        raise AccountError("That password repeats too few different characters.")
    return pw


# ── the store ─────────────────────────────────────────────────────────────
def _secure(path):
    """0600 on the database and every sibling sqlite may have recreated."""
    for suffix in ("", "-wal", "-shm"):
        p = str(path) + suffix
        try:
            if os.path.exists(p):
                os.chmod(p, 0o600)
        except OSError:
            pass


class Accounts:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        d = os.path.dirname(self.db_path)
        if d:
            os.makedirs(d, exist_ok=True)
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
        self._local = threading.local()
        self._lock = threading.Lock()
        self._init_schema()

    # -- connection --------------------------------------------------------
    def conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            # 0600 before anything is written into it, not after
            fresh = not os.path.exists(self.db_path)
            if fresh:
                fd = os.open(self.db_path, os.O_CREAT | os.O_RDWR, 0o600)
                os.close(fd)
            c = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA busy_timeout=15000")
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=FULL")
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
        _secure(self.db_path)
        return c

    def close_local(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            return False
        try:
            c.close()
        except sqlite3.Error:
            pass
        self._local.conn = None
        return True

    def _init_schema(self):
        c = self.conn()
        with self._lock:
            c.executescript(SCHEMA)
            row = c.execute("SELECT MAX(version) v FROM schema_version").fetchone()
            if row is None or row["v"] is None:
                c.execute("INSERT INTO schema_version(version, applied_at) VALUES(?,?)",
                          (SCHEMA_VERSION, int(time.time())))
        _secure(self.db_path)

    # -- reads -------------------------------------------------------------
    def by_id(self, uid):
        r = self.conn().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        return dict(r) if r else None

    def by_name(self, name):
        r = self.conn().execute("SELECT * FROM users WHERE username_norm=?",
                                (normalise_username(name),)).fetchone()
        return dict(r) if r else None

    def list_users(self):
        return [dict(r) for r in self.conn().execute(
            "SELECT * FROM users ORDER BY (role='owner') DESC, (role='admin') DESC, "
            "username_norm")]

    def count(self):
        return self.conn().execute("SELECT COUNT(*) n FROM users").fetchone()["n"]

    def n_admins(self):
        return self.conn().execute(
            "SELECT COUNT(*) n FROM users WHERE active=1 AND role IN ('owner','admin')"
        ).fetchone()["n"]

    # -- writes ------------------------------------------------------------
    def create_user(self, username, password=None, role="member", pw_hash=None,
                    active=True, now=None):
        """Add an account.

        `pw_hash` seeds an account from an existing hash instead of a password,
        which is how the administrator of another dashboard is given the same
        login here without a plaintext password existing anywhere in between.
        """
        if role not in ROLES:
            raise AccountError("Unknown role %r." % (role,))
        name = check_username(username)
        if pw_hash is None:
            check_password(password, name)
            pw_hash = hash_password(password)
        else:
            parse_hash(pw_hash)          # refuse to store something unverifiable
        now = int(time.time() if now is None else now)
        c = self.conn()
        with self._lock:
            if self.by_name(name):
                raise AccountError("That username is taken.")
            try:
                cur = c.execute(
                    "INSERT INTO users(username, username_norm, pw_hash, role, active, "
                    "created_at, session_epoch) VALUES(?,?,?,?,?,?,1)",
                    (name, normalise_username(name), pw_hash, role,
                     1 if active else 0, now))
            except sqlite3.IntegrityError:
                raise AccountError("That username is taken.")
        _secure(self.db_path)
        return self.by_id(cur.lastrowid)

    def verify_password(self, username, password):
        """The account, or None. Costs a derivation either way."""
        user = self.by_name(username)
        if user is None:
            verify_hash(_dummy_hash(), password)   # same cost as a real miss
            return None
        if not verify_hash(user["pw_hash"], password):
            return None
        if not user["active"]:
            return None
        if needs_rehash(user["pw_hash"]):
            self.set_password(user["id"], password, bump_epoch=False)
            user = self.by_id(user["id"])
        return user

    def set_password(self, uid, password, bump_epoch=True, now=None):
        user = self.by_id(uid)
        if not user:
            raise AccountError("No such account.")
        check_password(password, user["username"])
        now = int(time.time() if now is None else now)
        with self._lock:
            self.conn().execute(
                "UPDATE users SET pw_hash=?, session_epoch=session_epoch+? WHERE id=?",
                (hash_password(password), 1 if bump_epoch else 0, uid))
        _secure(self.db_path)
        return self.by_id(uid)

    def _n_admins_locked(self, c, exclude=None):
        """Admin-rank accounts still standing. Read inside the caller's
        transaction: read-then-write outside one is a race two admins acting
        at the same moment walk straight through."""
        sql = "SELECT COUNT(*) n FROM users WHERE active=1 AND role IN ('owner','admin')"
        a = []
        if exclude is not None:
            sql += " AND id<>?"; a.append(exclude)
        return c.execute(sql, a).fetchone()["n"]

    def set_role(self, uid, role, actor_role=None):
        """Change an account's role.

        `actor_role` is the role of whoever is asking. Granting `owner` is
        reserved to an owner: without that check any admin could name itself
        owner and then demote, disable or delete the real one -- the single
        invariant that separates the two tiers.
        """
        if role not in ROLES:
            raise AccountError("Unknown role %r." % (role,))
        if role == "owner" and actor_role != "owner":
            raise AccountError("Only the owner can hand out the owner role.")
        with self._lock:
            c = self.conn()
            c.execute("BEGIN IMMEDIATE")
            try:
                r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
                if not r:
                    raise AccountError("No such account.")
                if r["role"] == "owner" and actor_role != "owner":
                    raise AccountError("Only the owner can change the owner account.")
                if (r["role"] in ("owner", "admin") and role == "member"
                        and self._n_admins_locked(c, exclude=uid) < 1):
                    raise AccountError(
                        "This is the last administrator; promote someone first.")
                c.execute("UPDATE users SET role=? WHERE id=?", (role, uid))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return self.by_id(uid)

    def set_active(self, uid, active):
        with self._lock:
            c = self.conn()
            c.execute("BEGIN IMMEDIATE")
            try:
                r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
                if not r:
                    raise AccountError("No such account.")
                if (not active and r["role"] in ("owner", "admin")
                        and self._n_admins_locked(c, exclude=uid) < 1):
                    raise AccountError(
                        "This is the last administrator; promote someone first.")
                # disabling ends every session that account is holding
                c.execute(
                    "UPDATE users SET active=?, session_epoch=session_epoch+1 WHERE id=?",
                    (1 if active else 0, uid))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return self.by_id(uid)

    def bump_session_epoch(self, uid):
        with self._lock:
            self.conn().execute(
                "UPDATE users SET session_epoch=session_epoch+1 WHERE id=?", (uid,))
        return self.by_id(uid)

    def touch_seen(self, uid, now=None):
        """Record presence, at most once every SEEN_THROTTLE seconds."""
        now = int(time.time() if now is None else now)
        u = self.by_id(uid)
        if not u:
            return
        if u["last_seen_at"] and now - u["last_seen_at"] < SEEN_THROTTLE:
            return
        with self._lock:
            self.conn().execute("UPDATE users SET last_seen_at=? WHERE id=?", (now, uid))

    def note_login(self, uid, now=None):
        now = int(time.time() if now is None else now)
        with self._lock:
            self.conn().execute(
                "UPDATE users SET last_login_at=?, last_seen_at=? WHERE id=?",
                (now, now, uid))

    def delete_user(self, uid):
        user = self.by_id(uid)
        if not user:
            raise AccountError("No such account.")
        if user["role"] == "owner":
            raise AccountError("The owner account cannot be deleted.")
        if user["role"] == "admin" and self.n_admins() <= 1:
            raise AccountError("This is the last administrator; promote someone first.")
        with self._lock:
            c = self.conn()
            c.execute("BEGIN IMMEDIATE")
            try:
                # re-read inside the transaction: the guards above are advice
                # until they are checked against the state actually being written
                r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
                if not r:
                    raise AccountError("No such account.")
                if r["role"] == "owner":
                    raise AccountError("The owner account cannot be deleted.")
                if (r["role"] == "admin"
                        and self._n_admins_locked(c, exclude=uid) < 1):
                    raise AccountError(
                        "This is the last administrator; promote someone first.")
                # Invites and delegations this person issued outlive them; the
                # reference to them does not. created_by is NOT NULL and a
                # foreign key, so an heir has to exist -- prefer an owner, then
                # any other admin, then anybody; with nobody left the rows go.
                heir = c.execute(
                    "SELECT id FROM users WHERE id<>? "
                    "ORDER BY (role='owner') DESC, (role='admin') DESC, id ASC LIMIT 1",
                    (uid,)).fetchone()
                if heir is None:
                    c.execute("DELETE FROM invites WHERE created_by=?", (uid,))
                    c.execute("DELETE FROM assignments WHERE created_by=?", (uid,))
                else:
                    c.execute("UPDATE invites SET created_by=? WHERE created_by=?",
                              (heir["id"], uid))
                    c.execute("UPDATE assignments SET created_by=? WHERE created_by=?",
                              (heir["id"], uid))
                c.execute("UPDATE invites SET used_by=NULL WHERE used_by=?", (uid,))
                # their own targets go with them: a target nobody can sign in
                # to work on reads as unmet for ever
                c.execute("DELETE FROM assignments WHERE user_id=?", (uid,))
                c.execute("DELETE FROM users WHERE id=?", (uid,))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return user

    # -- delegation --------------------------------------------------------
    @staticmethod
    def assignment_state(row, now=None):
        now = int(time.time() if now is None else now)
        if row.get("cancelled_at"):
            return "cancelled"
        if row.get("done_at"):
            return "done"
        if row.get("due_at") and int(row["due_at"]) <= now:
            return "overdue"
        return "open"

    def create_assignment(self, user_id, target, surface="any", created_by=None,
                          due_at=None, note="", now=None):
        """Hand somebody a number of annotations to reach."""
        if surface not in SURFACES:
            raise AccountError("Unknown surface %r." % (surface,))
        try:
            target = int(target)
        except (TypeError, ValueError):
            raise AccountError("A target has to be a whole number.")
        if not (0 < target <= TARGET_MAX):
            raise AccountError("A target has to be between 1 and %d." % TARGET_MAX)
        now = int(time.time() if now is None else now)
        if due_at is not None:
            try:
                due_at = int(due_at)
            except (TypeError, ValueError):
                raise AccountError("That is not a date.")
            if due_at <= now:
                raise AccountError("That due date has already passed.")
        user = self.by_id(user_id)
        if not user:
            raise AccountError("No such account.")
        if not user["active"]:
            raise AccountError(
                "That account is disabled; a target nobody can sign in to work "
                "on would read as unmet for ever.")
        with self._lock:
            try:
                cur = self.conn().execute(
                    "INSERT INTO assignments(user_id, surface, target, start_at, "
                    "created_at, created_by, due_at, note) VALUES(?,?,?,?,?,?,?,?)",
                    (user_id, surface, target, now, now, created_by, due_at,
                     (note or "").strip()[:200]))
            except sqlite3.IntegrityError:
                raise AccountError(
                    "%s already has an open target on %s. Cancel it first."
                    % (user["username"], SURFACE_LABEL[surface]))
        _secure(self.db_path)
        return self.get_assignment(cur.lastrowid)

    def get_assignment(self, assignment_id):
        r = self.conn().execute(
            "SELECT a.*, u.username AS username, c.username AS created_by_name "
            "FROM assignments a JOIN users u ON u.id = a.user_id "
            "LEFT JOIN users c ON c.id = a.created_by WHERE a.id=?",
            (assignment_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["state"] = self.assignment_state(d)
        return d

    def list_assignments(self, user_id=None, open_only=False, now=None):
        w, a = [], []
        if user_id is not None:
            w.append("a.user_id=?"); a.append(user_id)
        if open_only:
            w.append("a.done_at IS NULL AND a.cancelled_at IS NULL")
        sql = ("SELECT a.*, u.username AS username, c.username AS created_by_name "
               "FROM assignments a JOIN users u ON u.id = a.user_id "
               "LEFT JOIN users c ON c.id = a.created_by")
        if w:
            sql += " WHERE " + " AND ".join(w)
        sql += " ORDER BY (a.done_at IS NULL AND a.cancelled_at IS NULL) DESC, a.created_at DESC"
        out = []
        for r in self.conn().execute(sql, a):
            d = dict(r)
            d["state"] = self.assignment_state(d, now)
            out.append(d)
        return out

    def cancel_assignment(self, assignment_id, now=None):
        now = int(time.time() if now is None else now)
        with self._lock:
            self.conn().execute(
                "UPDATE assignments SET cancelled_at=? WHERE id=? AND done_at IS NULL "
                "AND cancelled_at IS NULL", (now, assignment_id))
        return self.get_assignment(assignment_id)

    def complete_assignment(self, assignment_id, now=None):
        now = int(time.time() if now is None else now)
        with self._lock:
            self.conn().execute(
                "UPDATE assignments SET done_at=? WHERE id=? AND done_at IS NULL "
                "AND cancelled_at IS NULL", (now, assignment_id))
        return self.get_assignment(assignment_id)

    # -- invites -----------------------------------------------------------
    @staticmethod
    def _token_hash(token):
        return hashlib.sha256((token or "").encode("utf-8")).hexdigest()

    def create_invite(self, created_by, role="member", ttl=None, note=None, now=None,
                      actor_role=None):
        """(token, row). The token is returned once and is not stored.

        An invitation cannot carry a role its creator could not grant directly,
        or minting one becomes a second way round `set_role`.
        """
        if role not in ROLES:
            raise AccountError("Unknown role %r." % (role,))
        if role == "owner" and actor_role != "owner":
            raise AccountError("Only the owner can invite another owner.")
        ttl = int(INVITE_TTL_DEFAULT if ttl is None else ttl)
        if not (INVITE_TTL_MIN <= ttl <= INVITE_TTL_MAX):
            raise AccountError("An invite may last between 5 minutes and 30 days.")
        now = int(time.time() if now is None else now)
        token = _b64(secrets.token_bytes(TOKEN_BYTES))
        with self._lock:
            cur = self.conn().execute(
                "INSERT INTO invites(token_hash, created_by, created_at, expires_at, "
                "role, note) VALUES(?,?,?,?,?,?)",
                (self._token_hash(token), created_by, now, now + ttl, role,
                 (note or "").strip()[:200] or None))
        _secure(self.db_path)
        row = self.conn().execute("SELECT * FROM invites WHERE id=?",
                                  (cur.lastrowid,)).fetchone()
        return token, dict(row)

    def peek_invite(self, token, now=None):
        """The usable invite behind a token, or None. Does not consume it."""
        now = int(time.time() if now is None else now)
        r = self.conn().execute("SELECT * FROM invites WHERE token_hash=?",
                                (self._token_hash(token),)).fetchone()
        if not r:
            return None
        if r["used_at"] or r["revoked_at"] or r["expires_at"] <= now:
            return None
        return dict(r)

    def redeem_invite(self, token, username, password, now=None):
        """Create the account this invite is for, and burn the invite."""
        now = int(time.time() if now is None else now)
        name = check_username(username)
        check_password(password, name)
        c = self.conn()
        with self._lock:
            c.execute("BEGIN IMMEDIATE")
            try:
                r = c.execute("SELECT * FROM invites WHERE token_hash=?",
                              (self._token_hash(token),)).fetchone()
                if not r or r["used_at"] or r["revoked_at"] or r["expires_at"] <= now:
                    raise AccountError("That invitation is not valid any more.")
                if c.execute("SELECT 1 FROM users WHERE username_norm=?",
                             (normalise_username(name),)).fetchone():
                    raise AccountError("That username is taken.")
                cur = c.execute(
                    "INSERT INTO users(username, username_norm, pw_hash, role, active, "
                    "created_at, session_epoch) VALUES(?,?,?,?,1,?,1)",
                    (name, normalise_username(name), hash_password(password),
                     r["role"], now))
                c.execute("UPDATE invites SET used_at=?, used_by=? WHERE id=?",
                          (now, cur.lastrowid, r["id"]))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        _secure(self.db_path)
        return self.by_id(cur.lastrowid)

    def revoke_invite(self, invite_id, now=None):
        now = int(time.time() if now is None else now)
        with self._lock:
            self.conn().execute(
                "UPDATE invites SET revoked_at=? WHERE id=? AND used_at IS NULL "
                "AND revoked_at IS NULL", (now, invite_id))

    def list_invites(self, now=None):
        now = int(time.time() if now is None else now)
        out = []
        for r in self.conn().execute(
                "SELECT i.*, c.username AS created_by_name, u.username AS used_by_name "
                "FROM invites i LEFT JOIN users c ON c.id = i.created_by "
                "LEFT JOIN users u ON u.id = i.used_by ORDER BY i.created_at DESC LIMIT 100"):
            d = dict(r)
            d["state"] = ("used" if d["used_at"] else
                          "revoked" if d["revoked_at"] else
                          "expired" if d["expires_at"] <= now else "open")
            out.append(d)
        return out

    # -- login throttling --------------------------------------------------
    def locked_for(self, source, now=None):
        """Seconds this source must wait, or 0."""
        now = int(time.time() if now is None else now)
        r = self.conn().execute("SELECT * FROM throttle WHERE source=?",
                                (source or "",)).fetchone()
        if not r:
            return 0
        return max(0, int(r["locked_until"]) - now)

    def note_failure(self, source, now=None):
        """Count a failed attempt and return the new lock, in seconds."""
        now = int(time.time() if now is None else now)
        src = source or ""
        with self._lock:
            c = self.conn()
            r = c.execute("SELECT * FROM throttle WHERE source=?", (src,)).fetchone()
            if r and now - int(r["first_at"]) > THROTTLE_WINDOW:
                r = None                 # the window rolled; start again
            fails = (int(r["fails"]) if r else 0) + 1
            first = int(r["first_at"]) if r else now
            wait = 0
            if fails > THROTTLE_FREE:
                wait = min(THROTTLE_MAX, THROTTLE_BASE * (2 ** (fails - THROTTLE_FREE - 1)))
            c.execute(
                "INSERT INTO throttle(source, fails, first_at, last_at, locked_until) "
                "VALUES(?,?,?,?,?) ON CONFLICT(source) DO UPDATE SET fails=excluded.fails,"
                "first_at=excluded.first_at,last_at=excluded.last_at,"
                "locked_until=excluded.locked_until",
                (src, fails, first, now, now + wait))
            n = c.execute("SELECT COUNT(*) n FROM throttle").fetchone()["n"]
            if n > THROTTLE_MAX_ROWS:
                c.execute("DELETE FROM throttle WHERE source IN (SELECT source FROM "
                          "throttle ORDER BY last_at ASC LIMIT ?)", (n - THROTTLE_MAX_ROWS,))
        return wait

    def clear_failures(self, source):
        with self._lock:
            self.conn().execute("DELETE FROM throttle WHERE source=?", (source or "",))
