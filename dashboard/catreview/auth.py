"""Sessions, the sign-in gate, and the account pages.

A session is a signed cookie, not a server-side table: the payload is JSON,
base64url-encoded, with an HMAC over the encoded bytes.

    s1.<base64url(json payload)>.<base64url(hmac)>

THE SIGNATURE COVERS THE ENCODED PAYLOAD, NOT A JOINED STRING OF FIELDS. The
obvious version -- sign "id|name|role|exp" -- is forgeable by anyone whose
username may contain the delimiter: sign in as `bob|admin` and the verifier
splits your name into a role. Here the fields are JSON inside base64url, whose
alphabet contains neither the '.' that separates the three parts nor anything
else the parser looks at, so no field value can end its own field.

The payload is signed, not encrypted. Whoever holds the cookie can read their
own id, name and role out of it, which they already knew.

EXPIRY IS READ OUT OF THE SIGNED PAYLOAD. The cookie also carries Max-Age, but
that is a request the browser is free to ignore, and a stored cookie replayed
next year arrives looking exactly like a fresh one. The signed `exp` is the one
the server cannot be lied to about.

Every session carries the account's `session_epoch`. Changing a password or
disabling an account bumps it, which invalidates every cookie already issued
for that account without keeping a revocation list.

Nothing here is imported from the street_dogs_mp repository.
"""
import base64
import binascii
import functools
import hmac
import hashlib
import json
import os
import secrets
import time

from flask import (abort, g, jsonify, make_response, redirect, render_template,
                   request, url_for)

from . import accounts as acct

# __Host- is a prefix browsers enforce rather than a naming convention: a
# cookie whose name starts with it is ACCEPTED only when it is Secure, Path=/
# and carries no Domain -- which together mean only this exact host can set it.
#
# That matters here because <public-host> has siblings. label, dogs, status,
# deer-lookup and caribou all sit under <parent-domain>, and cookies do not respect
# origin the way everything else does: any of them can set a cookie for
# Domain=.<parent-domain> and the browser will send it here too. Without the prefix,
# a compromised sibling can plant its own valid session cookie and silently put
# a reviewer into an account the attacker controls -- the same outcome the
# login-CSRF gate exists to prevent, reached without a form post at all.
#
# The prefix is only used where it can be honoured. Over plain HTTP the cookie
# cannot be Secure, so a prefixed name would be rejected outright and nobody
# could sign in to a local dev server. Read and write both go through
# cookie_name(), so the two can never disagree -- and note the fallback is NOT
# "try the unprefixed name as well": accepting that over HTTPS would hand the
# tossing attack straight back.
COOKIE = "catdash_session"
HOST_PREFIX = "__Host-"
SESSION_VERSION = "s1"
SIGN_LABEL = b"catreview-session-v1"
CSRF_LABEL = b"catreview-csrf-v1"
KEY_NAME = "session.key"

SESSION_TTL_DEFAULT = 7 * 24 * 3600
ENV_SECRET = "CATDASH_SECRET"
ENV_SESSION_HOURS = "CATDASH_SESSION_HOURS"
SECRET_MIN = 16
MAX_COOKIE = 4096

CSRF_HEADER = "X-CSRF-Token"
CSRF_FIELD = "csrf"

# The gate's own CSRF, for the two forms that are posted by people who do not
# have a session yet: sign-in and invitation redemption. A random nonce goes
# in a short-lived HttpOnly cookie and its HMAC goes in the form; a page on
# another site can make the browser post, but it can neither read the cookie
# nor compute the MAC, so it cannot produce a matching pair.
GATE_COOKIE = "catdash_gate"
GATE_LABEL = b"catreview-gate-v1"
GATE_FIELD = "gate"
GATE_TTL = 3600

# Forwarded headers are a client's claim until a proxy you control rewrote
# them. Set CATDASH_TRUSTED_PROXY=1 only when this app is served behind a
# reverse proxy that sets X-Forwarded-Proto and X-Forwarded-For itself, and
# that is not reachable directly. Unset, both headers are ignored entirely.
ENV_TRUSTED_PROXY = "CATDASH_TRUSTED_PROXY"
# Set CATDASH_FORCE_HTTPS=1 on the public deployment: it marks the session
# cookie Secure whatever the request looked like, sends HSTS, and redirects a
# plaintext GET to https instead of answering it.
ENV_FORCE_HTTPS = "CATDASH_FORCE_HTTPS"
HSTS_MAX_AGE = 63072000          # two years, the value preload lists want

# What the pages actually need. No CDN, no webfont, no inline script: the four
# onclick="" handlers moved into static/behaviors.js so this can say
# script-src 'self' with no 'unsafe-inline' -- a policy that allows inline
# script allows an injected one, which is the whole attack.
#
# style-src keeps 'unsafe-inline' because the templates carry style="" on
# layout elements and the chart code sets .style.width per mark. Inline style
# is a far smaller primitive than inline script, and removing it is a
# rewrite of the entire visual layer for a much smaller gain.
CSP = ("default-src 'self'; "
       "script-src 'self'; "
       "style-src 'self' 'unsafe-inline'; "
       "img-src 'self'; "
       "font-src 'self'; "
       "connect-src 'self'; "
       "form-action 'self'; "
       "frame-ancestors 'none'; "
       "base-uri 'none'; "
       "object-src 'none'")

# Paths reachable without a session. Everything else needs one.
PUBLIC_PREFIXES = ("/static/",)
# /logout is NOT public: it is a POST guarded by the CSRF gate like every
# other state change. It used to be, and it also answered GET, so
# <img src="https://dash/logout"> on any page on the internet ended every one
# of the viewer's sessions -- the epoch bump is deliberately account-wide.
PUBLIC_PATHS = frozenset({"/login", "/healthz", "/invite",
                          # empty, and the browser asks for it before signing in
                          "/favicon.ico"})

_keys = {}


# ── the signing key ───────────────────────────────────────────────────────
def secret(key_path):
    """The HMAC key: from the environment if set, else a 0600 file on disk.

    Generated on first use rather than shipped, because a signing key checked
    into a repository signs everybody's sessions everywhere.
    """
    env = os.environ.get(ENV_SECRET, "")
    if env:
        if len(env) < SECRET_MIN:
            raise RuntimeError("%s is shorter than %d characters"
                               % (ENV_SECRET, SECRET_MIN))
        return hashlib.sha256(env.encode("utf-8")).digest()
    key = _keys.get(str(key_path))
    if key is None:
        key = _read_or_make_key(key_path)
        _keys[str(key_path)] = key
    return key


def _read_or_make_key(path):
    path = str(path)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except OSError:
            pass
    if os.path.exists(path):
        with open(path, "rb") as fh:
            raw = fh.read().strip()
        if len(raw) >= 32:
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            return raw
    raw = secrets.token_bytes(32)
    # exclusive create at 0600: never a moment where the key is world-readable
    tmp = path + ".new%d" % os.getpid()
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return raw


def _mac(label, msg, key_path):
    """A subkey per purpose, so a session signature is not a CSRF token."""
    sub = hmac.new(secret(key_path), label, hashlib.sha256).digest()
    return hmac.new(sub, msg, hashlib.sha256).digest()


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def session_ttl():
    raw = os.environ.get(ENV_SESSION_HOURS, "")
    try:
        hours = float(raw)
    except (TypeError, ValueError):
        return SESSION_TTL_DEFAULT
    return max(300, min(int(hours * 3600), 90 * 24 * 3600))


# ── mint / read ───────────────────────────────────────────────────────────
def mint(user, key_path, now=None, ttl=None):
    ts = int(time.time() if now is None else now)
    ttl = int(session_ttl() if ttl is None else ttl)
    payload = {
        "uid": int(user["id"]),
        "name": str(user["username"]),
        "role": str(user["role"]),
        "epoch": int(user["session_epoch"]),
        "iat": ts,
        "exp": ts + ttl,
        # makes two sessions for one account in one second different tokens,
        # and gives the CSRF token something session-specific to hang off
        "nonce": _b64(secrets.token_bytes(12)),
    }
    body = SESSION_VERSION + "." + _b64(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return body + "." + _b64(_mac(SIGN_LABEL, body.encode("ascii"), key_path)), ttl


def read_session(value, key_path, now=None):
    """The payload of a cookie this server signed and that has not expired.

    None for anything else, with no distinction between a forged signature, a
    truncated cookie and a stale one: they are all "sign in again", and the
    only party who benefits from telling them apart is the one holding a
    cookie they made up.
    """
    ts = int(time.time() if now is None else now)
    if not value or len(value) > MAX_COOKIE:
        return None
    parts = value.split(".")
    if len(parts) != 3 or parts[0] != SESSION_VERSION:
        return None
    body = parts[0] + "." + parts[1]
    try:
        given = _unb64(parts[2])
    except (binascii.Error, ValueError):
        return None
    want = _mac(SIGN_LABEL, body.encode("ascii"), key_path)
    # compare_digest, not ==: a byte-at-a-time comparison leaks how much of a
    # forged signature was right, and that is the value an attacker retries
    if not hmac.compare_digest(given, want):
        return None
    try:
        payload = json.loads(_unb64(parts[1]).decode("utf-8"))
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    try:
        if int(payload["exp"]) <= ts or int(payload["iat"]) > ts + 300:
            # a token issued in the future is a clock that moved; honouring it
            # would let one stand for its lifetime plus the drift
            return None
        int(payload["uid"]), int(payload["epoch"])
        str(payload["nonce"])
    except (KeyError, TypeError, ValueError):
        return None
    return payload


def resolve(value, key_path, store, now=None):
    """The account behind a cookie, checked against the database."""
    payload = read_session(value, key_path, now=now)
    if not payload:
        return None, None
    user = store.by_id(int(payload["uid"]))
    if not user or not user["active"]:
        return None, None
    # the epoch is what makes "log everyone out" possible without a table of
    # revoked cookies: bump it and every token already issued stops matching
    if int(user["session_epoch"]) != int(payload["epoch"]):
        return None, None
    return user, payload


# ── CSRF ──────────────────────────────────────────────────────────────────
def csrf_for(payload, key_path):
    if not payload:
        return ""
    msg = ("%s|%s" % (payload["uid"], payload["nonce"])).encode("utf-8")
    return _b64(_mac(CSRF_LABEL, msg, key_path))


def csrf_ok(payload, given, key_path):
    if not payload or not given:
        return False
    return hmac.compare_digest(str(given), csrf_for(payload, key_path))


# ── cookie ────────────────────────────────────────────────────────────────
def trusted_proxy():
    return os.environ.get(ENV_TRUSTED_PROXY, "").strip().lower() in ("1", "true", "yes")


def force_https():
    return os.environ.get(ENV_FORCE_HTTPS, "").strip().lower() in ("1", "true", "yes")


def over_https_wire():
    """Whether this request ACTUALLY arrived over TLS.

    over_https() answers "should the cookie be marked Secure", and under
    CATDASH_FORCE_HTTPS that is always yes. The redirect needs the other
    question, or it would never fire.
    """
    if request.is_secure:
        return True
    if not trusted_proxy():
        return False
    proto = request.headers.get("X-Forwarded-Proto", "")
    return proto.split(",")[0].strip().lower() == "https"


def over_https():
    """Whether this request reached us over TLS.

    X-Forwarded-Proto is a header the client sends unless something you
    control overwrote it, so it is read only when CATDASH_TRUSTED_PROXY says a
    proxy is in front. Believing it unconditionally lets a plaintext client
    decide whether its own cookie is marked Secure.
    """
    if force_https():
        return True
    if request.is_secure:
        return True
    if not trusted_proxy():
        return False
    proto = request.headers.get("X-Forwarded-Proto", "")
    return proto.split(",")[0].strip().lower() == "https"


def cookie_name(base):
    """The name this request's cookies are set and read under.

    Prefixed when the cookie will actually be Secure, bare when it cannot be.
    Deterministic per request, so the name written is the name read.
    """
    return (HOST_PREFIX + base) if over_https() else base


def _set_cookie(resp, value, max_age):
    resp.set_cookie(cookie_name(COOKIE), value, max_age=max_age, httponly=True,
                    samesite="Lax", secure=over_https(), path="/")
    return resp


def _clear_cookie(resp):
    # both names: a browser holding the pre-prefix cookie should not keep
    # sending a dead one on every request for the next week
    for name in (cookie_name(COOKIE), COOKIE):
        resp.set_cookie(name, "", max_age=0, httponly=True, samesite="Lax",
                        secure=over_https(), path="/")
    return resp


def gate_token(nonce, key_path):
    return _b64(_mac(GATE_LABEL, (nonce or "").encode("ascii"), key_path))


def gate_ok(key_path):
    """Whether this POST carries a form token matching its own gate cookie."""
    nonce = request.cookies.get(cookie_name(GATE_COOKIE), "")
    given = request.form.get(GATE_FIELD) or ""
    if not nonce or not given:
        return False
    return hmac.compare_digest(str(given), gate_token(nonce, key_path))


def _set_gate(resp, nonce):
    resp.set_cookie(cookie_name(GATE_COOKIE), nonce, max_age=GATE_TTL,
                    httponly=True, samesite="Lax", secure=over_https(), path="/")
    return resp


def same_origin_post():
    """Whether this POST came from a page on this site.

    The old test was `if origin:` then compare `(o.netloc or h.netloc)` against
    our host. Two ways through it, both reachable from an attacker's page:

      * `Origin: null` -- what a sandboxed iframe or a data: document sends --
        parses to an empty netloc, so `o.netloc or h.netloc` became OUR host
        and the comparison passed;
      * no Origin and no Referer at all, which the branch skipped entirely.

    This is now the SECOND lock rather than the only one. A header that is
    present and wrong is refused here; a header that is absent proves nothing
    either way, and the gate token -- which does not depend on headers at all,
    and so cannot be stripped by a privacy extension -- is what actually
    decides. `Origin: null` counts as present and wrong.
    """
    from urllib.parse import urlsplit
    host = urlsplit(request.host_url).netloc
    origin = request.headers.get("Origin") or ""
    if origin:
        if origin.lower() == "null":
            return False
        return urlsplit(origin).netloc == host
    referer = request.headers.get("Referer") or ""
    if referer:
        return urlsplit(referer).netloc == host
    return True


def client_source():
    """What login throttling counts against.

    X-Forwarded-For is attacker-controlled unless a proxy you trust rewrote
    it, and counting failures against a header lets one client look like a
    million -- so it is read only when CATDASH_TRUSTED_PROXY is set.

    The mirror of that mistake is counting the whole internet as one client:
    behind a reverse proxy, remote_addr is the PROXY's address for every
    visitor, so a single throttle row covers everybody. Six wrong passwords
    from one stranger then locks every student out, and no individual
    attacker is ever counted. Where a proxy is declared, the rightmost hop it
    appended is the one it saw and the one worth counting.
    """
    if trusted_proxy():
        fwd = request.headers.get("X-Forwarded-For", "")
        parts = [p.strip() for p in fwd.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return request.remote_addr or "unknown"


# ── helpers used by the app ───────────────────────────────────────────────
def current_user():
    return getattr(g, "user", None)

def is_admin(user=None):
    u = user or current_user()
    return bool(u) and u["role"] in ("owner", "admin")


def require_admin(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if not is_admin():
            if _wants_json():
                return jsonify(ok=False, error="administrators only"), 403
            abort(403)
        return fn(*a, **kw)
    return wrapper


def _wants_json():
    p = request.path
    if p.startswith("/api/") or p.startswith("/img/") or p == "/healthz":
        return True
    return request.accept_mimetypes.best == "application/json"


def _is_public(path):
    if path in PUBLIC_PATHS:
        return True
    if path.startswith("/invite/"):
        return True
    return any(path.startswith(pre) for pre in PUBLIC_PREFIXES)


# ── installation ──────────────────────────────────────────────────────────
def install(app, cfg, store, labels=None):
    """Wire the gate, the account pages and delegation onto a Flask app.

    `labels` is the LabelStore: a delegated target lives in the accounts
    database and the work counted against it lives in the annotation database,
    so progress is joined here rather than in either store.
    """
    key_path = cfg.session_key_path

    def with_progress(rows):
        out = []
        for a in rows:
            d = dict(a)
            d["done"] = (labels.count_since(a["username"], a["surface"], a["start_at"])
                         if labels else 0)
            d["pct"] = min(100.0, 100.0 * d["done"] / a["target"]) if a["target"] else 0.0
            d["remaining"] = max(0, a["target"] - d["done"])
            if d["state"] == "open" and d["remaining"] == 0:
                d["state"] = "met"
            out.append(d)
        return out

    app.config["ASSIGNMENTS_WITH_PROGRESS"] = with_progress

    @app.template_filter("ts")
    def _ts(value):
        if not value:
            return ""
        return time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(value)))

    @app.before_request
    def _gate():
        g.user = None
        g.session = None
        g.csrf = ""
        raw = request.cookies.get(cookie_name(COOKIE), "")
        if raw:
            user, payload = resolve(raw, key_path, store)
            if user:
                g.user, g.session = user, payload
                g.csrf = csrf_for(payload, key_path)
                store.touch_seen(user["id"])

        if _is_public(request.path):
            return None

        if g.user is None:
            if _wants_json():
                return jsonify(ok=False, error="sign in required",
                               login=url_for("login")), 401
            return redirect(url_for("login", next=request.full_path
                                    if request.query_string else request.path))

        # Anything that changes state has to prove it was sent by our own page.
        # The cookie is SameSite=Lax, which already blocks cross-site form
        # posts; this is the second lock, and it is the one that survives a
        # browser that gets Lax wrong.
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            given = request.headers.get(CSRF_HEADER) or request.form.get(CSRF_FIELD)
            if not given:
                body = request.get_json(silent=True)
                if isinstance(body, dict):
                    given = body.get(CSRF_FIELD)
            if not csrf_ok(g.session, given, key_path):
                if _wants_json():
                    return jsonify(ok=False, error="stale form; reload the page"), 403
                abort(403)
        return None

    @app.before_request
    def _https_only():
        """On the public deployment, a plaintext request is redirected, not
        answered. Answering it means the password or the session cookie has
        already crossed the wire in the clear."""
        if not force_https() or over_https_wire():
            return None
        if request.method not in ("GET", "HEAD"):
            # a redirect drops the body, so there is nothing honest to do with
            # a plaintext POST except refuse it
            return ("This site is HTTPS only.", 403,
                    {"Content-Type": "text/plain; charset=utf-8"})
        target = request.url.replace("http://", "https://", 1)
        return redirect(target, code=308)

    @app.after_request
    def _headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        resp.headers.setdefault("Content-Security-Policy", CSP)
        resp.headers.setdefault("Permissions-Policy",
                                "geolocation=(), camera=(), microphone=(), "
                                "payment=(), usb=(), interest-cohort=()")
        resp.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        resp.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        if force_https():
            resp.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=%d; includeSubDomains" % HSTS_MAX_AGE)
        # "Werkzeug/3.1.8 Python/3.14.4" tells a scanner exactly which
        # advisories to try. A reverse proxy usually rewrites it; do not
        # depend on one being there.
        resp.headers["Server"] = "catreview"
        if request.path in ("/login",) or request.path.startswith("/invite/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.context_processor
    def _ctx():
        return {"user": getattr(g, "user", None), "csrf_token": getattr(g, "csrf", ""),
                "is_admin": is_admin(getattr(g, "user", None))}

    def _safe_next(value):
        """Only same-site paths. An open redirect is a phishing primitive."""
        v = (value or "").strip()
        if not v.startswith("/") or v.startswith("//") or "\\" in v:
            return url_for("index")
        return v

    # -- sign in / out -----------------------------------------------------
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user and request.method == "GET":
            return redirect(_safe_next(request.args.get("next")))
        nxt = _safe_next(request.args.get("next") or request.form.get("next"))
        if request.method == "GET":
            nonce = _b64(secrets.token_bytes(16))
            return _set_gate(make_response(render_template(
                "login.html", cfg=cfg, next=nxt, error=None, n_users=store.count(),
                gate=gate_token(nonce, key_path))), nonce)
        # /login is public, so the CSRF gate never ran for it. Without this a
        # page anywhere could auto-submit a login form and silently put a
        # reviewer into an account the attacker controls, where their work
        # would be recorded under the attacker's name.
        # /login is public, so the CSRF gate in before_request never ran for it.
        # Without this a page anywhere could auto-submit a login form and
        # silently put a reviewer into an account the attacker controls, where
        # their work would be recorded under the attacker's name.
        if not (gate_ok(key_path) and same_origin_post()):
            nonce = _b64(secrets.token_bytes(16))
            return _set_gate(make_response(render_template(
                "login.html", cfg=cfg, next=nxt, n_users=store.count(),
                gate=gate_token(nonce, key_path),
                error="That sign-in did not come from this page. Try again here."),
                403), nonce)
        source = client_source()
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        # Counted against the address AND the account. An address-only counter
        # is both too strict and too loose behind a proxy: every visitor shares
        # one row, so one stranger locks the class out, and a spray across many
        # accounts is never attributed to any of them.
        akey = acct.Accounts.account_key(username) if username else None
        wait = store.locked_for_any(source, akey)
        if wait:
            nonce = _b64(secrets.token_bytes(16))
            return _set_gate(make_response(render_template(
                "login.html", cfg=cfg, next=nxt, n_users=store.count(),
                gate=gate_token(nonce, key_path),
                error="Too many attempts. Try again in %d seconds." % wait),
                429), nonce)
        user = store.verify_password(username, password)
        if not user:
            store.note_failure(source)
            if akey:
                store.note_failure(akey)
            # one message for both halves: which of the two was wrong is
            # exactly what a person guessing wants to learn
            nonce = _b64(secrets.token_bytes(16))
            return _set_gate(make_response(render_template(
                "login.html", cfg=cfg, next=nxt, n_users=store.count(),
                gate=gate_token(nonce, key_path),
                error="That username and password do not match an account."),
                401), nonce)
        # only this address and this account are forgiven; a successful login
        # by one student must not reset the counter for everybody behind the
        # same proxy address, which is what a single shared key did
        store.clear_failures(source)
        store.clear_failures(acct.Accounts.account_key(user["username"]))
        store.note_login(user["id"])
        value, ttl = mint(user, key_path)
        return _set_cookie(make_response(redirect(nxt)), value, ttl)

    @app.route("/logout", methods=["GET", "POST"])
    def logout():
        """Sign out, and mean it.

        Dropping the cookie only asks this browser to forget the token. The
        token stays valid until it expires, so a copy taken from a shared
        machine still works. There is no server-side session table to delete a
        row from, so the lever is the account's epoch -- which ends this
        account's other sessions too. That is the honest trade, and the button
        says so.
        """
        if request.method == "GET":
            # A GET is something a page elsewhere can cause with an <img> tag,
            # so it drops this browser's cookie and nothing more. Ending the
            # account's other sessions is the POST, behind the CSRF gate.
            return _clear_cookie(make_response(redirect(url_for("login"))))
        if g.user:
            store.bump_session_epoch(g.user["id"])
        return _clear_cookie(make_response(redirect(url_for("login"))))

    # -- redeem an invitation ---------------------------------------------
    @app.route("/invite/<token>", methods=["GET", "POST"])
    def invite(token):
        inv = store.peek_invite(token)
        if not inv:
            return render_template("invite.html", cfg=cfg, token=token, invite=None,
                                   error="That invitation has been used, revoked or "
                                         "has expired."), 410
        def _invite_page(error=None, status=200):
            nonce = _b64(secrets.token_bytes(16))
            return _set_gate(make_response(render_template(
                "invite.html", cfg=cfg, token=token, invite=inv, error=error,
                gate=gate_token(nonce, key_path)), status), nonce)

        if request.method == "GET":
            return _invite_page()
        # /invite/<token> is public too, so the same two locks as /login: a
        # page elsewhere must not be able to redeem somebody's invitation into
        # an account whose password the attacker chose.
        if not (gate_ok(key_path) and same_origin_post()):
            return _invite_page("That did not come from this page. Try again here.", 403)
        try:
            user = store.redeem_invite(token, request.form.get("username"),
                                       request.form.get("password"))
        except acct.AccountError as e:
            return _invite_page(str(e), 400)
        store.note_login(user["id"])
        value, ttl = mint(user, key_path)
        return _set_cookie(make_response(redirect(url_for("index"))), value, ttl)

    # -- your own account --------------------------------------------------
    @app.route("/account", methods=["GET", "POST"])
    def account():
        msg = err = None
        if request.method == "POST":
            cur = request.form.get("current") or ""
            new = request.form.get("new") or ""
            confirm = request.form.get("confirm") or ""
            if not store.verify_password(g.user["username"], cur):
                err = "That is not your current password."
            elif new != confirm:
                err = "The two new passwords do not match."
            else:
                try:
                    store.set_password(g.user["id"], new)
                except acct.AccountError as e:
                    err = str(e)
                else:
                    # the epoch bump just invalidated this browser too
                    fresh = store.by_id(g.user["id"])
                    value, ttl = mint(fresh, key_path)
                    resp = make_response(render_template(
                        "account.html", cfg=cfg, msg="Password changed. Every other "
                        "signed-in browser has been signed out.", err=None))
                    return _set_cookie(resp, value, ttl)
        return render_template("account.html", cfg=cfg, msg=msg, err=err)

    # -- administration ----------------------------------------------------
    def _admin_page(error=None, status=200, new_invite=None):
        resp = make_response(render_template(
            "admin.html", cfg=cfg, users=store.list_users(),
            invites=store.list_invites(), roles=acct.ROLES,
            surfaces=acct.SURFACES, surface_label=acct.SURFACE_LABEL,
            assignments=with_progress(store.list_assignments()),
            new_invite=new_invite, error=error), status)
        if new_invite:
            # a page with a live invitation on it is not one to keep
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/admin", methods=["GET"])
    @require_admin
    def admin():
        return _admin_page()

    # -- delegation --------------------------------------------------------
    @app.route("/admin/assign", methods=["POST"])
    @require_admin
    def admin_assign():
        due = (request.form.get("due") or "").strip()
        due_at = None
        if due:
            try:
                due_at = int(time.mktime(time.strptime(due, "%Y-%m-%d"))) + 86399
            except (ValueError, OverflowError):
                return _admin_page("A due date looks like 2026-09-30.", 400)
        try:
            store.create_assignment(
                request.form.get("uid", type=int),
                request.form.get("target"),
                surface=request.form.get("surface") or "any",
                created_by=g.user["id"], due_at=due_at,
                note=request.form.get("note"))
        except acct.AccountError as e:
            return _admin_page(str(e), 400)
        return redirect(url_for("admin"))

    @app.route("/admin/assign/<int:assignment_id>/<what>", methods=["POST"])
    @require_admin
    def admin_assign_change(assignment_id, what):
        if what == "cancel":
            store.cancel_assignment(assignment_id)
        elif what == "done":
            store.complete_assignment(assignment_id)
        else:
            return _admin_page("Unknown action.", 400)
        return redirect(url_for("admin"))

    @app.route("/api/my_assignments")
    def api_my_assignments():
        """What the signed-in reviewer has been asked to do."""
        rows = with_progress(store.list_assignments(g.user["id"], open_only=True))
        return jsonify(assignments=rows, surface_label=acct.SURFACE_LABEL)

    @app.route("/admin/invite", methods=["POST"])
    @require_admin
    def admin_invite():
        """Mint an invitation and show its link once, on this response.

        It used to redirect to /admin?token=<the invitation>, which put a live
        credential into the URL bar, the browser history, the Referer of every
        subsequent request from that page, and any access log in front of the
        app. The token is rendered into the page this POST returns and is
        never part of a request line.
        """
        try:
            hours = float(request.form.get("hours") or 48)
            token, _ = store.create_invite(
                g.user["id"], role=request.form.get("role") or "member",
                ttl=int(hours * 3600), note=request.form.get("note"),
                actor_role=g.user["role"])
        except (acct.AccountError, ValueError) as e:
            return _admin_page(str(e), 400)
        return _admin_page(new_invite=token)

    @app.route("/admin/user", methods=["POST"])
    @require_admin
    def admin_user():
        uid = request.form.get("uid", type=int)
        what = request.form.get("what")
        target = store.by_id(uid)
        error = None
        if not target:
            error = "No such account."
        elif target["role"] == "owner" and g.user["role"] != "owner":
            error = "Only the owner can change the owner account."
        elif uid == g.user["id"] and what in ("disable", "member", "delete"):
            # locking yourself out is a support call, not a feature
            error = "You cannot remove your own access. Ask another administrator."
        elif uid == g.user["id"] and what in ("owner", "admin"):
            # promoting yourself is how an admin would become the owner and
            # then remove the real one
            error = "You cannot change your own role."
        elif what == "owner" and g.user["role"] != "owner":
            error = "Only the owner can hand out the owner role."
        else:
            try:
                if what == "disable":
                    store.set_active(uid, False)
                elif what == "enable":
                    store.set_active(uid, True)
                elif what in acct.ROLES:
                    store.set_role(uid, what, actor_role=g.user["role"])
                elif what == "delete":
                    store.delete_user(uid)
                elif what == "logout":
                    store.bump_session_epoch(uid)
                else:
                    error = "Unknown action."
            except acct.AccountError as e:
                error = str(e)
        if error:
            return _admin_page(error, 400)
        return redirect(url_for("admin"))

    @app.route("/admin/invite/<int:invite_id>/revoke", methods=["POST"])
    @require_admin
    def admin_revoke(invite_id):
        store.revoke_invite(invite_id)
        return redirect(url_for("admin"))

    @app.teardown_appcontext
    def _close_accounts(_exc=None):
        store.close_local()

    return app
