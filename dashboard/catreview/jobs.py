"""Long work that must outlive the request that asked for it.

One thing on this dashboard takes minutes rather than milliseconds: building an
export (16,611 labels is roughly 15,400 symlinks and ~100 crop re-cuts, some of
them decoding 11000x5500 panoramas off spinning disks). It cannot be an HTTP
request. The site is served through a Cloudflare tunnel whose origin timeout
cuts a long request off while the work carries on writing, so the browser gets
an error for work that is actually succeeding, with no progress and no way to
stop it. (The dashboard once started training runs the same way; models are
now trained elsewhere and the Training tab is gone, but the runner was built
for work of that length and the reasons below still say so.)

A JOB IS A DIRECTORY, NOT AN OBJECT. Everything about it is on disk and nothing
is held in memory, so the dashboard learns what is happening by reading rather
than by remembering, and `systemctl restart street-cats-dashboard` costs
nothing:

    data/jobs/<job-id>/
        job.json   the record: lane, argv, who, when, pid, unit, meta
        log        stdout and stderr, appended by the job itself
        exit       written by the wrapper shell as its last act

WHY A TRANSIENT USER SERVICE, NOT A SCOPE. The work is handed to the systemd
user manager with `systemd-run --user`, which FORKS IT ITSELF. Two consequences,
both of which this application needs:

  * It does not inherit this process's mount namespace. The unit runs with
    ProtectHome=read-only and PrivateTmp=yes, and ultralytics writes to
    ~/.config/Ultralytics and caches weights under $HOME -- a training run
    inside that sandbox fails on a read-only filesystem. `systemd-run --scope`
    would NOT have helped: a scope registers a process this one forked, so the
    sandbox follows it. A transient service escapes it.

  * It lands in /user.slice/user-1000.slice/user@1000.service/app.slice/, while
    this dashboard is in /system.slice/street-cats-dashboard.service. Different
    branches of the hierarchy, so the unit's KillMode=control-group cannot
    reach it and restarting the dashboard does not kill a training at epoch 79.

XDG_RUNTIME_DIR is NOT set in the unit's environment -- a System service run as
User= does not get one -- so `systemd-run --user` would fail to find the user
bus. It is supplied here from the uid.

If the user manager is unreachable the job still starts, as a plain orphaned
process group, and the record says `detached: false`. That is a real difference
an operator needs to see before restarting the service, so it is reported rather
than papered over.

LANES. At most one job per lane, because there is one export directory. A
lane is claimed under a real file lock and not a check-then-act:
the dogs dashboard reads the holder and then proceeds, so two admins (or one
double-click that beats the button's disabled flag) can both see an empty lane
and both start a run on the same card. Every claim, release and steal here
happens while holding an exclusive flock on a single file, so that race does
not exist.

LIVENESS IS THREE FACTS, NEVER A PID. A pid alone is a lie after a reboot or
after the number is reused: the record also carries the boot id and the
process's own start time out of /proc/<pid>/stat field 22, and all three must
agree. When the job is a systemd unit, the user manager is asked first, because
it is authoritative.
"""
import errno
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

# The surfaces that may hold work. One job each: there is one export
# directory, and a second concurrent export would race the rmtree that
# export_all does before it writes.
LANES = ("export",)

# How long to wait for the user manager to report the wrapper shell's pid. The
# job is already running by then; this only costs the ability to signal it, and
# the unit is still a way to stop it.
#
# The pid is ASKED FOR, never written by the job. The obvious shape -- having
# the wrapper `printf %s "$$" > pid` as its first act -- does not survive the
# trip through systemd, which treats `$$` as the escape for a literal dollar
# and collapses it: the file ends up holding one `$` and every job looks dead.
# `$?` is left alone, because `?` is not a valid variable name, so the exit
# status can still be written that way.
PID_WAIT_S = 3.0

# A job may print this on a line of its own and the page draws a bar from it.
# Deliberately a convention rather than an interface: a tool that never prints
# one simply cannot be drawn as a bar, and nothing else changes.
PROGRESS_RE = re.compile(r"^PROGRESS\s+(\d+)\s+(\d+)(?:\s+(.*))?$")

# CSI and OSC sequences. ultralytics redraws its epoch line with \r and colours
# it; a log tail that keeps either is unreadable in a <pre>.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")

MAX_LOG_BYTES = 512 * 1024      # how much of the tail to read off disk
MAX_LOG_CHARS = 24_000          # how much of it to send


class JobError(Exception):
    """Something the caller did wrong, with a sentence worth showing them."""


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _boot_id():
    try:
        with open("/proc/sys/kernel/random/boot_id") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _starttime(pid):
    """Field 22 of /proc/<pid>/stat: when this process began, in clock ticks.

    The field after comm, which is parenthesised and may itself contain spaces
    and brackets, so the split has to start after the LAST ')'.
    """
    try:
        with open("/proc/%d/stat" % int(pid)) as fh:
            data = fh.read()
    except (OSError, ValueError, TypeError):
        return None
    try:
        rest = data[data.rindex(")") + 2:].split()
        return int(rest[19])
    except (ValueError, IndexError):
        return None


def _user_bus_env():
    """An environment in which `systemd-run --user` can find the user bus.

    The unit is a System service with a User= line, and such a service does not
    get an XDG_RUNTIME_DIR. Without one, systemd-run cannot reach the user
    manager and every job would silently fall back to an undetached orphan.
    """
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
    env.setdefault("DBUS_SESSION_BUS_ADDRESS",
                   "unix:path=%s/bus" % env["XDG_RUNTIME_DIR"])
    return env


def strip_ansi(text):
    """What a terminal would have shown, as plain text.

    Carriage returns are a redraw, not a newline: ultralytics writes each epoch
    over the last one. Keeping only the final segment of each line is what the
    screen would have ended up holding.
    """
    text = _ANSI_RE.sub("", text)
    out = []
    for line in text.split("\n"):
        out.append(line.rsplit("\r", 1)[-1] if "\r" in line else line)
    return "\n".join(out)


class JobStore:
    """The jobs directory, and everything that can be known from it."""

    def __init__(self, jobs_dir):
        self.root = Path(jobs_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o750)
        except OSError:
            pass

    # -- paths ------------------------------------------------------------
    def dir_for(self, job_id):
        """The directory of one job, refusing anything that is not a job id.

        job_id reaches this from the browser. The pattern is the whole defence:
        no separators, no dots, so it cannot climb and cannot name a lane lock.
        """
        if not re.fullmatch(r"[a-z]+-\d{8}T\d{6}Z-[0-9a-f]{6}", str(job_id or "")):
            raise JobError("not a job id")
        return self.root / job_id

    # -- the lane mutex ---------------------------------------------------
    def _mutex(self):
        """One exclusive flock covering every claim, release and steal.

        check-then-act over a lock FILE is not exclusion: two callers both read
        an empty lane and both write it. Everything that touches a lane does so
        while holding this.
        """
        fd = os.open(str(self.root / ".lanes.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd

    @staticmethod
    def _unmutex(fd):
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _lane_path(self, lane):
        if lane not in LANES:
            raise JobError("not a lane: %s" % lane)
        return self.root / ("%s.lane" % lane)

    def _holder_locked(self, lane):
        """Who holds this lane, with a dead holder cleared. Call under _mutex."""
        p = self._lane_path(lane)
        try:
            job_id = p.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        rec = self._read(job_id)
        if rec and self.alive(rec):
            return rec
        # The holder is gone. Settle its record -- it may have finished while
        # nobody was looking -- and free the lane.
        if rec:
            self._settle(rec)
        try:
            p.unlink()
        except OSError:
            pass
        return None

    def lane_holder(self, lane):
        fd = self._mutex()
        try:
            return self._holder_locked(lane)
        finally:
            self._unmutex(fd)

    # -- records ----------------------------------------------------------
    def _read(self, job_id):
        try:
            d = self.dir_for(job_id)
        except JobError:
            return None
        try:
            rec = json.loads((d / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        rec["id"] = job_id
        return rec

    def _write(self, rec):
        d = self.dir_for(rec["id"])
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(str(tmp), str(d / "job.json"))

    def alive(self, rec):
        """Three facts, and the user manager's word when there is a unit.

        The boot id is checked FIRST, before the unit is consulted: it is a
        free local read, nothing started before a reboot can still be running
        after one, and a unit name is only unique within a boot -- a job
        resubmitted after a restart could carry the same name as a record from
        the boot before.
        """
        if rec.get("state") != "running":
            return False
        if rec.get("boot_id") != _boot_id():
            return False                      # the box rebooted under it
        unit = rec.get("unit")
        if unit and rec.get("detached"):
            state = _unit_state(unit)
            if state is not None:
                return state in ("activating", "active", "deactivating")
        pid = rec.get("pid")
        if not pid:
            # Launched, but its pid was never learned -- a job short enough to
            # be gone before it could be asked for. The evidence left is the
            # exit file and how recently anything was written.
            return not self._finished_marker(rec) and self._log_age(rec) < 120
        st = _starttime(pid)
        return st is not None and st == rec.get("starttime")

    def _finished_marker(self, rec):
        try:
            return (self.dir_for(rec["id"]) / "exit").read_text(encoding="utf-8").strip()
        except (OSError, JobError):
            return ""

    def _log_age(self, rec):
        try:
            return time.time() - (self.dir_for(rec["id"]) / "log").stat().st_mtime
        except (OSError, JobError):
            return 1e9

    def _settle(self, rec):
        """Give a record its ending, once, from what is on disk.

        Called whenever a job that said `running` turns out not to be. The exit
        file is the authority; without one the job was killed before it could
        write it, or the box went down under it.
        """
        if rec.get("state") != "running":
            return rec
        code = self._finished_marker(rec)
        if code != "":
            try:
                rec["exit_code"] = int(code)
            except ValueError:
                rec["exit_code"] = None
            rec["state"] = "done" if rec.get("exit_code") == 0 else "failed"
        elif rec.get("cancel_at"):
            rec["state"] = "cancelled"
        elif rec.get("boot_id") != _boot_id():
            rec["state"] = "interrupted"
            rec["note"] = "the machine rebooted while this was running"
        else:
            rec["state"] = "interrupted"
            rec["note"] = ("the process is gone and wrote no exit status; it was "
                           "killed, or it crashed hard enough not to return one")
        rec["ended_at"] = _utc()
        self._write(rec)
        return rec

    def get(self, job_id, settle=True):
        rec = self._read(job_id)
        if rec is None:
            return None
        if settle and rec.get("state") == "running" and not self.alive(rec):
            rec = self._settle(rec)
        return rec

    def listing(self, limit=25, lane=None):
        """Newest first. Cheap: one json per job, and only the newest `limit`."""
        try:
            names = sorted((p.name for p in self.root.iterdir() if p.is_dir()),
                           reverse=True)
        except OSError:
            return []
        out = []
        for name in names:
            rec = self.get(name)
            if rec is None:
                continue
            if lane and rec.get("lane") != lane:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out

    # -- progress and log -------------------------------------------------
    def progress(self, rec):
        """The last PROGRESS line, from a small tail. None if the job never
        printed one, which is not an error -- it just cannot be drawn."""
        try:
            path = self.dir_for(rec["id"]) / "log"
            size = path.stat().st_size
            with open(path, "rb") as fh:
                fh.seek(max(0, size - 4096))
                tail = fh.read().decode("utf-8", "replace")
        except (OSError, JobError):
            return None
        best = None
        for line in strip_ansi(tail).split("\n"):
            m = PROGRESS_RE.match(line.strip())
            if m:
                best = {"done": int(m.group(1)), "total": int(m.group(2)),
                        "what": (m.group(3) or "").strip()}
        return best

    def log_tail(self, job_id, chars=MAX_LOG_CHARS):
        """The end of the log, bounded twice: by what is read off disk and by
        what is returned. An unbounded read of a training log is a way to make
        the dashboard allocate a gigabyte from one GET."""
        path = self.dir_for(job_id) / "log"
        try:
            size = path.stat().st_size
            with open(path, "rb") as fh:
                fh.seek(max(0, size - MAX_LOG_BYTES))
                raw = fh.read()
        except OSError:
            return {"text": "", "size": 0}
        text = strip_ansi(raw.decode("utf-8", "replace"))
        chars = max(1000, min(int(chars or MAX_LOG_CHARS), MAX_LOG_CHARS))
        cut = len(text) > chars
        text = text[-chars:]
        # Drop the partial line LAST. Dropping it before this slice -- which is
        # what this did -- only moves the ragged edge: the slice then re-cuts
        # mid-line and the panel opens on "aaaa\nline 39429", which reads as a
        # corrupted log rather than a tail.
        if (cut or size > len(raw)) and "\n" in text:
            text = text.split("\n", 1)[1]
        return {"text": text, "size": size}

    # -- starting work ----------------------------------------------------
    def submit(self, lane, argv, who, meta=None, cwd=None, env=None):
        """Claim the lane and start the work, or refuse with a reason.

        argv is a real argument vector and is never a shell string: it is
        shlex.quote'd into the wrapper one element at a time, so a dataset name
        cannot become a second command. The caller is still responsible for
        every element being something it chose, not something it was handed.
        """
        if lane not in LANES:
            raise JobError("not a lane: %s" % lane)
        argv = [str(a) for a in argv]
        if not argv:
            raise JobError("nothing to run")

        fd = self._mutex()
        try:
            held = self._holder_locked(lane)
            if held:
                return {"ok": False, "error": _busy_sentence(lane, held),
                        "holder": held}
            job_id = "%s-%s-%s" % (lane,
                                   datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                                   os.urandom(3).hex())
            d = self.root / job_id
            d.mkdir(parents=True, exist_ok=False)
            try:
                d.chmod(0o750)
            except OSError:
                pass
            (d / "log").write_text("", encoding="utf-8")
            rec = {
                "id": job_id, "lane": lane, "argv": argv, "who": who,
                "state": "running", "started_at": _utc(), "ended_at": None,
                "exit_code": None, "pid": None, "starttime": None,
                "boot_id": _boot_id(), "unit": None, "detached": False,
                "cancel_at": None, "meta": dict(meta or {}),
                "cwd": str(cwd) if cwd else None,
            }
            self._write(rec)
            # Claim before launching: a job that exists but holds nothing is a
            # second GPU run waiting to happen.
            self._lane_path(lane).write_text(job_id, encoding="utf-8")
        finally:
            self._unmutex(fd)

        try:
            self._launch(rec, d, cwd=cwd, env=env)
        except Exception as exc:                  # noqa: BLE001 - recorded, not raised
            rec["state"] = "failed"
            rec["ended_at"] = _utc()
            rec["note"] = "could not start: %s" % exc
            self._write(rec)
            self.release(lane, job_id)
            return {"ok": False, "error": rec["note"], "job": rec}
        return {"ok": True, "job": rec}

    def _launch(self, rec, d, cwd=None, env=None):
        exit_f, log_f = d / "exit", d / "log"
        # Run the work with both streams appended to the log, then record the
        # status. Nobody wait()s for this process -- it is deliberately
        # orphaned -- so without the last line the exit code would be lost to
        # init. `$?` passes through systemd untouched; `$$` would not.
        inner = '{ %s >> %s 2>&1; printf %%s "$?" > %s; }' % (
            " ".join(shlex.quote(a) for a in rec["argv"]),
            shlex.quote(str(log_f)),
            shlex.quote(str(exit_f)),
        )
        run_env = _user_bus_env()
        run_env.update(env or {})
        unit = "catdash-%s" % rec["id"]
        cmd = ["systemd-run", "--user", "--quiet", "--collect", "--unit", unit]
        if cwd:
            cmd += ["--working-directory", str(cwd)]
        for key, val in sorted((env or {}).items()):
            cmd += ["--setenv=%s=%s" % (key, val)]
        cmd += ["--setenv=PYTHONUNBUFFERED=1", "/bin/sh", "-c", inner]

        detached, proc = False, None
        try:
            done = subprocess.run(cmd, env=run_env, timeout=20,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            detached = done.returncode == 0
            if not detached:
                _append(log_f, "[catreview] systemd-run --user failed (%s): %s\n"
                               "[catreview] starting undetached; restarting the "
                               "dashboard will kill this job.\n"
                        % (done.returncode,
                           done.stderr.decode("utf-8", "replace").strip()[:400]))
        except (OSError, subprocess.SubprocessError) as exc:
            _append(log_f, "[catreview] systemd-run unavailable (%s); starting "
                           "undetached.\n" % exc)

        if not detached:
            # Still start the work. start_new_session gives it its own session,
            # so it survives this process exiting, and its own process group,
            # so cancel can take the whole tree of dataloader workers.
            proc = subprocess.Popen(
                ["/bin/sh", "-c", inner], cwd=str(cwd) if cwd else None,
                env=run_env, start_new_session=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        rec["unit"] = ("%s.service" % unit) if detached else None
        rec["detached"] = detached

        # The pid of the wrapper shell, which is the head of the process group
        # cancel() signals. Detached, the user manager is the one who forked it
        # and is therefore the only one who knows; undetached, Popen already
        # told us. Either way it is read back promptly, because --collect means
        # a unit that exits at once is gone before it can be asked.
        pid = None
        if detached:
            deadline = time.time() + PID_WAIT_S
            while time.time() < deadline:
                pid = _unit_main_pid(rec["unit"])
                if pid:
                    break
                if self._finished_marker(rec):
                    break            # over already; nothing left to signal
                time.sleep(0.05)
        elif proc is not None:
            pid = proc.pid
        if pid:
            rec["pid"] = pid
            rec["starttime"] = _starttime(pid)
        self._write(rec)

    # -- stopping work ----------------------------------------------------
    def release(self, lane, job_id):
        """Give up a lane, but only if this job is the one holding it."""
        fd = self._mutex()
        try:
            p = self._lane_path(lane)
            try:
                if p.read_text(encoding="utf-8").strip() == job_id:
                    p.unlink()
            except OSError:
                pass
        finally:
            self._unmutex(fd)

    def cancel(self, job_id):
        """Signal the process GROUP, then stop the unit.

        The group, not the pid: ultralytics runs dataloader workers, and killing
        the wrapper shell alone leaves them reparented with the GPU still busy
        and the lane apparently free. The unit stop afterwards is unconditional
        for the same reason -- waiting on a pid has returned success with the
        training still running.
        """
        rec = self.get(job_id)
        if rec is None:
            raise JobError("no such job")
        if rec.get("state") != "running":
            return {"ok": False, "error": "that job is not running", "job": rec}
        rec["cancel_at"] = _utc()
        self._write(rec)

        pid = rec.get("pid")
        if pid and _starttime(pid) == rec.get("starttime"):
            for sig, grace in ((signal.SIGTERM, 8.0), (signal.SIGKILL, 2.0)):
                try:
                    os.killpg(os.getpgid(pid), sig)
                except (OSError, ProcessLookupError):
                    break
                deadline = time.time() + grace
                while time.time() < deadline:
                    if _starttime(pid) != rec.get("starttime"):
                        break
                    time.sleep(0.1)
                else:
                    continue
                break
        if rec.get("unit"):
            try:
                subprocess.run(["systemctl", "--user", "stop", rec["unit"]],
                               env=_user_bus_env(), timeout=15,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError):
                pass
        rec = self.get(job_id)
        if rec.get("state") == "running":         # settle it ourselves
            rec["state"] = "cancelled"
            rec["ended_at"] = _utc()
            self._write(rec)
        self.release(rec["lane"], job_id)
        return {"ok": True, "job": rec}

    def forget(self, job_id):
        """Delete one finished job's record and its log.

        Refuses a running job, and refuses one whose process group is still
        alive even though its own pid is gone -- that is exactly the shape of a
        trainer that outlived the shell that started it, and dropping the record
        would lose the only handle on it.
        """
        rec = self.get(job_id)
        if rec is None:
            raise JobError("no such job")
        if rec.get("state") == "running" or self.alive(rec):
            raise JobError("that job is still running; stop it first")
        pid = rec.get("pid")
        if pid:
            try:
                os.killpg(os.getpgid(pid), 0)
                raise JobError("that job's process group is still alive; "
                               "stop it first")
            except ProcessLookupError:
                pass
            except PermissionError:
                raise JobError("that job's process group is still alive; "
                               "stop it first")
            except OSError:
                pass
        d = self.dir_for(job_id)
        for name in ("job.json", "job.json.tmp", "log", "exit"):
            try:
                (d / name).unlink()
            except OSError:
                pass
        try:
            d.rmdir()
        except OSError as exc:
            if exc.errno != errno.ENOENT:
                raise JobError("could not remove the job directory")
        return {"ok": True}


def _append(path, text):
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)
    except OSError:
        pass


def _busy_sentence(lane, held):
    return ("An %s is already running (%s, started %s). There is one export "
            "directory, so one at a time, and it is not queued -- wait for it or "
            "stop it." % (lane, held["id"], held.get("started_at", "?")))


def _unit_main_pid(unit):
    """The pid the user manager forked for this unit, or None."""
    try:
        done = subprocess.run(["systemctl", "--user", "show",
                               "-p", "MainPID", "--value", unit],
                              env=_user_bus_env(), timeout=10,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        pid = int(done.stdout.decode("utf-8", "replace").strip())
    except ValueError:
        return None
    return pid or None


def _unit_state(unit):
    """What the user manager says about a unit, or None if it cannot be asked."""
    try:
        done = subprocess.run(["systemctl", "--user", "show",
                               "-p", "ActiveState", "--value", unit],
                              env=_user_bus_env(), timeout=10,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    state = done.stdout.decode("utf-8", "replace").strip()
    return state or None


# Whether the user manager is reachable cannot change while this process
# lives -- it is a property of the box and of how this unit was started -- but
# it is read on every poll of both pages, and at the 3s live rate that was 40
# forks a minute on the request thread to re-learn a constant. The negative is
# re-checked occasionally so a user manager that arrives late is noticed.
_DETACH_CACHE = {"at": 0.0, "value": None}
_DETACH_RETRY_S = 300.0


def can_detach():
    """Whether work started now would survive a restart of this service.

    Shown on both pages, because the answer decides whether an operator may
    restart the dashboard while a job is running.
    """
    now = time.monotonic()
    if _DETACH_CACHE["value"] is True:
        return True
    if (_DETACH_CACHE["value"] is False
            and now - _DETACH_CACHE["at"] < _DETACH_RETRY_S):
        return False
    _DETACH_CACHE["at"] = now
    _DETACH_CACHE["value"] = _can_detach_uncached()
    return _DETACH_CACHE["value"]


def _can_detach_uncached():
    try:
        done = subprocess.run(["systemctl", "--user", "is-system-running"],
                              env=_user_bus_env(), timeout=10,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    out = done.stdout.decode("utf-8", "replace").strip()
    return out in ("running", "degraded", "starting")
