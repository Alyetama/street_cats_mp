"""Image views: cached downscales for browsing, full resolution on demand.

Panoramic frames run to 11000x5500 equirectangular, so nothing is ever
served at native size unless explicitly requested. Three views exist:

  crop     the detection crop (from crop_path, else cut from the frame)
  context  a native-resolution window around the box with the box outlined
           — this is what makes an 88 px crop judgeable
  frame    the whole frame, downscaled, box outlined
"""
import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = 400_000_000   # 11000x5500 panos are legitimate here

# Breathing room added around a crop rectangle when the crop is cut from the
# frame. Shared with export.py so the training crop the reviewer corrected is
# framed exactly the way they saw it.
CROP_PAD_FRAC = 0.08

# One lock per cache key, not one lock for the whole renderer. The single
# global lock meant a 320px grid thumbnail queued behind a full 11000px
# panorama decode, which makes a 48-tile contact sheet arrive in waves. Two
# requests for the SAME view still serialise, which is the only case the lock
# was ever for; unrelated views now render concurrently.
_key_locks = {}
_key_locks_guard = threading.Lock()
_size_cache = {}
_size_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="catdash-prefetch")


def probe_size(path):
    """(w, h) from the JPEG header — no pixel decode. Cached per path+mtime."""
    try:
        st = os.stat(path)
    except OSError:
        return (None, None)
    k = (str(path), st.st_mtime, st.st_size)
    with _size_lock:
        hit = _size_cache.get(k)
    if hit:
        return hit
    try:
        with Image.open(path) as im:
            sz = im.size
    except Exception:
        sz = (None, None)
    with _size_lock:
        if len(_size_cache) > 20000:
            _size_cache.clear()
        _size_cache[k] = sz
    return sz


def _key(*parts):
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()


def _lock_for(key):
    with _key_locks_guard:
        lk = _key_locks.get(key)
        if lk is None:
            if len(_key_locks) > 4096:
                # dropping the map while a lock is held is safe: the holder
                # keeps its object, and a later waiter that gets a fresh lock
                # can at worst re-render into the same atomic os.replace
                _key_locks.clear()
            lk = _key_locks[key] = threading.Lock()
        return lk


def _cache_path(cache_dir, key):
    d = Path(cache_dir) / key[:2]
    d.mkdir(parents=True, exist_ok=True)
    return d / (key + ".jpg")


def _open_scaled(path, maxdim):
    """Open a JPEG with DCT-scaled decoding — decoding an 11000 px pano at
    1/8 scale is ~20x faster than a full decode plus resize."""
    im = Image.open(path)
    try:
        im.draft("RGB", (maxdim, maxdim))
    except Exception:
        pass
    im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > maxdim:
        s = maxdim / float(max(w, h))
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    return im


def _draw_box(im, box, src_size, colour=(255, 64, 0), width=None):
    if not box or None in box:
        return im
    sw, sh = src_size
    w, h = im.size
    sx, sy = w / float(sw), h / float(sh)
    x1, y1, x2, y2 = [float(v) for v in box]
    d = ImageDraw.Draw(im)
    lw = width or max(2, int(round(max(w, h) / 400.0)))
    d.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=colour, width=lw)
    return im


def _save(im, dest, quality):
    tmp = str(dest) + ".tmp%d" % os.getpid()
    im.save(tmp, "JPEG", quality=quality, optimize=False)
    os.replace(tmp, dest)


class Renderer:
    def __init__(self, cfg):
        self.cfg = cfg
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)

    # -- helpers --------------------------------------------------------
    def _src_size(self, task):
        w, h = task.get("width"), task.get("height")
        if w and h:
            return int(w), int(h)
        with Image.open(task["frame_path"]) as im:
            return im.size

    def _box(self, task):
        b = [task.get("x1"), task.get("y1"), task.get("x2"), task.get("y2")]
        return None if any(v is None for v in b) else [float(v) for v in b]

    def frame_maxdim(self, task):
        return self.cfg.pano_view_px if task.get("is_pano") else self.cfg.frame_view_px

    def context_window(self, task, pad_frac=None):
        """The source-pixel rectangle the context view shows: (x1, y1, x2, y2).

        The single definition of that window. ``context()`` cuts it and
        ``/api/crop_window`` publishes it, so the crop editor maps its handles
        back to source-frame coordinates from the server's arithmetic rather
        than a re-implementation of it that could drift.
        """
        pad_frac = float(self.cfg.context_pad_frac if pad_frac is None else pad_frac)
        W, H = self._src_size(task)
        box = self._box(task)
        if not box:
            return (0, 0, int(W), int(H)), (int(W), int(H))
        x1, y1, x2, y2 = box
        pad = pad_frac * max(x2 - x1, y2 - y1)
        return ((max(0, int(x1 - pad)), max(0, int(y1 - pad)),
                 min(int(W), int(x2 + pad)), min(int(H), int(y2 + pad))), (int(W), int(H)))

    # -- views ----------------------------------------------------------
    def crop(self, task, size=None, box=None):
        """The crop view.

        ``box`` is the reviewer-corrected rectangle in source-frame pixels.
        When it is given the crop is always cut from the frame, because a
        pre-cut ``crop_path`` file only ever holds the detector's rectangle.
        """
        size = int(size or self.cfg.crop_view_px)
        cp = task.get("crop_path")
        if box is not None:
            src = task["frame_path"]
        else:
            src = cp if (cp and os.path.exists(cp)) else task["frame_path"]
        mt = os.path.getmtime(src)
        key = _key("crop", task["cand_id"], src, mt, size,
                   "-" if box is None else ",".join(str(int(v)) for v in box))
        dest = _cache_path(self.cfg.cache_dir, key)
        if dest.exists():
            return dest
        with _lock_for(key):
            if dest.exists():
                return dest
            if box is None and src == cp:
                im = _open_scaled(src, size)
            else:
                box = self._box(task) if box is None else [float(v) for v in box]
                im = Image.open(src)
                im.draft("RGB", (im.size[0], im.size[1]))
                im = im.convert("RGB")
                if box:
                    x1, y1, x2, y2 = box
                    pad = CROP_PAD_FRAC * max(x2 - x1, y2 - y1)
                    im = im.crop((max(0, int(x1 - pad)), max(0, int(y1 - pad)),
                                  min(im.size[0], int(x2 + pad)), min(im.size[1], int(y2 + pad))))
                w, h = im.size
                if max(w, h) > size:
                    s = size / float(max(w, h))
                    im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
            _save(im, dest, self.cfg.jpeg_quality)
        return dest

    def context(self, task, pad_frac=None, maxdim=1400, draw_box=True):
        """Native-resolution window around the box, box outlined.

        ``draw_box=False`` gives the same window clean, which is what the crop
        editor draws its own handles on top of.
        """
        pad_frac = float(self.cfg.context_pad_frac if pad_frac is None else pad_frac)
        src = task["frame_path"]
        box = self._box(task)
        mt = os.path.getmtime(src)
        key = _key("ctx", task["cand_id"], src, mt, pad_frac, maxdim, bool(draw_box),
                   self._box(task))
        dest = _cache_path(self.cfg.cache_dir, key)
        if dest.exists():
            return dest
        with _lock_for(key):
            if dest.exists():
                return dest
            im = Image.open(src).convert("RGB")
            W, H = im.size
            if box:
                # one definition of the window, shared with /api/crop_window
                (cx1, cy1, cx2, cy2), _ = self.context_window(task, pad_frac)
                cx1, cy1 = max(0, min(cx1, W - 1)), max(0, min(cy1, H - 1))
                cx2, cy2 = max(cx1 + 1, min(cx2, W)), max(cy1 + 1, min(cy2, H))
                x1, y1, x2, y2 = box
                win = im.crop((cx1, cy1, cx2, cy2))
                if draw_box:
                    win = _draw_box(win, [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1],
                                    win.size, width=3)
            else:
                win = im
            w, h = win.size
            if max(w, h) > maxdim:
                s = maxdim / float(max(w, h))
                win = win.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
            _save(win, dest, self.cfg.jpeg_quality)
        return dest

    def frame(self, task, maxdim=None, draw_box=True):
        maxdim = int(maxdim or self.frame_maxdim(task))
        src = task["frame_path"]
        mt = os.path.getmtime(src)
        key = _key("frm", src, mt, maxdim, bool(draw_box),
                   task["cand_id"] if draw_box else "-",
                   self._box(task) if draw_box else "-")
        dest = _cache_path(self.cfg.cache_dir, key)
        if dest.exists():
            return dest
        with _lock_for(key):
            if dest.exists():
                return dest
            im = _open_scaled(src, maxdim)
            if draw_box:
                box = self._box(task)
                if box:
                    im = _draw_box(im, box, self._src_size(task))
            _save(im, dest, self.cfg.jpeg_quality)
        return dest

    # -- prefetch -------------------------------------------------------
    def prefetch(self, tasks, crop_size=None, context=True):
        """Warm views off the request thread.

        ``crop_size`` warms the grid thumbnail instead of the review-size crop,
        and ``context=False`` skips the expensive native-resolution window --
        grid triage never shows it, and warming 48 of them would read 48 full
        frames off the image drives for nothing.
        """
        def _warm(t):
            try:
                if t["task_type"] == "crop_label":
                    self.crop(t, crop_size)
                    if context:
                        self.context(t)
                else:
                    self.frame(t, draw_box=False)
            except Exception:
                pass
        for t in tasks:
            _pool.submit(_warm, t)

    def cache_stats(self):
        n = tot = 0
        for root, _dirs, files in os.walk(self.cfg.cache_dir):
            for f in files:
                if f.endswith(".jpg"):
                    n += 1
                    tot += os.path.getsize(os.path.join(root, f))
        return {"n_files": n, "bytes": tot, "dir": str(self.cfg.cache_dir)}
