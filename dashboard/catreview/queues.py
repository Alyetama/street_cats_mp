"""Load queue_<name>.parquet files from <ROOT>/data/candidates into the DB."""
import math
import os
import re
from pathlib import Path

import pyarrow.parquet as pq

from .contract import QUEUE_ALL, QUEUE_REQUIRED, TASK_TYPES
from .db import TASK_FIELDS

QUEUE_RE = re.compile(r"^queue_(?P<name>.+)\.parquet$")


def discover(queue_dir):
    out = []
    d = Path(queue_dir)
    if not d.exists():
        return out
    for p in sorted(d.glob("queue_*.parquet")):
        m = QUEUE_RE.match(p.name)
        if m:
            out.append((m.group("name"), p))
    return out


def _scalar(v):
    """pyarrow -> plain python, NaN -> None."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, bool):
        return int(v)
    return v


def read_queue(path):
    """Return (rows, report). Rows are dicts keyed by TASK_FIELDS (minus
    queue_name/rank_in_queue, which the caller fills)."""
    tbl = pq.read_table(path)
    present = set(tbl.column_names)
    missing_required = [c for c in QUEUE_REQUIRED if c not in present]
    if missing_required:
        raise ValueError("%s is missing required contract columns: %s"
                         % (path, missing_required))
    missing_optional = [c for c in QUEUE_ALL if c not in present]
    extra = sorted(present - set(QUEUE_ALL))
    cols = {c: tbl.column(c).to_pylist() for c in QUEUE_ALL if c in present}
    n = tbl.num_rows
    rows = []
    for i in range(n):
        r = {c: _scalar(cols[c][i]) for c in cols}
        for c in QUEUE_ALL:
            r.setdefault(c, None)
        if r["task_type"] not in TASK_TYPES:
            raise ValueError("row %d: task_type=%r not in %s" % (i, r["task_type"], list(TASK_TYPES)))
        if not r["seq"]:
            raise ValueError("row %d (cand_id=%s): seq is empty — every record must carry its "
                             "Mapillary sequence" % (i, r["cand_id"]))
        if r["task_type"] == "frame_boxes":
            r["det_idx"] = -1
            r["crop_path"] = None
            for k in ("x1", "y1", "x2", "y2"):
                r[k] = None
        r["det_idx"] = int(r["det_idx"]) if r["det_idx"] is not None else -1
        r["priority"] = float(r["priority"]) if r["priority"] is not None else 0.0
        rows.append(r)
    dupes = len(rows) - len({r["cand_id"] for r in rows})
    report = {"path": str(path), "n_rows": n, "missing_optional": missing_optional,
              "extra_columns": extra, "duplicate_cand_ids": dupes}
    return rows, report


def load_into(store, queue_dir, only=None):
    """Import every (or one named) queue parquet. Idempotent: refreshes the
    automated evidence on existing tasks and never touches human labels."""
    results = []
    for name, path in discover(queue_dir):
        if only and only != "all" and name != only:
            continue
        st = os.stat(path)
        rows, report = read_queue(path)
        rows.sort(key=lambda r: (-(r["priority"] or 0.0), r["cand_id"]))
        for i, r in enumerate(rows):
            r["queue_name"] = name
            r["rank_in_queue"] = i
            for f in TASK_FIELDS:
                r.setdefault(f, None)
        n = store.upsert_tasks(rows, name, path, st.st_mtime, st.st_size)
        # The parquet is authoritative: anything it no longer lists is dropped
        # (unless a human already labelled it). Without this an upsert-only
        # reload keeps serving candidates that were deliberately removed.
        n_pruned = store.prune_tasks(name, [r["cand_id"] for r in rows])
        report.update(queue_name=name, n_imported=n, n_pruned=n_pruned)
        results.append(report)
    return results
