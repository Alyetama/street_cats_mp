#!/bin/bash
# On the rented machine: build the Python the kit runs in, then fetch the
# pack, the DINOv3 weights and the first cat gate from expiring links,
# verify, unpack. Safe to run again: finished items are skipped.
# /workspace/.fetch.list has one line per item:
#   name <TAB> kind <TAB> sha256 or - <TAB> url
# kind: pack (a tar unpacked into /workspace/pack), hf (a tar unpacked into
# /workspace/hf/hub) or model (a tar unpacked into /workspace/models).
set -uo pipefail
cd /workspace
mkdir -p dl pack hf/hub models gate/runs gate/scores logs
set -a; . /workspace/gate.env; set +a
L=/workspace/.fetch.list
fail=0
V=/workspace/venv
if [ ! -e "$V/.ready" ]; then
  echo "[setup] python: building $V $(date -u +%H:%M:%S)"
  # the pinned versions need the prediction PC's Python (numpy 2.5 wants
  # 3.12 or newer); the image's own may be older, so fetch that Python
  PYV=${PYTHON_VERSION:-3.12}
  rm -rf "$V"
  if [ "$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)" = "$PYV" ]; then
    python -m venv "$V" 2>/dev/null || { pip install -q virtualenv && python -m virtualenv -q "$V"; }
  elif pip install -q uv && uv venv -q --seed --python "$PYV" "$V"; then
    :
  else
    echo "[setup] python: uv could not fetch Python $PYV, trying conda-forge"
    conda create -y -q -p /workspace/py -c conda-forge --override-channels "python=$PYV" \
      && /workspace/py/bin/python -m venv "$V"
  fi
  echo "[setup] python: $("$V/bin/python" -V 2>&1) in $V"
  "$V/bin/pip" install -q --upgrade pip
  if "$V/bin/pip" install -q --extra-index-url "$TORCH_INDEX" -r /workspace/kit/requirements.txt; then
    touch "$V/.ready"
  else echo "[setup] python: INSTALL FAILED"; fail=1; fi
fi
if [ -e "$V/.ready" ]; then
  "$V/bin/python" - <<'PY' || fail=1
import torch, transformers, PIL, numpy
ok = torch.cuda.is_available()
print('[setup] python: torch %s, transformers %s, Pillow %s, numpy %s, GPU %s'
      % (torch.__version__, transformers.__version__, PIL.__version__,
         numpy.__version__, torch.cuda.get_device_name(0) if ok else 'NOT VISIBLE'))
if not ok:
    print('[setup] python: THIS TORCH DOES NOT SEE THE GPU (the machine\'s driver '
          'may be older than this build needs). Set TORCH_INDEX in gate.env to a '
          'build the driver supports, remove /workspace/venv, run setup again.')
    raise SystemExit(1)
PY
fi
while IFS=$'\t' read -r name kind want url; do
  case "$kind" in
    pack)  out=/workspace/pack ;;
    hf)    out=/workspace/hf/hub ;;
    model) out=/workspace/models ;;
    *) echo "[setup] $name: unknown kind $kind"; fail=1; continue ;;
  esac
  dest=/workspace/dl/$name; mark=$out/.unpacked_$name
  if [ -e "$mark" ] && [ ! -e "$dest.part" ]; then echo "[setup] $name: already in place"; continue; fi
  echo "[setup] $name: downloading $(date -u +%H:%M:%S)"
  if ! curl -fL --retry 8 --retry-delay 5 --retry-all-errors -C - -o "$dest.part" "$url"; then
    echo "[setup] $name: DOWNLOAD FAILED"; fail=1; continue
  fi
  if [ "$want" != "-" ]; then
    echo "[setup] $name: checking sha256"
    got=$(sha256sum "$dest.part" | awk '{print $1}')
    if [ "$got" != "$want" ]; then echo "[setup] $name: SHA256 MISMATCH got $got"; fail=1; continue; fi
    echo "[setup] $name: sha256 ok"
  fi
  echo "[setup] $name: unpacking $(date -u +%H:%M:%S)"
  if tar -xf "$dest.part" -C "$out" --no-same-owner --no-same-permissions; then
    rm -f "$dest.part"; touch "$mark"
  else echo "[setup] $name: UNPACK FAILED"; fail=1; continue; fi
  echo "[setup] $name: done $(date -u +%H:%M:%S)"
done < "$L"
# the pack holds every crop its lists name
if [ "$fail" = 0 ]; then
  "$V/bin/python" - <<'PY' || fail=1
import json, os
pack = os.environ['PACK']
man = json.load(open(os.path.join(pack, 'manifest.json')))
bad = 0
for lst, sub in (('items.jsonl', ''), ('tests.jsonl', 'tests')):
    rows = [json.loads(l) for l in open(os.path.join(pack, lst)) if l.strip()]
    for f in man['framings']:
        have = set(os.listdir(os.path.join(pack, sub, f)))
        miss = sum(1 for r in rows if r['uid'] not in have)
        bad += miss
        print('[setup] pack: %s %s %d crops, %d missing' % (lst, f, len(rows), miss))
raise SystemExit(1 if bad else 0)
PY
fi
if [ "$fail" = 0 ]; then rm -f "$L"; touch /workspace/.setup_done; echo "[setup] ALL DONE"; else echo "[setup] FINISHED WITH FAILURES"; fi
df -h /workspace | tail -1
