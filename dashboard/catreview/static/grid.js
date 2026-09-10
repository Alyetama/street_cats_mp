// Grid triage — bulk crop_label review.
//
// Single-candidate review is the right tool for a judgement call and the wrong
// one for sixteen thousand candidates most of which are obviously not animals.
// This page puts a contact sheet on screen, lets a selection be swept out with
// the mouse or the arrow keys, and writes the whole selection with one key.
//
// Two things this page deliberately does NOT do:
//
//   * it shows no automated evidence. A confidence number beside every tile
//     turns "select the low ones, press n" into the machine's verdict with a
//     human signature on it, and the study's headline is how far human and
//     machine agree. The evidence is one keystroke away in the tile view.
//   * it does not batch database writes. Every tile in a sweep is its own
//     transaction and its own fsynced journal line, exactly like a single
//     decision, so a sweep that fails half way through keeps everything it
//     had already accepted.
//
// Labels written here carry view_used='grid' and a note naming the batch size,
// so the analysis can hold them apart from considered single-crop decisions.
const QUEUE = CR.qs('queue', 'all');
const POOL = CR.qs('source_pool', null);
const PAGE = 60;            // tiles held on the sheet
const REFILL_AT = 24;       // top the sheet up below this
const DENSITY = { s: 118, m: 158, l: 214 };

let tiles = [];             // tasks currently on the sheet
let sel = new Set();        // selected cand_ids
let cursor = 0;             // keyboard cursor index
let anchor = 0;             // shift-range anchor
let seen = new Set();       // resolved this session; never re-shown
let lastBatch = null;       // {ids, label} for undo
let session = { n: 0, byLabel: {}, skipped: 0, failed: 0, sweeps: 0 };
let stats = null;
let busy = false;
let caps = {};
let lb = { on: false, task: null, view: 0, shownAt: 0 };
const VIEWS = ['crop', 'context', 'frame'];

function $(id) { return document.getElementById(id); }
function sheet() { return $('sheet'); }
function ids() { return tiles.map(t => t.cand_id); }
function tileAt(i) { return tiles[i] || null; }

/* ── the sheet ─────────────────────────────────────────────────────────── */
function render() {
  const host = sheet();
  host.innerHTML = '';
  if (!tiles.length) {
    // an empty sheet is not proof the queue is finished: rows can be leased by
    // another reviewer or deferred by this one
    const left = stats && stats.n_remaining;
    host.innerHTML = '<div class="empty" style="grid-column:1/-1"><b>Nothing more to show</b>' +
      (left
        ? CH0(left) + ' crop task' + (left === 1 ? ' is' : 's are') + ' still unlabelled but ' +
          'not available right now — held by another reviewer, or deferred by you. ' +
          'Un-defer from crop review, or try another queue.'
        : 'Every crop task in this queue has a human label.') + '</div>';
    paint();
    return;
  }
  tiles.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'tile';
    b.dataset.c = t.cand_id;
    b.dataset.i = i;
    b.setAttribute('aria-pressed', 'false');
    b.setAttribute('aria-label', t.cand_id);
    const img = document.createElement('img');
    img.loading = 'lazy';
    img.decoding = 'async';
    img.draggable = false;      // otherwise a marquee drag becomes an image drag
    img.alt = '';
    img.src = t.urls.thumb || t.urls.crop;
    img.onerror = () => b.classList.add('broken');
    b.appendChild(img);
    const id = document.createElement('span');
    id.className = 'tile-id';
    id.textContent = t.cand_id;
    b.appendChild(id);
    const mk = document.createElement('span');
    mk.className = 'tile-mark';
    b.appendChild(mk);
    b.addEventListener('click', (e) => onTileClick(i, e));
    b.addEventListener('dblclick', (e) => { e.preventDefault(); openTile(i); });
    host.appendChild(b);
  });
  paint();
}

function paint() {
  const els = sheet().querySelectorAll('.tile');
  els.forEach((el, i) => {
    const on = sel.has(el.dataset.c);
    el.classList.toggle('sel', on);
    el.classList.toggle('cursor', i === cursor);
    el.setAttribute('aria-pressed', String(on));
  });
  const sc = $('selcount');
  sc.textContent = sel.size
    ? sel.size + ' of ' + tiles.length + ' selected'
    : tiles.length + ' on the sheet';
  sc.classList.toggle('armed', sel.size > 0);
  const total = Math.max(1, session.n);
  for (const l of CR.LABELS) {
    const c = caps[l];
    if (!c) continue;
    const n = session.byLabel[l] || 0;
    c.querySelector('.cap-n').textContent = n;
    c.querySelector('.cap-fill').style.height = (session.n ? 100 * n / total : 0) + '%';
  }
  if (caps._defer) caps._defer.querySelector('.cap-n').textContent = session.skipped || '';
  if (stats) {
    $('progress').textContent =
      CH0(stats.n_labeled) + ' / ' + CH0(stats.n_tasks) + ' labelled · ' +
      CH0(stats.n_remaining) + ' left';
  }
  $('sessline').textContent =
    session.n + ' this session in ' + session.sweeps +
    (session.sweeps === 1 ? ' sweep' : ' sweeps') +
    (session.skipped ? ' · ' + session.skipped + ' deferred' : '') +
    (session.failed ? ' · ' + session.failed + ' failed' : '');
}
function CH0(n) { return typeof n === 'number' ? n.toLocaleString('en-US') : (n || '?'); }

/* ── selection ─────────────────────────────────────────────────────────── */
function onTileClick(i, e) {
  // a click that was really the end of a marquee drag is not a click
  if (mqDragged) { mqDragged = false; return; }
  const t = tileAt(i);
  if (!t) return;
  if (e.shiftKey) {
    selectRange(anchor, i, !(e.ctrlKey || e.metaKey));
  } else if (e.ctrlKey || e.metaKey) {
    toggle(i); anchor = i;
  } else {
    // a plain click is "this one" -- the common case is correcting a sweep
    if (sel.size === 1 && sel.has(t.cand_id)) sel.clear();
    else { sel.clear(); sel.add(t.cand_id); }
    anchor = i;
  }
  cursor = i;
  paint();
}
function toggle(i) {
  const t = tileAt(i);
  if (!t) return;
  if (sel.has(t.cand_id)) sel.delete(t.cand_id); else sel.add(t.cand_id);
}
function selectRange(a, b, replace) {
  if (replace) sel.clear();
  const [lo, hi] = a <= b ? [a, b] : [b, a];
  for (let i = lo; i <= hi; i++) if (tiles[i]) sel.add(tiles[i].cand_id);
}
function columns() {
  const els = sheet().querySelectorAll('.tile');
  if (els.length < 2) return 1;
  const top = els[0].offsetTop;
  let n = 0;
  for (const el of els) { if (el.offsetTop !== top) break; n++; }
  return Math.max(1, n);
}
function moveCursor(d, extend) {
  if (!tiles.length) return;
  const next = Math.max(0, Math.min(tiles.length - 1, cursor + d));
  cursor = next;
  if (extend) selectRange(anchor, cursor, true); else anchor = cursor;
  const el = sheet().querySelector('.tile[data-i="' + cursor + '"]');
  if (el) el.scrollIntoView({ block: 'nearest' });
  paint();
}

/* ── marquee ───────────────────────────────────────────────────────────────
   Dragging across the sheet is how a contact sheet has always been worked, and
   on a full sheet there is no empty space to start the drag from -- so a drag
   may begin on a tile. It only becomes a marquee once the pointer has moved
   past a few pixels; below that it is still a click. */
const MQ_SLOP = 5;
let mq = null, mqDragged = false;
function marqueeDown(e) {
  if (e.button !== 0) return;
  const wrap = $('sheetwrap').getBoundingClientRect();
  mq = { x0: e.clientX - wrap.left, y0: e.clientY - wrap.top,
         add: e.shiftKey || e.ctrlKey || e.metaKey,
         base: new Set(sel), active: false };
  mqDragged = false;
}
function marqueeMove(e) {
  if (!mq) return;
  const wrap = $('sheetwrap').getBoundingClientRect();
  const x = e.clientX - wrap.left, y = e.clientY - wrap.top;
  if (!mq.active) {
    if (Math.abs(x - mq.x0) < MQ_SLOP && Math.abs(y - mq.y0) < MQ_SLOP) return;
    mq.active = true;
    mqDragged = true;
  }
  const box = { l: Math.min(mq.x0, x), t: Math.min(mq.y0, y),
                r: Math.max(mq.x0, x), b: Math.max(mq.y0, y) };
  const m = $('marquee');
  m.hidden = false;
  m.style.left = box.l + 'px'; m.style.top = box.t + 'px';
  m.style.width = (box.r - box.l) + 'px'; m.style.height = (box.b - box.t) + 'px';
  sel = new Set(mq.add ? mq.base : []);
  sheet().querySelectorAll('.tile').forEach(el => {
    const r = el.getBoundingClientRect();
    const l = r.left - wrap.left, t = r.top - wrap.top;
    if (l < box.r && l + r.width > box.l && t < box.b && t + r.height > box.t) {
      sel.add(el.dataset.c);
    }
  });
  paint();
}
function marqueeUp() {
  if (!mq) return;
  mq = null;
  $('marquee').hidden = true;
  paint();
}

/* ── the decision strip ────────────────────────────────────────────────── */
function buildStrip(hostId, onLabel, extra) {
  const bar = $(hostId);
  bar.innerHTML = '';
  const made = {};
  for (const l of CR.LABELS) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cap';
    b.style.setProperty('--c', CR.color(l));
    b.setAttribute('aria-label', CR.nice(l));
    b.innerHTML = '<span class="cap-fill" style="height:0"></span>' +
      '<span class="cap-top"><kbd>' + CR.KEYS[l] + '</kbd><span class="cap-n">0</span></span>' +
      '<span class="cap-name">' + CR.nice(l) + '</span>';
    b.onclick = () => onLabel(l);
    bar.appendChild(b);
    made[l] = b;
  }
  (extra || []).forEach(([key, name, fn]) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cap aux';
    b.innerHTML = '<span class="cap-top"><kbd>' + key + '</kbd><span class="cap-n"></span></span>' +
      '<span class="cap-name">' + name + '</span>';
    b.onclick = fn;
    bar.appendChild(b);
    made['_' + name] = b;
  });
  return made;
}

/* ── writes ────────────────────────────────────────────────────────────── */
function targets() {
  if (sel.size) return tiles.filter(t => sel.has(t.cand_id));
  const t = tileAt(cursor);
  return t ? [t] : [];
}

async function labelSelection(label) {
  if (busy || lb.on) return;
  const batch = targets();
  if (!batch.length) { CR.flash('Nothing selected'); return; }
  busy = true;
  const batchIds = batch.map(t => t.cand_id);
  const kept = tiles.filter(t => !sel.has(t.cand_id) && batchIds.indexOf(t.cand_id) < 0);
  // advance the sheet first, save behind it -- the reviewer never waits on the
  // database, and anything that fails to save is put back and said out loud
  tiles = kept;
  batchIds.forEach(c => seen.add(c));
  sel.clear();
  cursor = Math.min(cursor, Math.max(0, tiles.length - 1));
  anchor = cursor;
  render();
  try {
    const j = await CR.post('/api/label_batch', {
      items: batchIds.map(c => ({ cand_id: c, label: label })),
      annotator: CR.annotator(), queue: QUEUE, task_type: 'crop_label',
      source_pool: POOL || undefined, view_used: 'grid',
      refill: Math.max(0, PAGE - tiles.length), exclude: ids()
    });
    session.sweeps++;
    session.n += j.saved.length;
    session.byLabel[label] = (session.byLabel[label] || 0) + j.saved.length;
    lastBatch = { ids: j.saved.map(s => s.cand_id), label: label };
    if (j.failed.length) {
      session.failed += j.failed.length;
      j.failed.forEach(f => seen.delete(f.cand_id));
      CR.flash(j.failed.length + ' of ' + batchIds.length + ' did not save: ' +
        j.failed[0].error, 7000, true);
    }
    absorb(j.tasks);
    stats = j.stats;
    render();
    if (j.saved.length) {
      CR.flash('Labelled ' + j.saved.length + ' as ' + CR.nice(label) +
        ' — press z to withdraw the sweep', 6000);
    }
  } catch (e) {
    session.failed += batchIds.length;
    batchIds.forEach(c => seen.delete(c));
    tiles = batch.concat(tiles);
    render();
    CR.flash('Sweep failed, nothing was written: ' + e.message, 8000, true);
  } finally {
    busy = false;
    refill();
  }
}

async function deferSelection() {
  if (busy || lb.on) return;
  const batch = targets();
  if (!batch.length) { CR.flash('Nothing selected'); return; }
  busy = true;
  const batchIds = batch.map(t => t.cand_id);
  tiles = tiles.filter(t => batchIds.indexOf(t.cand_id) < 0);
  batchIds.forEach(c => seen.add(c));
  sel.clear();
  cursor = Math.min(cursor, Math.max(0, tiles.length - 1));
  render();
  try {
    const j = await CR.post('/api/skip', {
      cand_ids: batchIds, annotator: CR.annotator(), queue: QUEUE,
      task_type: 'crop_label', source_pool: POOL || undefined,
      lease_all: true, refill: Math.max(0, PAGE - tiles.length), exclude: ids()
    });
    session.skipped += batchIds.length;
    absorb(j.tasks); stats = j.stats; render();
    CR.flash('Deferred ' + batchIds.length + ' — they come back with "un-defer" in crop review');
  } catch (e) {
    CR.flash('Deferral not recorded: ' + e.message, 5000, true);
  } finally { busy = false; refill(); }
}

async function undoSweep() {
  if (busy || lb.on) return;
  if (!lastBatch || !lastBatch.ids.length) { CR.flash('No sweep to withdraw'); return; }
  busy = true;
  const b = lastBatch;
  lastBatch = null;
  try {
    const j = await CR.post('/api/undo_batch', {
      cand_ids: b.ids, annotator: CR.annotator(), queue: QUEUE, task_type: 'crop_label'
    });
    session.n = Math.max(0, session.n - j.removed.length);
    session.byLabel[b.label] = Math.max(0, (session.byLabel[b.label] || 0) - j.removed.length);
    session.sweeps = Math.max(0, session.sweeps - 1);
    j.removed.forEach(c => seen.delete(c));
    stats = j.stats;
    CR.flash('Withdrew ' + j.removed.length + ' labels; they are back in the queue');
    await load();
  } catch (e) {
    lastBatch = b;
    CR.flash('Could not withdraw: ' + e.message, 5000, true);
  } finally { busy = false; }
}

/* ── the tile view ─────────────────────────────────────────────────────────
   Grid triage is only honest if the doubtful tile can be looked at properly
   without leaving the sheet. A decision made in here goes through the single
   review path, with the view used and how long it took. */
function openTile(i) {
  const t = tileAt(i);
  if (!t) return;
  lb.on = true; lb.task = t; lb.view = 0; lb.shownAt = performance.now();
  cursor = i;
  $('lb').hidden = false;
  $('lbid').textContent = t.cand_id;
  $('lbfull').href = t.urls.frame_full;
  setLbView(0);
}
function setLbView(i) {
  lb.view = (i + VIEWS.length) % VIEWS.length;
  const name = VIEWS[lb.view], t = lb.task;
  const img = $('lbimg');
  img.src = t.urls[name] + (name === 'frame' ? '?w=' + t.view_maxdim : '');
  document.querySelectorAll('#lb .btn[data-lbview]').forEach(b =>
    b.classList.toggle('on', b.dataset.lbview === name));
}
function closeTile() { lb.on = false; $('lb').hidden = true; $('lbimg').removeAttribute('src'); }

async function labelOne(label) {
  const t = lb.task;
  if (!t) return;
  const dur = Math.round(performance.now() - lb.shownAt);
  const view = VIEWS[lb.view];
  closeTile();
  tiles = tiles.filter(x => x.cand_id !== t.cand_id);
  sel.delete(t.cand_id);
  seen.add(t.cand_id);
  cursor = Math.min(cursor, Math.max(0, tiles.length - 1));
  render();
  try {
    const j = await CR.post('/api/label', {
      cand_id: t.cand_id, label: label, annotator: CR.annotator(),
      duration_ms: dur, view_used: view, queue: QUEUE, task_type: 'crop_label',
      source_pool: POOL || undefined, note: 'inspected from grid triage',
      refill: Math.max(0, PAGE - tiles.length), exclude: ids()
    });
    session.n++;
    session.byLabel[label] = (session.byLabel[label] || 0) + 1;
    lastBatch = { ids: [t.cand_id], label: label };
    absorb(j.tasks); stats = j.stats; render();
  } catch (e) {
    session.failed++;
    seen.delete(t.cand_id);
    tiles.unshift(t); render();
    CR.flash('Save failed on ' + t.cand_id + ', put back: ' + e.message, 6000, true);
  }
}

/* ── loading ───────────────────────────────────────────────────────────── */
function absorb(list) {
  if (!list || !list.length) return;
  const held = new Set(ids());
  for (const t of list) {
    if (held.has(t.cand_id) || seen.has(t.cand_id)) continue;
    held.add(t.cand_id); tiles.push(t);
  }
}

let refilling = false;
let feed = null;                    // see crop_review.js: one watchdog per page

async function refillOnce() {
  const p = new URLSearchParams({
    queue: QUEUE, task_type: 'crop_label', n: String(PAGE - tiles.length),
    annotator: CR.annotator(), lease_all: '1', thumbs: '1'
  });
  if (POOL) p.set('source_pool', POOL);
  const ex = ids().concat([...seen].slice(-300));
  if (ex.length) p.set('exclude', ex.join(','));
  const j = await CR.api('/api/next?' + p.toString());
  absorb(j.tasks); stats = j.stats; render();
}

async function refill() {
  if (refilling || tiles.length >= REFILL_AT) return;
  refilling = true;
  let failed = false;
  try { await refillOnce(); } catch (e) { failed = true; }
  finally { refilling = false; }
  if (failed && feed) feed();
}

async function load() {
  const p = new URLSearchParams({
    queue: QUEUE, task_type: 'crop_label', n: String(PAGE),
    annotator: CR.annotator(), full_stats: '1', lease_all: '1', thumbs: '1'
  });
  if (POOL) p.set('source_pool', POOL);
  const ex = [...seen].slice(-300);
  if (ex.length) p.set('exclude', ex.join(','));
  const j = await CR.api('/api/next?' + p.toString());
  tiles = []; absorb(j.tasks); stats = j.stats;
  cursor = 0; anchor = 0; sel.clear();
  render();
}

function setDensity(d) {
  document.documentElement.style.setProperty('--tile', DENSITY[d] + 'px');
  localStorage.setItem('catdash_grid_density', d);
  document.querySelectorAll('.toolrow .btn[data-den]').forEach(b =>
    b.classList.toggle('on', b.dataset.den === d));
}

/* ── keyboard ──────────────────────────────────────────────────────────── */
const LABELKEY = {
  c: 'cat', d: 'dog', o: 'other_animal', n: 'not_animal', u: 'unsure',
  '1': 'cat', '2': 'dog', '3': 'other_animal', '4': 'not_animal', '5': 'unsure'
};

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.metaKey) return;
  const k = e.key.toLowerCase();

  if (lb.on) {
    if (k === 'escape') { closeTile(); e.preventDefault(); return; }
    if (k === 'f' || k === 'arrowright') { setLbView(lb.view + 1); e.preventDefault(); return; }
    if (k === 'arrowleft') { setLbView(lb.view - 1); e.preventDefault(); return; }
    if (LABELKEY[k]) { labelOne(LABELKEY[k]); e.preventDefault(); }
    return;
  }
  if (!$('help').hidden) {
    if (k === 'escape' || k === '?') { $('help').hidden = true; e.preventDefault(); }
    return;
  }
  if (e.ctrlKey && k === 'a') { sel = new Set(ids()); paint(); e.preventDefault(); return; }
  if (e.ctrlKey) return;

  if (k === '?') { $('help').hidden = false; e.preventDefault(); return; }
  if (k === 'escape') { sel.clear(); paint(); e.preventDefault(); return; }
  if (k === 'a') { sel = new Set(ids()); paint(); e.preventDefault(); return; }
  if (k === ' ') { toggle(cursor); anchor = cursor; paint(); e.preventDefault(); return; }
  if (k === 'enter') { openTile(cursor); e.preventDefault(); return; }
  if (k === 's') { deferSelection(); e.preventDefault(); return; }
  if (k === 'z') { undoSweep(); e.preventDefault(); return; }
  if (k === '[') { setDensity('s'); e.preventDefault(); return; }
  if (k === ']') { setDensity('l'); e.preventDefault(); return; }
  if (k.startsWith('arrow')) {
    const cols = columns();
    const d = { arrowleft: -1, arrowright: 1, arrowup: -cols, arrowdown: cols }[k];
    moveCursor(d, e.shiftKey);
    e.preventDefault(); return;
  }
  if (LABELKEY[k]) { labelSelection(LABELKEY[k]); e.preventDefault(); }
});

document.addEventListener('DOMContentLoaded', () => {
  if (!CR.requires(['sheet', 'sheetwrap', 'marquee', 'labelbar', 'lbbar', 'lb',
                    'selall', 'selnone', 'selcount', 'progress', 'sessline', 'help'])) return;
  caps = buildStrip('labelbar', labelSelection, [
    ['s', 'defer', deferSelection], ['z', 'undo sweep', undoSweep]]);
  buildStrip('lbbar', labelOne, []);
  setDensity(localStorage.getItem('catdash_grid_density') || 'm');
  document.querySelectorAll('.toolrow .btn[data-den]').forEach(b =>
    b.onclick = () => setDensity(b.dataset.den));
  document.querySelectorAll('#lb .btn[data-lbview]').forEach(b =>
    b.onclick = () => setLbView(VIEWS.indexOf(b.dataset.lbview)));
  $('selall').onclick = () => { sel = new Set(ids()); paint(); };
  $('selnone').onclick = () => { sel.clear(); paint(); };
  $('lbclose').onclick = closeTile;
  $('lb').addEventListener('click', e => { if (e.target.id === 'lb') closeTile(); });
  $('help').addEventListener('click', e => { if (e.target.id === 'help') $('help').hidden = true; });
  // hand the page's leases back when the tab closes, so a reviewer who simply
  // walked away does not keep sixty candidates out of everyone else's queue
  window.addEventListener('pagehide', () => {
    if (!tiles.length) return;
    const body = JSON.stringify({ cand_ids: ids(), annotator: CR.annotator() });
    if (navigator.sendBeacon) {
      navigator.sendBeacon('/api/release', new Blob([body], { type: 'application/json' }));
    } else {
      fetch('/api/release', { method: 'POST', body: body, keepalive: true,
                              headers: { 'Content-Type': 'application/json' } });
    }
  });

  const w = $('sheetwrap');
  w.addEventListener('mousedown', marqueeDown);
  window.addEventListener('mousemove', marqueeMove);
  window.addEventListener('mouseup', marqueeUp);
  // a sheet with tiles on it is topped up; an empty one is reloaded
  feed = CR.watchdog(() => (tiles.length ? refillOnce() : load()),
                     { label: 'the review queue' });
  feed();
});
