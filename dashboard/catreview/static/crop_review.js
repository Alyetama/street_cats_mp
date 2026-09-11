// crop_label review — keyboard driven, thousands of labels without the mouse.
//
// The picture advances the instant a key is pressed; the save goes out behind
// it. Two earlier behaviours made review feel broken and are still fixed here:
//
//  * skip was browser-only, so the deferred candidate stayed unlabelled at the
//    top of the priority order and the next server round-trip handed it right
//    back -- the same picture again. Skips are persisted server-side.
//  * a key pressed while a save was in flight was dropped silently, so a
//    labelled-looking frame was in fact unlabelled. Keys queue.
//
// New here: the crop rectangle itself can be corrected. A detector box that
// clips the animal, or frames the wrong thing entirely, no longer forces a
// choice between "unsure" and a bad training crop -- press `a`, drag the
// rectangle, and the correction is saved alongside the label in source-frame
// pixels. The export re-cuts the training image from the frame.
const VIEWS = ['crop', 'context', 'frame'];
const KEYMAP = {
  c: 'cat', d: 'dog', o: 'other_animal', n: 'not_animal', u: 'unsure',
  '1': 'cat', '2': 'dog', '3': 'other_animal', '4': 'not_animal', '5': 'unsure'
};
let QUEUE = CR.qs('queue', 'all');
let POOL = CR.qs('source_pool', null);

/* ── narrowing the queue ───────────────────────────────────────────────── */
// Held in the URL, not just in the page: a filtered queue is a thing a
// reviewer comes back to and a thing a supervisor sends someone a link to, and
// a reload that silently drops the filter hands them the wrong 16,000
// candidates.
const FILTER_KEYS = ['camera_type', 'iso3', 'stratum', 'siglip_top1',
                     'llm_verdict', 'min_box', 'max_box', 'min_siglip',
                     'max_siglip', 'min_llm_conf', 'is_pano'];
// The ones that select on what the machine already decided. Labels written
// while any of these is set carry a note saying so, because the study reports
// human-automated agreement and this is selection on the measured variable.
const AUTO_KEYS = ['llm_verdict', 'min_siglip', 'max_siglip', 'min_llm_conf',
                   'siglip_top1'];
const FILTERS = {};
FILTER_KEYS.forEach(k => { const v = CR.qs(k, null); if (v) FILTERS[k] = v; });

function activeFilters() {
  const out = {};
  Object.keys(FILTERS).forEach(k => {
    if (FILTERS[k] !== null && FILTERS[k] !== '' && FILTERS[k] !== 'all') {
      out[k] = FILTERS[k];
    }
  });
  return out;
}

// added to a GET
function withFilters(p) {
  const a = activeFilters();
  Object.keys(a).forEach(k => p.set(k, a[k]));
  return p;
}

// the provenance note on anything labelled under an automated-evidence filter
function filterNote() {
  const a = activeFilters();
  const auto = Object.keys(a).filter(k => AUTO_KEYS.includes(k));
  if (!auto.length) return undefined;
  return 'selected under automated-evidence filter: ' +
    auto.map(k => k + '=' + a[k]).join(', ');
}
const BUF_TARGET = 12;      // held client-side so a label never waits on a fetch
const BUF_LOW = 5;          // refill below this
const PREFETCH_CONTEXT = 2; // warm the slower context view for the next few
const MIN_SIDE = 4;         // matches db.MIN_CROP_SIDE_PX

let buf = [], view = 0, shownAt = 0;
let session = { n: 0, byLabel: {}, skipped: 0, failed: 0, adjusted: 0 };
let seen = new Set();       // shown-and-resolved this session; never re-shown
let inflight = 0, keyq = [], draining = false, refilling = false;
let lastStats = null;
let caps = {};              // label -> keycap element

function $(id) { return document.getElementById(id); }
function cur() { return buf[0] || null; }
function ids() { return buf.map(t => t.cand_id); }

/* The crop URL carries the reviewer's correction when there is one, so what
   they judge after adjusting is exactly what the export will cut. */
function cropUrl(t) {
  const b = t.crop_box;
  return t.urls.crop + (b ? '?box=' + [b.x1, b.y1, b.x2, b.y2].join(',') : '');
}

/* ── the decision strip ───────────────────────────────────────────────────
   Built once, then only its numbers and fills change: rebuilding it between
   candidates would risk the buttons moving, which is the one thing this
   screen must never do. No cap is ever pre-selected -- the human verdict has
   to be produced independently of the advisory panel. */
function buildStrip() {
  const bar = $('labelbar');
  bar.innerHTML = '';
  caps = {};
  for (const l of CR.LABELS) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cap';
    b.dataset.l = l;
    b.style.setProperty('--c', CR.color(l));
    b.setAttribute('aria-label', CR.nice(l));
    b.innerHTML =
      '<span class="cap-fill" style="height:0"></span>' +
      '<span class="cap-top"><kbd>' + CR.KEYS[l] + '</kbd>' +
      '<span class="cap-n">0</span></span>' +
      '<span class="cap-name">' + CR.nice(l) + '</span>';
    b.onclick = () => enqueue(l);
    bar.appendChild(b);
    caps[l] = b;
  }
  for (const [key, name, fn] of [['s', 'skip', skip], ['z', 'undo', undo]]) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cap aux';
    b.innerHTML =
      '<span class="cap-top"><kbd>' + key + '</kbd><span class="cap-n">' +
      (name === 'skip' ? '0' : '') + '</span></span>' +
      '<span class="cap-name">' + name + '</span>';
    b.onclick = fn;
    bar.appendChild(b);
    caps['_' + name] = b;
  }
}

function paintStrip() {
  const total = Math.max(1, session.n);
  for (const l of CR.LABELS) {
    const n = session.byLabel[l] || 0;
    const c = caps[l];
    if (!c) continue;
    c.querySelector('.cap-n').textContent = n;
    // the cap is its own histogram bar: share of this session's decisions
    c.querySelector('.cap-fill').style.height = (session.n ? (100 * n / total) : 0) + '%';
  }
  if (caps._skip) caps._skip.querySelector('.cap-n').textContent = session.skipped || '';
}

// `lit`, not `flash`. A cap wore the class `flash` for 150ms to light up as it
// was pressed, and CR._stackFlashes() -- which lays the toasts out -- selects
// `.flash` and writes style.bottom on everything it finds. A cap is
// position:relative, so the toast stacker was quietly giving a label button an
// inline `bottom` and shifting it a whole row up, where it stayed. It only
// started happening on every save when the undo toast began appearing inside
// that 150ms window.
function flashCap(l) {
  const c = caps[l];
  if (!c) return;
  c.classList.add('lit');
  setTimeout(() => c.classList.remove('lit'), 150);
}

/* ── views ─────────────────────────────────────────────────────────────── */
function setView(i) {
  view = (i + VIEWS.length) % VIEWS.length;
  const t = cur(); if (!t) return;
  const name = VIEWS[view];
  const st = $('imgstatus');
  const img = $('mainimg');
  // A failed or slow load used to leave the pane simply black, with nothing
  // to distinguish "still reading off a spinning disk" from "file is gone".
  const want = t.cand_id + '/' + name + '/' + (t.crop_box ? 'adj' : 'det');
  img.dataset.want = want;
  img.classList.add('loading');
  st.textContent = 'loading'; st.classList.remove('failed');
  img.onload = () => {
    if (img.dataset.want !== want) return;
    img.classList.remove('loading'); st.textContent = '';
    showDims(img);
  };
  img.onerror = () => {
    if (img.dataset.want !== want) return;
    img.classList.remove('loading');
    st.textContent = 'IMAGE FAILED'; st.classList.add('failed');
    CR.flash('Could not load the ' + name + ' view of ' + t.cand_id +
      (t.has_crop_file ? '' : ' (no cached crop; it is cut from the frame)'), 5000, true);
  };
  img.src = name === 'crop' ? cropUrl(t)
    : t.urls[name] + (name === 'frame' ? '?w=' + t.view_maxdim : '');
  document.querySelectorAll('.toolrow .btn[data-view]').forEach(b =>
    b.classList.toggle('on', b.dataset.view === name));
  $('fullres').href = t.urls.frame_full;
}

/* The well scales the image to fit, so the corner readout states the served
   pixel size and the magnification. A 6x view of an 85px crop must never be
   mistaken for detail that is actually there. */
function showDims(img) {
  const el = $('imgdims');
  if (adj.on || !img.naturalWidth) { el.hidden = true; return; }
  const z = Math.min(img.clientWidth / img.naturalWidth, img.clientHeight / img.naturalHeight);
  el.hidden = false;
  el.textContent = img.naturalWidth + ' × ' + img.naturalHeight + ' px' +
    (z >= 1.05 ? '\nshown ' + z.toFixed(1) + '× larger'
      : (z <= 0.95 ? '\nshown at ' + Math.round(z * 100) + '%' : ''));
}

function render() {
  const t = cur();
  $('imgdims').hidden = true;
  $('adjbadge').hidden = !(t && t.crop_box);
  $('adjust').disabled = !t;
  if (!t) {
    const im = $('mainimg');
    im.removeAttribute('src');
    im.title = '';                    // nothing to adjust once the queue is out
    im.hidden = true;                 // else the broken-image icon and alt text show
    $('well').classList.add('done');
    $('imgstatus').textContent = '';
    // Why the screen is empty. A filter that matches nothing is not the same
    // answer as a queue that is finished, and it used to be reported as the
    // latter -- "held by another reviewer or deferred by you" -- which sends
    // somebody looking for a problem that is not there.
    const nf = Object.keys(activeFilters()).length;
    const status = nf
      ? ('no candidate matches the ' + nf + (nf === 1 ? ' filter' : ' filters') +
         ' you have set. Widen them, or press clear in "narrow the queue".')
      : ((lastStats && lastStats.n_remaining)
         ? ('nothing more to show here — ' + lastStats.n_remaining +
            ' still unlabelled, held by another reviewer or deferred by you')
         : 'every task in this queue has a human label');
    CR.kv($('meta'), [
      ['status', status],
      ['filters', nf || null],
      ['deferred', (lastStats && lastStats.n_skipped) || null]]);
    $('adv').innerHTML = '<p class="note">Nothing to show.</p>';
    return;
  }
  $('mainimg').hidden = false;
  $('mainimg').title = 'Click to adjust the crop rectangle (a)';
  $('well').classList.remove('done');
  view = 0; setView(0); shownAt = performance.now();
  CR.kv($('meta'), [
    ['cand_id', t.cand_id], ['task', t.task_type], ['image_id', t.image_id],
    ['det_idx', t.det_idx], ['seq', t.seq], ['stratum', t.stratum],
    ['camera', t.camera_type], ['pano', t.is_pano ? 'yes' : 'no'],
    ['frame', (t.src_width || '?') + '×' + (t.src_height || '?')],
    ['box_px', CR.fmt(t.box_px, 1)], ['cell', t.cell], ['iso3', t.iso3],
    ['ts', t.ts], ['crop file', t.has_crop_file ? 'yes' : 'cut from frame'],
    ['crop', t.crop_box
      ? (t.crop_box.x2 - t.crop_box.x1) + '×' + (t.crop_box.y2 - t.crop_box.y1) +
        ' (corrected)'
      : null]
  ]);
  renderAdvisory(t.advisory || {});
  // warm the next few crops, and the slower context view for the next couple:
  // context decodes a full frame off a spinning disk, so cold it costs seconds
  buf.slice(1, 6).forEach(n => { const i = new Image(); i.src = n.urls.crop; });
  buf.slice(1, 1 + PREFETCH_CONTEXT).forEach(n => { const i = new Image(); i.src = n.urls.context; });
}

/* Probabilities get a bar as well as a number: a length is quicker to feel
   than a decimal is to read. The bars are amber, never a class hue, so the
   panel can never look like it is voting for one of the five labels. */
function renderAdvisory(a) {
  const host = $('adv');
  host.innerHTML = '';
  const rows = [
    ['siglip cat', a.siglip_cat, true],
    ['siglip top1 ' + (a.siglip_top1 ? '(' + a.siglip_top1 + ')' : ''), a.siglip_top1_p, true],
    ['llm ' + (a.llm_verdict ? '(' + a.llm_verdict + ')' : ''), a.llm_conf, true],
    ['priority', a.priority, false],
    ['source pool', a.source_pool, false],
    ['box px', a.box_px == null ? null : Math.round(a.box_px), false]
  ];
  let any = false;
  for (const [label, v, isProb] of rows) {
    if (v === null || v === undefined || v === '') continue;
    any = true;
    const h = document.createElement('div');
    h.className = 'micro';
    h.textContent = label;
    host.appendChild(h);
    if (isProb && typeof v === 'number') host.appendChild(CR.pbar(v));
    else {
      const d = document.createElement('div');
      d.className = 'pbar-val';
      d.style.margin = '2px 0 9px';
      d.textContent = typeof v === 'number' ? v.toFixed(3) : v;
      host.appendChild(d);
    }
  }
  if (!any) host.appendChild(Object.assign(document.createElement('p'),
    { className: 'note', textContent: 'This queue carries no machine evidence for the candidate.' }));
}

function setStats(s) {
  if (s) lastStats = s;
  s = lastStats;
  paintStrip();
  if (!s) return;
  paintCount(s);
  const tot = (s.n_tasks !== undefined) ? s.n_tasks : '?';
  let txt = CH0(s.n_labeled) + ' / ' + CH0(tot) + ' labelled · ' + CH0(s.n_remaining) + ' left';
  // With a filter on, the queue-wide "left" is not the number in front of the
  // reviewer. Quoting it alone read as 16,152 waiting while the screen was
  // empty, so the filtered count leads and the queue total follows it.
  if (s.n_matching !== undefined && s.n_matching !== null) {
    txt = CH0(s.n_matching) + ' left in this filter · ' + CH0(s.n_remaining) +
          ' in the whole queue';
  }
  if (inflight) txt += ' · saving ' + inflight;
  if (keyq.length) txt += ' · queued ' + keyq.length;
  $('progress').textContent = txt;
  CR.kv($('sess'), [
    ['decided', session.n],
    ['crops corrected', session.adjusted || null],
    ['skipped', session.skipped || null],
    ['deferred total', s.n_skipped || null],
    ['save failures', session.failed || null],
    ['buffer', buf.length],
    ['queue', QUEUE]
  ]);
}
function CH0(n) { return typeof n === 'number' ? n.toLocaleString('en-US') : n; }

/* ── buffer ────────────────────────────────────────────────────────────── */
// Merge a server batch into the buffer, dropping anything already held or
// already resolved this session. Even a stale server batch cannot re-show a
// candidate that has been dealt with.
function absorb(tasks) {
  if (!tasks || !tasks.length) return;
  const held = new Set(ids());
  for (const t of tasks) {
    if (held.has(t.cand_id) || seen.has(t.cand_id)) continue;
    held.add(t.cand_id); buf.push(t);
  }
}

// Set at start-up. One watchdog stands for "is there work on screen": with an
// empty buffer it loads the queue, with a low one it tops it up. A refill that
// failed used to raise a three-second toast and then drain into an empty well
// reading "every task in this queue has a human label" -- a false statement
// about the data, made because the server could not be reached.
let feed = null;

async function refillOnce() {
  const p = new URLSearchParams({
    queue: QUEUE, task_type: 'crop_label',
    n: String(BUF_TARGET), annotator: CR.annotator()
  });
  if (POOL) p.set('source_pool', POOL);
  withFilters(p);
  const ex = ids().concat([...seen].slice(-200));
  if (ex.length) p.set('exclude', ex.join(','));
  const j = await CR.api('/api/next?' + p.toString());
  absorb(j.tasks); setStats(j.stats);
  if (!cur()) render();
}

async function refill() {
  if (refilling || buf.length >= BUF_LOW) return;
  refilling = true;
  let failed = false;
  try { await refillOnce(); } catch (e) { failed = true; }
  finally { refilling = false; }
  // the banner, the backoff and the retry all live in the watchdog
  if (failed && feed) feed();
}

async function loadNext() {
  const p = new URLSearchParams({
    queue: QUEUE, task_type: 'crop_label',
    n: String(BUF_TARGET), annotator: CR.annotator(), full_stats: '1'
  });
  if (POOL) p.set('source_pool', POOL);
  withFilters(p);
  const j = await CR.api('/api/next?' + p.toString());
  buf = []; absorb(j.tasks); setStats(j.stats); render();
  paintCount(j.stats);
}

/* ── the filter panel ──────────────────────────────────────────────────── */
// charts.js is not loaded on this page, so CH.fmt is not available here.
function num(n) {
  return Number(n || 0).toLocaleString();
}

function fill(sel, rows, current, anyLabel) {
  if (!sel) return;
  sel.innerHTML = '';
  const any = document.createElement('option');
  any.value = 'all';
  any.textContent = anyLabel || 'any';
  sel.appendChild(any);
  (rows || []).forEach(r => {
    const o = document.createElement('option');
    // null is a real answer here: 12,839 candidates were never adjudicated,
    // and "not scored yet" is a set a reviewer legitimately wants
    o.value = r.value === null ? '__none__' : String(r.value);
    o.textContent = (r.value === null ? 'not scored' : String(r.value)) +
                    '  (' + num(r.n) + ')';
    sel.appendChild(o);
  });
  sel.value = current || 'all';
  if (sel.value !== (current || 'all')) sel.value = 'all';   // stale option
}

function paintCount(stats) {
  const el = $('f-count');
  if (!el || !$('f-clear')) return;
  const a = activeFilters();
  const n = Object.keys(a).length;
  $('f-clear').hidden = !n;
  if (!n) { el.textContent = 'Every candidate in this queue.'; return; }
  const m = stats && stats.n_matching;
  el.textContent = (m === undefined || m === null)
    ? n + (n === 1 ? ' filter active.' : ' filters active.')
    : num(m) + (m === 1 ? ' candidate matches' : ' candidates match') +
      ' · ' + n + (n === 1 ? ' filter' : ' filters');
}

// The filter is in the URL, so a reload and a shared link both keep it.
// replaceState, not pushState: narrowing the queue is not a page the back
// button should have to walk back through candidate by candidate.
function syncUrl() {
  const p = new URLSearchParams();
  if (QUEUE && QUEUE !== 'all') p.set('queue', QUEUE);
  if (POOL) p.set('source_pool', POOL);
  const a = activeFilters();
  Object.keys(a).forEach(k => p.set(k, a[k]));
  const q = p.toString();
  history.replaceState(null, '', location.pathname + (q ? '?' + q : ''));
}

async function onFilterChange(key, value) {
  if (key === 'queue') { QUEUE = value || 'all'; }
  else if (key === 'source_pool') { POOL = (value && value !== 'all') ? value : null; }
  else if (!value || value === 'all' || value === '') { delete FILTERS[key]; }
  else { FILTERS[key] = value; }
  syncUrl();
  seen.clear();                 // a different queue is not the same "already shown"
  buf = [];
  try { await loadNext(); } catch (e) { if (feed) feed(); }
  if (key === 'queue') loadFilterOptions();   // the counts are queue-scoped
  paintCount(lastStats);
}

async function loadFilterOptions() {
  let o;
  try {
    o = await CR.api('/api/filter_options?task_type=crop_label&queue=' +
                     encodeURIComponent(QUEUE || 'all'));
  } catch (e) {
    // Silence here is how the panel came up empty and said nothing about it.
    // The page still reviews without filters, so this is not fatal -- but it
    // has to be visible, or the next stale asset is another silent blank.
    const c = $('f-count');
    if (c) c.textContent = 'The filter options could not be loaded. Reload the page; ' +
                           'if it persists the queue still works unfiltered.';
    return;
  }
  fill($('f-queue'), o.queue_name, QUEUE, 'all queues');
  fill($('f-pool'), o.source_pool, POOL, 'any pool');
  fill($('f-cam'), o.camera_type, FILTERS.camera_type);
  fill($('f-iso'), o.iso3, FILTERS.iso3);
  fill($('f-llm'), o.llm_verdict, FILTERS.llm_verdict);
  const r = o.ranges || {};
  const box = $('f-box');
  if (box && r.box_hi) {
    box.max = String(Math.ceil(r.box_hi));
    box.title = 'Boxes in this queue run from ' + Math.floor(r.box_lo) + ' to ' +
                Math.ceil(r.box_hi) + ' px. ' + box.title.trim();
  }
  if (FILTERS.min_box) box.value = FILTERS.min_box;
  if (FILTERS.min_siglip) $('f-sig').value = FILTERS.min_siglip;
  // an automated filter arriving from a link should not be hidden in a
  // collapsed section the reviewer never opens
  if (Object.keys(activeFilters()).some(k => AUTO_KEYS.includes(k))) {
    $('f-adv').open = true;
  }
  paintCount(lastStats);
}

function wireFilters() {
  // The panel is an aid. A page served without it must still review.
  if (!$('filters') || !$('f-clear')) return;
  document.querySelectorAll('#filters [data-filter]').forEach(el => {
    const key = el.dataset.filter;
    const ev = el.tagName === 'SELECT' ? 'change' : 'change';
    el.addEventListener(ev, () => onFilterChange(key, el.value));
  });
  $('f-clear').addEventListener('click', () => {
    FILTER_KEYS.forEach(k => delete FILTERS[k]);
    document.querySelectorAll('#filters [data-filter]').forEach(el => {
      if (el.tagName === 'SELECT') { if (!['queue', 'source_pool'].includes(el.dataset.filter)) el.value = 'all'; }
      else el.value = '';
    });
    onFilterChange('__cleared__', null);
  });
  loadFilterOptions();
}

/* ── writes ────────────────────────────────────────────────────────────── */
// Advance now, save behind. The reviewer never waits on the database, and a
// failed save is surfaced loudly and the candidate re-queued rather than lost.
function submit(label) {
  const t = cur();
  if (!t) return;
  const dur = Math.round(performance.now() - shownAt);
  const viewUsed = VIEWS[view];
  buf.shift(); seen.add(t.cand_id);
  session.n++; session.byLabel[label] = (session.byLabel[label] || 0) + 1;
  if (t.crop_box) session.adjusted++;
  if (lastStats) { lastStats.n_labeled++; lastStats.n_remaining--; }
  flashCap(label);
  render();
  inflight++; setStats();
  const need = buf.length < BUF_LOW ? BUF_TARGET : 0;
  CR.post('/api/label', {
    cand_id: t.cand_id, label: label, annotator: CR.annotator(),
    duration_ms: dur, view_used: viewUsed, queue: QUEUE,
    task_type: 'crop_label', source_pool: POOL || undefined,
    crop_box: t.crop_box || undefined,
    note: filterNote(),
    refill: need, exclude: ids(),
    ...activeFilters()
  })
    .then(j => {
      absorb(j.tasks); setStats(j.stats); if (!cur()) render();
      // Offered only once the write has actually landed. Offering it on the
      // keystroke would put an Undo button on a save that may still fail, and
      // the failure path below re-queues the candidate anyway.
      offerUndo(t, label);
    })
    .catch(e => {
      // put it back so the label is never silently lost
      session.failed++; session.n = Math.max(0, session.n - 1);
      session.byLabel[label] = Math.max(0, (session.byLabel[label] || 1) - 1);
      if (t.crop_box) session.adjusted = Math.max(0, session.adjusted - 1);
      seen.delete(t.cand_id); buf.unshift(t);
      CR.flash('Save failed on ' + t.cand_id + ', re-queued: ' + e.message, 6000, true);
      render();
    })
    .finally(() => { inflight--; setStats(); refill(); });
}

// A skip is recorded server-side, so the deferred candidate does not come
// straight back at the top of the priority order.
function skip() {
  const t = cur();
  if (!t) return;
  buf.shift(); seen.add(t.cand_id); session.skipped++;
  render();
  inflight++; setStats();
  const need = buf.length < BUF_LOW ? BUF_TARGET : 0;
  CR.post('/api/skip', {
    cand_id: t.cand_id, annotator: CR.annotator(),
    queue: QUEUE, task_type: 'crop_label',
    source_pool: POOL || undefined,
    refill: need, exclude: ids(),
    ...activeFilters()
  })
    .then(j => { absorb(j.tasks); setStats(j.stats); if (!cur()) render(); })
    .catch(e => { CR.flash('Skip not recorded: ' + e.message, 4000, true); })
    .finally(() => { inflight--; setStats(); refill(); });
}

// Keys pressed faster than the UI can settle are queued, never dropped.
function enqueue(label) {
  if (adj.on) return;
  keyq.push(label); setStats();
  if (draining) return;
  draining = true;
  const step = () => {
    const l = keyq.shift();
    if (l === undefined) { draining = false; setStats(); return; }
    submit(l);
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* ── take it back ──────────────────────────────────────────────────────── */
// Toasts currently offering an undo, by candidate. `z` withdraws the most
// recent annotation through /api/undo, which may well be one of these -- so it
// takes that toast down rather than leaving a button pointed at a row that is
// no longer there.
const undoToasts = new Map();

function dropUndoToast(candId) {
  const t = undoToasts.get(candId);
  if (t) { undoToasts.delete(candId); t.dismiss(); }
}

// Undo a SPECIFIC annotation, not "the last one".
//
// /api/undo withdraws the most recent label this reviewer wrote, which is the
// right thing for the `z` key and the wrong thing for a stack of toasts: click
// the oldest of three and it would withdraw the newest. DELETE
// /api/label/<cand_id> names the row, and the server checks it belongs to the
// caller before removing it.
async function withdraw(t, label) {
  undoToasts.delete(t.cand_id);
  try {
    await CR.api('/api/label/' + encodeURIComponent(t.cand_id) +
                 '?queue=' + encodeURIComponent(QUEUE || ''), { method: 'DELETE' });
  } catch (e) {
    // 404 is not a failure worth shouting about: `z` reached the same row
    // first, and it is already withdrawn.
    if (e && e.status === 404) { CR.flash('Already undone'); return; }
    CR.flash('Could not undo ' + t.cand_id + ': ' + e.message, 5000, true);
    return;
  }
  // mirror of what submit() counted, so the strip and the session total agree
  session.n = Math.max(0, session.n - 1);
  if (session.byLabel[label]) session.byLabel[label] -= 1;
  if (t.crop_box) session.adjusted = Math.max(0, session.adjusted - 1);
  if (lastStats) { lastStats.n_labeled--; lastStats.n_remaining++; }
  seen.delete(t.cand_id);
  buf.unshift(t);
  setStats(); render();
  CR.flash('Undone: ' + t.cand_id + ' is back at the front of the queue');
}

function offerUndo(t, label) {
  // Relabelling the same candidate would otherwise leave the first toast in
  // place with nothing able to dismiss it, still offering to undo a label that
  // has already been replaced.
  dropUndoToast(t.cand_id);
  const toast = CR.actionToast({
    text: 'Saved ' + CR.nice(label) + ' · ' + t.cand_id,
    // the exact URL the crop view used, corrected rectangle and all, so the
    // browser almost always has it already
    thumb: cropUrl(t),
    action: 'Undo',
    ms: 5000,
    onAction: () => withdraw(t, label)
  });
  undoToasts.set(t.cand_id, toast);
}

async function undo() {
  try {
    // scoped: `z` here must not reach a frame annotation from earlier in the session
    const j = await CR.post('/api/undo', {
      annotator: CR.annotator(), queue: QUEUE, task_type: 'crop_label' });
    session.n = Math.max(0, session.n - 1);
    // ...and take it off the keycap it was counted on, or the strip disagrees
    // with the session total sitting next to it
    if (j.saved_label && session.byLabel[j.saved_label]) {
      session.byLabel[j.saved_label] -= 1;
    }
    if (j.task && j.task.crop_box) session.adjusted = Math.max(0, session.adjusted - 1);
    seen.delete(j.cand_id);
    if (lastStats) { lastStats.n_labeled--; lastStats.n_remaining++; }
    buf.unshift(j.task); setStats(j.stats); render();
    dropUndoToast(j.cand_id);
    CR.flash('Undone: ' + j.cand_id + ' is back at the front of the queue');
  } catch (e) { CR.flash('Nothing to undo'); }
}

async function unskip() {
  try {
    const j = await CR.post('/api/unskip', { annotator: CR.annotator() });
    session.skipped = 0;
    // `seen` is the client's own "never show me this again" set, and every
    // deferral was added to it. Clearing the skips server-side achieved
    // nothing while this set still filtered them out of every batch.
    seen.clear();
    CR.flash('Deferred candidates returned to the queue');
    await loadNext();
    if (!cur()) CR.flash('Nothing came back — there were no deferrals to return', 4000);
  } catch (e) { CR.flash('Could not clear skips: ' + e.message, 4000, true); }
}

/* ── crop adjuster ─────────────────────────────────────────────────────────
   Three editing surfaces, because the two jobs are different. Trimming an
   edge off a crop that is nearly right wants the crop itself, at native
   resolution, where one screen pixel is one source pixel. Finding an animal
   the detector missed by a mile wants the whole frame. The context window
   sits between them and stays the default.

     crop        the crop as the reviewer was judging it (its own 8% padding)
     context     a native-resolution window around the detection (+/-3x box)
     full frame  the entire image, downscaled for browsing

   Whatever the surface, the rectangle is stored in SOURCE-frame pixels. Where
   the surface sits in the frame comes from /api/crop_window, which is the same
   arithmetic the renderer cuts with, so the two cannot drift apart -- and the
   readout names the surface and its precision, because a handle dragged on a
   2400px view of an 11000px panorama moves in ~4.6 source pixels at a time.

   `f` cycles the surfaces; `[` and `]` still widen and tighten continuously. */
const ADJ_SURFACES = ['crop', 'context', 'frame'];
const adj = {
  on: false, opening: false, surface: 'context', pad: null, win: null, src: null,
  box: null, det: null, img: null, drag: null, hoverH: null, cand: null
};

/* Whichever view is on screen is the one to edit on: the reviewer is looking
   at the crop when they decide the crop is wrong. */
function viewSurface() {
  return ADJ_SURFACES.indexOf(VIEWS[view]) >= 0 ? VIEWS[view] : undefined;
}

/* The lit "adjust from" button is the surface being edited. It used to be the
   crop button whatever the surface, because opening was hard-coded to light
   it — so opening on the full frame said "crop". */
function syncOpenButtons(on) {
  document.querySelectorAll('.toolrow .btn[data-open]').forEach(b =>
    b.classList.toggle('on', !!on && b.dataset.open === adj.surface));
}

/* Canvas takes colours, not var(). Resolve each token once: the old ink-3 grey
   was left behind in here when the theme was re-stepped, and was no longer a
   colour this app owns. drawAdjust runs on every drag frame, so the lookup is
   memoised rather than repeated sixty times a second. */
const PEN = {};
function pen(name, fallback) {
  if (PEN[name] === undefined) PEN[name] = CR.tok(name, fallback);
  return PEN[name];
}

function well() { return $('well'); }
function cvs() { return $('cropcv'); }

function fitParams() {
  const c = cvs();
  const iw = adj.img.naturalWidth, ih = adj.img.naturalHeight;
  const cw = c.clientWidth, ch = c.clientHeight;
  const z = Math.min(cw / iw, ch / ih);
  return {
    z: z, ox: (cw - iw * z) / 2, oy: (ch - ih * z) / 2,
    k: iw / (adj.win[2] - adj.win[0])            // image px per source px
  };
}
function s2c(x, y) {
  const p = fitParams();
  return [(x - adj.win[0]) * p.k * p.z + p.ox, (y - adj.win[1]) * p.k * p.z + p.oy];
}
function c2s(cx, cy) {
  const p = fitParams();
  return [(cx - p.ox) / (p.k * p.z) + adj.win[0], (cy - p.oy) / (p.k * p.z) + adj.win[1]];
}

const HANDLES = [['nw', 0, 0], ['n', .5, 0], ['ne', 1, 0], ['e', 1, .5],
                 ['se', 1, 1], ['s', .5, 1], ['sw', 0, 1], ['w', 0, .5]];
const CURSORS = { nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize',
                  n: 'ns-resize', s: 'ns-resize', e: 'ew-resize', w: 'ew-resize' };

function handlePoints() {
  const [ax, ay] = s2c(adj.box.x1, adj.box.y1);
  const [bx, by] = s2c(adj.box.x2, adj.box.y2);
  return HANDLES.map(([id, fx, fy]) => ({ id, x: ax + (bx - ax) * fx, y: ay + (by - ay) * fy }));
}

function hitHandle(cx, cy) {
  for (const h of handlePoints()) {
    if (Math.abs(h.x - cx) <= 9 && Math.abs(h.y - cy) <= 9) return h.id;
  }
  return null;
}

function drawAdjust() {
  const c = cvs(), g = c.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, c.clientWidth, c.clientHeight);
  if (!adj.img) return;
  const p = fitParams();
  g.drawImage(adj.img, p.ox, p.oy, adj.img.naturalWidth * p.z, adj.img.naturalHeight * p.z);

  const [ax, ay] = s2c(adj.box.x1, adj.box.y1);
  const [bx, by] = s2c(adj.box.x2, adj.box.y2);
  const W = c.clientWidth, H = c.clientHeight;

  // everything outside the rectangle is dimmed, so the crop reads as a crop
  g.fillStyle = 'rgba(5,7,10,0.62)';
  g.fillRect(0, 0, W, Math.max(0, ay));
  g.fillRect(0, by, W, Math.max(0, H - by));
  g.fillRect(0, ay, Math.max(0, ax), Math.max(0, by - ay));
  g.fillRect(bx, ay, Math.max(0, W - bx), Math.max(0, by - ay));

  // the detector's original rectangle stays visible as a dashed outline, so
  // the reviewer can always see what they changed
  if (adj.det) {
    const [dx1, dy1] = s2c(adj.det[0], adj.det[1]);
    const [dx2, dy2] = s2c(adj.det[2], adj.det[3]);
    g.setLineDash([5, 4]); g.lineWidth = 1; g.strokeStyle = pen('ink-3', '#979fab');
    g.strokeRect(dx1, dy1, dx2 - dx1, dy2 - dy1);
    g.setLineDash([]);
  }

  g.lineWidth = 2; g.strokeStyle = pen('acc', '#f0a53a');
  g.strokeRect(ax, ay, bx - ax, by - ay);
  for (const h of handlePoints()) {
    g.fillStyle = pen('acc', '#f0a53a');
    g.fillRect(h.x - 4, h.y - 4, 8, 8);
    g.strokeStyle = pen('well', '#05070a'); g.lineWidth = 1;
    g.strokeRect(h.x - 4, h.y - 4, 8, 8);
  }

  // one screen pixel is this many source pixels -- on a downscaled full frame
  // a handle cannot land more precisely than that, and saying so beats an
  // editor that looks more exact than it is
  const srcPerPx = 1 / (fitParams().k * fitParams().z);
  $('adjread').textContent =
    (adj.box.x2 - adj.box.x1) + ' × ' + (adj.box.y2 - adj.box.y1) + ' px\n' +
    'at ' + adj.box.x1 + ', ' + adj.box.y1 + '\n' +
    'on the ' + (adj.surface === 'frame' ? 'full frame'
      : adj.surface === 'crop' ? 'crop' : 'context ±' + adj.pad + '× box') + '\n' +
    (srcPerPx >= 1.15 ? '1 screen px ≈ ' + srcPerPx.toFixed(1) + ' source px'
                      : 'native resolution');
}

function sizeCanvas() {
  const c = cvs(), w = well();
  const dpr = window.devicePixelRatio || 1;
  // The editor's toolbar is an overlay pinned to the bottom of the well, so a
  // canvas the full height of the well puts its lowest handles underneath it
  // and they cannot be grabbed at all -- worst on the crop surface, where the
  // rectangle fills the frame. Give the canvas only the space above the bar.
  const bar = $('adjbar');
  const barH = (bar && !bar.hidden) ? bar.offsetHeight : 0;
  const h = Math.max(80, w.clientHeight - barH);
  c.style.width = w.clientWidth + 'px';
  c.style.height = h + 'px';
  c.style.top = '0px';
  c.style.bottom = 'auto';
  c.width = Math.round(w.clientWidth * dpr);
  c.height = Math.round(h * dpr);
}

function clampBox(b) {
  const [W, H] = adj.src;
  let { x1, y1, x2, y2 } = b;
  x1 = Math.round(Math.max(0, Math.min(x1, W - MIN_SIDE)));
  y1 = Math.round(Math.max(0, Math.min(y1, H - MIN_SIDE)));
  x2 = Math.round(Math.min(W, Math.max(x2, x1 + MIN_SIDE)));
  y2 = Math.round(Math.min(H, Math.max(y2, y1 + MIN_SIDE)));
  return { x1, y1, x2, y2 };
}

/* Load one editing surface: its window in source pixels, and the picture to
   draw it on. Both come from the server so they cannot disagree. */
async function loadWindow(pad, surface) {
  const t = cur();
  surface = surface || adj.surface || 'context';
  const q = new URLSearchParams();
  if (surface === 'frame') q.set('surface', 'frame');
  else q.set('pad', String(pad != null ? pad
    : (surface === 'crop' ? (t.crop_pad_frac != null ? t.crop_pad_frac : 0.08)
                          : (t.context_pad_frac != null ? t.context_pad_frac : 3))));
  const j = await CR.api('/api/crop_window/' + encodeURIComponent(t.cand_id) + '?' + q);
  adj.surface = surface;
  adj.pad = j.pad_frac;
  adj.win = j.window;
  adj.src = j.src;
  adj.det = j.det_box;
  const src = surface === 'frame'
    ? t.urls.frame + '?box=0&w=' + (t.view_maxdim || 1600)
    : t.urls.context + '?box=0&w=1400&pad=' + adj.pad;
  await new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => { adj.img = im; res(); };
    im.onerror = () => rej(new Error('the ' + surface + ' view would not load'));
    im.src = src;
  });
  document.querySelectorAll('#adjbar .btn[data-surface]').forEach(b =>
    b.classList.toggle('on', b.dataset.surface === adj.surface));
  syncOpenButtons(adj.on || adj.opening);
}

async function setSurface(surface) {
  if (!adj.on || surface === adj.surface) return;
  const keep = adj.box;                       // the rectangle survives the switch
  $('imgstatus').textContent = 'loading';
  try {
    await loadWindow(null, surface);
    adj.box = clampBox(keep);
    $('imgstatus').textContent = '';
    sizeCanvas();
    drawAdjust();
  } catch (e) {
    $('imgstatus').textContent = '';
    CR.flash('Could not open the ' + surface + ' view: ' + e.message, 4000, true);
  }
}

async function enterAdjust(surface) {
  const t = cur();
  if (!t) return;
  if (adj.on) { if (surface) setSurface(surface); return; }
  // the picture is one click away from here, and a click is easy to fire
  // twice: the second must not open a second editor over the first
  if (adj.opening) return;
  adj.opening = true;
  // an explicit surface wins; otherwise pick up wherever this reviewer left off
  adj.surface = surface || localStorage.getItem('catdash_adj_surface') || 'context';
  if (ADJ_SURFACES.indexOf(adj.surface) < 0) adj.surface = 'context';
  syncOpenButtons(true);
  $('imgstatus').textContent = 'opening';
  try {
    await loadWindow(null, adj.surface);
  } catch (e) {
    adj.opening = false;
    syncOpenButtons(false);
    $('imgstatus').textContent = '';
    CR.flash('Cannot adjust this crop: ' + e.message, 4000, true);
    return;
  }
  adj.opening = false;
  $('imgstatus').textContent = '';
  adj.cand = t.cand_id;
  adj.box = t.crop_box ? Object.assign({}, t.crop_box)
    : (adj.det ? { x1: Math.round(adj.det[0]), y1: Math.round(adj.det[1]),
                   x2: Math.round(adj.det[2]), y2: Math.round(adj.det[3]) }
               : defaultBox());
  adj.box = clampBox(adj.box);
  adj.on = true;
  well().classList.add('editing');
  $('mainimg').style.visibility = 'hidden';
  $('adjbar').hidden = false;      // before sizeCanvas: its height is subtracted
  cvs().hidden = false;
  $('imgdims').hidden = true;
  $('adjread').hidden = false;
  $('adjbadge').hidden = true;
  sizeCanvas();
  drawAdjust();
}

// A task with no detector box still gets a starting rectangle: the middle of
// the frame, a quarter of its short side.
function defaultBox() {
  const [W, H] = adj.src;
  const s = Math.round(Math.min(W, H) * 0.25);
  return { x1: Math.round(W / 2 - s / 2), y1: Math.round(H / 2 - s / 2),
           x2: Math.round(W / 2 + s / 2), y2: Math.round(H / 2 + s / 2) };
}

function exitAdjust() {
  adj.on = false; adj.drag = null; adj.img = null;
  well().classList.remove('editing');
  $('mainimg').style.visibility = '';
  cvs().hidden = true;
  $('adjbar').hidden = true;
  $('adjread').hidden = true;
  syncOpenButtons(false);
  const t = cur();
  $('adjbadge').hidden = !(t && t.crop_box);
  showDims($('mainimg'));
}

function rememberSurface() {
  try { localStorage.setItem('catdash_adj_surface', adj.surface); } catch (e) {}
}

function applyAdjust() {
  const t = cur();
  if (!t || !adj.on) return;
  rememberSurface();
  const b = clampBox(adj.box);
  const same = adj.det && Math.round(adj.det[0]) === b.x1 && Math.round(adj.det[1]) === b.y1 &&
    Math.round(adj.det[2]) === b.x2 && Math.round(adj.det[3]) === b.y2;
  t.crop_box = same ? null : b;      // matching the detector is not a correction
  exitAdjust();
  view = 0; setView(0);
  CR.flash(same ? 'Unchanged, so nothing is recorded as a correction'
                : 'Crop set to ' + (b.x2 - b.x1) + '×' + (b.y2 - b.y1) +
                  ' px. It saves with your label.');
}

function resetAdjust() {
  if (!adj.on) return;
  adj.box = adj.det
    ? clampBox({ x1: adj.det[0], y1: adj.det[1], x2: adj.det[2], y2: adj.det[3] })
    : defaultBox();
  drawAdjust();
}

async function repad(mult) {
  if (!adj.on) return;
  if (adj.surface === 'frame') {
    CR.flash('Already showing the whole frame');
    return;
  }
  const want = Math.max(0.5, Math.min(24, adj.pad * mult));
  if (want === adj.pad) return;
  const keep = adj.box;
  $('imgstatus').textContent = 'loading';
  try {
    await loadWindow(want, adj.surface);
    adj.box = keep;
    $('imgstatus').textContent = '';
    drawAdjust();
  } catch (e) {
    $('imgstatus').textContent = '';
    CR.flash('Could not change the field of view: ' + e.message, 4000, true);
  }
}

function pointer(e) {
  const r = cvs().getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

function onDown(e) {
  if (!adj.on) return;
  e.preventDefault();
  const [cx, cy] = pointer(e);
  const h = hitHandle(cx, cy);
  const [sx, sy] = c2s(cx, cy);
  if (h) { adj.drag = { mode: 'resize', h: h, start: Object.assign({}, adj.box) }; return; }
  if (sx > adj.box.x1 && sx < adj.box.x2 && sy > adj.box.y1 && sy < adj.box.y2) {
    adj.drag = { mode: 'move', ox: sx, oy: sy, start: Object.assign({}, adj.box) };
    return;
  }
  adj.drag = { mode: 'new', ox: sx, oy: sy };
  adj.box = clampBox({ x1: sx, y1: sy, x2: sx + MIN_SIDE, y2: sy + MIN_SIDE });
  drawAdjust();
}

function onMove(e) {
  if (!adj.on) return;
  const [cx, cy] = pointer(e);
  if (!adj.drag) {
    const h = hitHandle(cx, cy);
    const [sx, sy] = c2s(cx, cy);
    cvs().style.cursor = h ? CURSORS[h]
      : (sx > adj.box.x1 && sx < adj.box.x2 && sy > adj.box.y1 && sy < adj.box.y2
        ? 'move' : 'crosshair');
    return;
  }
  const [sx, sy] = c2s(cx, cy);
  const d = adj.drag;
  if (d.mode === 'move') {
    const dx = sx - d.ox, dy = sy - d.oy;
    const w = d.start.x2 - d.start.x1, h = d.start.y2 - d.start.y1;
    let x1 = Math.max(0, Math.min(d.start.x1 + dx, adj.src[0] - w));
    let y1 = Math.max(0, Math.min(d.start.y1 + dy, adj.src[1] - h));
    adj.box = clampBox({ x1: x1, y1: y1, x2: x1 + w, y2: y1 + h });
  } else if (d.mode === 'new') {
    adj.box = clampBox({
      x1: Math.min(d.ox, sx), y1: Math.min(d.oy, sy),
      x2: Math.max(d.ox, sx), y2: Math.max(d.oy, sy)
    });
  } else {
    const b = Object.assign({}, d.start);
    if (d.h.indexOf('n') >= 0) b.y1 = sy;
    if (d.h.indexOf('s') >= 0) b.y2 = sy;
    if (d.h.indexOf('w') >= 0) b.x1 = sx;
    if (d.h.indexOf('e') >= 0) b.x2 = sx;
    adj.box = clampBox({
      x1: Math.min(b.x1, b.x2), y1: Math.min(b.y1, b.y2),
      x2: Math.max(b.x1, b.x2), y2: Math.max(b.y1, b.y2)
    });
  }
  drawAdjust();
}

function onUp() { if (adj.drag) { adj.drag = null; drawAdjust(); } }

function adjustKey(e) {
  const k = e.key;
  const big = e.altKey ? 10 : 1;   // hold Alt to move or resize ten pixels at a time
  if (k === 'Escape') { exitAdjust(); e.preventDefault(); return; }
  if (k === 'Enter') { applyAdjust(); e.preventDefault(); return; }
  if (k === 'r' || k === 'R') { resetAdjust(); e.preventDefault(); return; }
  if (k === ']') { repad(2); e.preventDefault(); return; }
  if (k === '[') { repad(0.5); e.preventDefault(); return; }
  if (k === 'f' || k === 'F') {
    setSurface(ADJ_SURFACES[(ADJ_SURFACES.indexOf(adj.surface) + 1) % ADJ_SURFACES.length]);
    e.preventDefault(); return;
  }
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k];
  if (d) {
    const [dx, dy] = [d[0] * big, d[1] * big];
    if (e.shiftKey) {
      // shift resizes from the bottom-right corner instead of moving
      adj.box = clampBox({ x1: adj.box.x1, y1: adj.box.y1,
                           x2: adj.box.x2 + dx, y2: adj.box.y2 + dy });
    } else {
      adj.box = clampBox({ x1: adj.box.x1 + dx, y1: adj.box.y1 + dy,
                           x2: adj.box.x2 + dx, y2: adj.box.y2 + dy });
    }
    drawAdjust();
    e.preventDefault();
  }
}

/* ── keyboard ──────────────────────────────────────────────────────────── */
document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey) return;
  if (adj.on) { adjustKey(e); return; }
  const k = e.key.toLowerCase();
  // The help screen has to swallow everything. It did not, so reading the
  // keyboard reference wrote a label for every key mentioned on it.
  if (!$('help').hidden) {
    if (k === 'escape' || k === '?') $('help').hidden = true;
    e.preventDefault();
    return;
  }
  if (k === '?') { $('help').hidden = false; e.preventDefault(); return; }
  if (k === 'escape') { return; }
  if (k === 'a') { enterAdjust(viewSurface()); e.preventDefault(); return; }
  if (k === 'f' || k === 'arrowright') { setView(view + 1); e.preventDefault(); return; }
  if (k === 'arrowleft') { setView(view - 1); e.preventDefault(); return; }
  if (k === 's') { skip(); e.preventDefault(); return; }
  if (k === 'z') { undo(); e.preventDefault(); return; }
  if (KEYMAP[k]) { enqueue(KEYMAP[k]); e.preventDefault(); }
});

document.addEventListener('DOMContentLoaded', () => {
  if (!CR.requires(['well', 'mainimg', 'cropcv', 'adjbar', 'adjread', 'imgdims',
                    'adjbadge', 'adjust', 'labelbar', 'meta', 'adv', 'sess',
                    'progress', 'imgstatus', 'fullres', 'unskipbtn', 'help'])) return;
  buildStrip();
  paintStrip();
  document.querySelectorAll('.toolrow .btn[data-view]').forEach(b =>
    b.onclick = () => { if (!adj.on) setView(VIEWS.indexOf(b.dataset.view)); });
  $('unskipbtn').onclick = unskip;
  // Clicking the picture is how somebody says "that rectangle is wrong", so it
  // opens the editor on the view they are already looking at — the same thing
  // `a` does. While editing, the canvas covers the image and owns the pointer.
  $('mainimg').addEventListener('click', () => {
    if (adj.on || !cur()) return;
    enterAdjust(viewSurface());
  });
  // one click straight into the surface you want, rather than open-then-switch
  document.querySelectorAll('.toolrow .btn[data-open]').forEach(b =>
    b.onclick = () => {
      if (adj.on && adj.surface === b.dataset.open) { exitAdjust(); return; }
      enterAdjust(b.dataset.open);
    });
  $('adj-apply').onclick = applyAdjust;
  $('adj-cancel').onclick = exitAdjust;
  $('adj-reset').onclick = resetAdjust;
  $('adj-wider').onclick = () => repad(2);
  $('adj-tighter').onclick = () => repad(0.5);
  document.querySelectorAll('#adjbar .btn[data-surface]').forEach(b =>
    b.onclick = () => setSurface(b.dataset.surface));

  const c = cvs();
  c.addEventListener('mousedown', onDown);
  window.addEventListener('mousemove', onMove);
  window.addEventListener('mouseup', onUp);
  window.addEventListener('resize', () => { if (adj.on) { sizeCanvas(); drawAdjust(); } });
  $('help').addEventListener('click', (e) => { if (e.target.id === 'help') $('help').hidden = true; });

  // a queue that will not load says so and keeps trying, rather than leaving
  // an empty well that reads as "there is nothing left to review". Topping up
  // a buffer that still holds work must not throw the reviewer onto a
  // different candidate, so only an empty buffer reloads the queue.
  wireFilters();

  feed = CR.watchdog(() => (buf.length ? refillOnce() : loadNext()),
                     { label: 'the review queue' });
  feed();
});
