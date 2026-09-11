// Review your own annotations: what you labelled, how fast, and where you
// disagreed with the automated screen. Relabel and withdraw both write through
// label_events, so a correction is auditable rather than a silent overwrite.
const PAGE = 60;
let offset = 0, total = 0;

function el(id) { return document.getElementById(id); }

function filters() {
  const p = new URLSearchParams({
    label: el('f-label').value, queue: el('f-queue').value,
    task_type: el('f-type').value, order: el('f-order').value,
    limit: String(PAGE), offset: String(offset)
  });
  p.set('annotator', el('f-mine').checked ? CR.annotator() : 'all');
  return p;
}

function closeTrays(except) {
  document.querySelectorAll('#an-grid .actions.relabel').forEach(t => {
    if (t === except) return;
    t.hidden = true;
    const tog = t.previousElementSibling
      && t.previousElementSibling.querySelector('[aria-expanded]');
    if (tog) { tog.setAttribute('aria-expanded', 'false'); tog.classList.remove('on'); }
  });
}

function when(iso) {
  return (iso || '').replace('T', ' ').replace('+00:00', 'Z');
}

function card(r) {
  const d = document.createElement('div');
  d.className = 'acard';
  const isFrame = r.task_type === 'frame_boxes';

  const a = document.createElement('a');
  a.className = 'thumb';
  a.href = r.urls.frame_full; a.target = '_blank'; a.rel = 'noopener';
  a.title = 'Open the full-resolution frame';
  const img = document.createElement('img');
  img.loading = 'lazy';
  img.src = isFrame ? r.urls.frame : r.urls.crop;
  img.alt = r.label + ' — ' + r.cand_id;
  a.appendChild(img); d.appendChild(a);

  const row = document.createElement('div');
  row.className = 'row';
  const pill = document.createElement('span');
  pill.className = 'pill';
  pill.innerHTML = '<span class="dot" style="color:' + CR.color(r.label) + '"></span>' +
    CR.nice(r.label) + (isFrame ? ' · boxes' : '');
  row.appendChild(pill);
  if (r.crop_box) {
    const t = document.createElement('span');
    t.className = 'tag quiet';
    t.textContent = 'crop corrected';
    t.title = 'Saved as ' + (r.crop_box.x2 - r.crop_box.x1) + '×' +
      (r.crop_box.y2 - r.crop_box.y1) + ' px at ' + r.crop_box.x1 + ',' + r.crop_box.y1;
    row.appendChild(t);
  }
  // the disagreements are the interesting rows for a calibration audit
  if (!isFrame && r.llm_verdict && r.llm_verdict !== r.label) {
    const w = document.createElement('span');
    w.className = 'tag';
    w.textContent = 'disagrees with automated';
    row.appendChild(w);
  }
  d.appendChild(row);

  const dl = document.createElement('dl');
  CR.kv(dl, [
    ['cand_id', r.cand_id],
    ['labelled', when(r.labeled_at)],
    ['decision', r.duration_ms != null ? (r.duration_ms / 1000).toFixed(1) + ' s' : null],
    ['view', r.view_used],
    ['camera', r.camera_type], ['box px', CR.fmt(r.box_px, 0)],
    ['iso3', r.iso3], ['queue', r.queue_name],
    ['auto llm', r.llm_verdict], ['auto siglip', CR.fmt(r.siglip_cat)]
  ]);
  d.appendChild(dl);

  const bar = document.createElement('div');
  bar.className = 'actions';

  // The alternatives live behind a button rather than sitting on every card.
  // Four coloured controls per card, sixty cards to a page, is 240 buttons
  // competing with the pictures they are about -- and every one of them writes
  // to the study on a single click. Asking first makes the correction
  // deliberate; the tray is the "are you sure" that a relabel never had.
  const tray = document.createElement('div');
  tray.className = 'actions relabel';
  tray.hidden = true;

  if (!isFrame) {
    const toggle = document.createElement('button');
    toggle.className = 'btn';
    toggle.type = 'button';
    toggle.textContent = 'Change label';
    toggle.setAttribute('aria-expanded', 'false');
    toggle.title = 'Show the other labels this can be changed to';
    toggle.onclick = () => {
      const open = tray.hidden;
      // one tray at a time: sixty cards with their trays down is a wall
      closeTrays();
      tray.hidden = !open;
      toggle.setAttribute('aria-expanded', String(open));
      toggle.classList.toggle('on', open);
      if (open) {
        const first = tray.querySelector('.btn');
        if (first) first.focus();
      }
    };
    bar.appendChild(toggle);

    for (const v of CR.LABELS) {
      if (v === r.label) continue;
      const b = document.createElement('button');
      b.className = 'btn';
      b.type = 'button';
      // the hue is the mark, never the label: a class colour is stepped for a
      // swatch on this surface, not for 11px text on a lifted control
      b.style.borderColor = CR.color(v);
      const dot = document.createElement('span');
      dot.className = 'dot'; dot.style.color = CR.color(v);
      b.appendChild(dot);
      b.appendChild(document.createTextNode(CR.nice(v)));
      b.title = 'Relabel as ' + CR.nice(v);
      b.onclick = async () => {
        b.disabled = true;
        try {
          await CR.post('/api/label', {
            cand_id: r.cand_id, label: v, annotator: CR.annotator(),
            task_type: r.task_type, note: 'relabel from annotations view',
            // where the correction was made. Left unset it wrote NULL over the
            // original view_used, which reads as "we never recorded this"
            // rather than "this row is a correction".
            view_used: 'annotations',
            // a correction keeps the crop rectangle the reviewer already fixed
            crop_box: r.crop_box || undefined
          });
          CR.flash('Relabelled ' + r.cand_id + ' as ' + CR.nice(v));
          reload();
        } catch (e) { CR.flash('Relabel failed: ' + e.message, 4000, true); b.disabled = false; }
      };
      tray.appendChild(b);
    }
  }

  // withdraw sits beside Change label, not inside the tray: it is the other
  // thing you might do to this row, not one of the labels you might pick
  const del = document.createElement('button');
  del.className = 'btn ghost'; del.textContent = 'withdraw';
  del.type = 'button';
  del.onclick = async () => {
    if (!confirm('Withdraw your label on ' + r.cand_id +
      '? The candidate returns to the review queue.')) return;
    try {
      await CR.api('/api/label/' + encodeURIComponent(r.cand_id) +
        '?annotator=' + encodeURIComponent(CR.annotator()), { method: 'DELETE' });
      CR.flash('Withdrew the label on ' + r.cand_id);
      reload();
    } catch (e) { CR.flash('Withdraw failed: ' + e.message, 4000, true); }
  };
  bar.appendChild(del);
  d.appendChild(bar);
  d.appendChild(tray);
  return d;
}

/* ── deferrals ─────────────────────────────────────────────────────────── */
// A deferral carries no verdict, no decision time and no boxes, so it gets its
// own card rather than a label card with most of it blank. The one action that
// makes sense is the opposite of the one on a label: put it back in the queue.
function skipCard(r) {
  const d = document.createElement('div');
  d.className = 'acard';

  const a = document.createElement('a');
  a.className = 'thumb';
  a.href = r.urls.frame_full; a.target = '_blank'; a.rel = 'noopener';
  a.title = 'Open the full-resolution frame';
  const img = document.createElement('img');
  img.loading = 'lazy';
  img.src = r.task_type === 'frame_boxes' ? r.urls.frame : r.urls.crop;
  img.alt = 'deferred — ' + r.cand_id;
  a.appendChild(img); d.appendChild(a);

  const row = document.createElement('div');
  row.className = 'row';
  const pill = document.createElement('span');
  pill.className = 'pill';
  pill.textContent = 'deferred';
  row.appendChild(pill);
  if (r.llm_verdict) {
    const w = document.createElement('span');
    w.className = 'tag quiet';
    w.textContent = 'automated: ' + r.llm_verdict;
    row.appendChild(w);
  }
  d.appendChild(row);

  const dl = document.createElement('dl');
  CR.kv(dl, [
    ['cand_id', r.cand_id],
    ['deferred', when(new Date(r.skipped_at * 1000).toISOString())],
    ['queue', r.queue_name], ['task', r.task_type],
    ['camera', r.camera_type], ['box px', CR.fmt(r.box_px, 0)],
    ['iso3', r.iso3],
    ['auto siglip', CR.fmt(r.siglip_cat)]
  ]);
  d.appendChild(dl);

  const bar = document.createElement('div');
  bar.className = 'actions';
  const back = document.createElement('button');
  back.className = 'btn';
  back.textContent = 'return to the queue';
  back.title = 'Clear the deferral so this candidate is served again';
  back.onclick = async () => {
    back.disabled = true;
    try {
      await CR.post('/api/unskip', { cand_id: r.cand_id, annotator: CR.annotator() });
      CR.flash(r.cand_id + ' is back in the queue');
      reload();
    } catch (e) {
      CR.flash('Could not return it: ' + e.message, 4000, true);
      back.disabled = false;
    }
  };
  bar.appendChild(back);
  d.appendChild(bar);
  return d;
}

function showing() {
  const s = el('f-show');
  return s ? s.value : 'labels';
}

// The label-only controls are meaningless against a deferral, so they go away
// rather than sitting there doing nothing.
function syncMode() {
  const skips = showing() === 'skips';
  // The label filter and the sort order have nothing to act on in a list of
  // deferrals, so they go away rather than sitting there doing nothing.
  ['w-label', 'w-order'].forEach(id => { const w = el(id); if (w) w.hidden = skips; });
  // The whole rail is about labels -- class mix, human-vs-automated agreement,
  // queue progress. None of it is computed in this mode, so leaving it up
  // would show the previous view's numbers beside a list they do not describe.
  const rail = document.querySelector('.rail');
  if (rail) rail.hidden = skips;
  const grid = document.querySelector('.review');
  if (grid) grid.style.gridTemplateColumns = skips ? 'minmax(0,1fr)' : '';
}

async function loadSkips() {
  const p = new URLSearchParams({
    queue: el('f-queue').value, task_type: el('f-type').value,
    limit: String(PAGE), offset: String(offset)
  });
  p.set('annotator', el('f-mine').checked ? CR.annotator() : 'all');
  const j = await CR.api('/api/skips?' + p.toString());
  total = j.total;
  const g = el('an-grid'); g.innerHTML = '';
  if (!j.skips.length) {
    g.innerHTML = '<div class="empty" style="grid-column:1/-1"><b>Nothing deferred</b>' +
      'Candidates you skip with <kbd>s</kbd> in crop review wait here until you ' +
      'come back to them. Anything you have since labelled has left this list.</div>';
  }
  j.skips.forEach(r => g.appendChild(skipCard(r)));
  el('an-count').textContent = CH.fmt(total) + (total === 1 ? ' deferred' : ' deferred');
  el('an-page').textContent = total
    ? (offset + 1) + '–' + Math.min(offset + PAGE, total) + ' of ' + CH.fmt(total) : '';
  el('an-prev').disabled = offset === 0;
  el('an-next').disabled = offset + PAGE >= total;
}

async function load() {
  syncMode();
  if (showing() === 'skips') return loadSkips();
  const j = await CR.api('/api/labels?' + filters().toString());
  total = j.total;
  const g = el('an-grid'); g.innerHTML = '';
  if (!j.labels.length) {
    const me = CR.annotator();
    g.innerHTML = '<div class="empty" style="grid-column:1/-1"><b>Nothing here yet</b>' +
      (el('f-mine').checked
        ? (me
           ? 'No annotations recorded for <b>' + CR.esc(me) + '</b>. Label some candidates in ' +
             'crop review, or untick "only mine" to see everyone\'s.'
           : 'No annotator name is set, so there is no "mine" to show. Put your name in ' +
             'the box at the top right, or untick "only mine".')
        : 'No annotations match these filters.') + '</div>';
  }
  j.labels.forEach(r => g.appendChild(card(r)));
  el('an-count').textContent = CH.fmt(total) + (total === 1 ? ' annotation' : ' annotations');
  el('an-page').textContent = total
    ? (offset + 1) + '–' + Math.min(offset + PAGE, total) + ' of ' + CH.fmt(total) : '';
  el('an-prev').disabled = offset === 0;
  el('an-next').disabled = offset + PAGE >= total;

  // class mix of the page you are actually looking at
  const byl = {};
  j.labels.forEach(r => { byl[r.label] = (byl[r.label] || 0) + 1; });
  const mix = el('an-mix'); mix.innerHTML = '';
  CH.stackedShare(mix, {
    header: mix.parentElement.querySelector('.sh'),
    aria: 'class mix on this page',
    items: CR.LABELS.map(l => ({ key: l, label: l, n: byl[l] || 0, color: CR.hex(l) }))
  });

  const ag = j.agreement || { cells: [] };
  CR.kv(el('an-agree'), [
    ['compared', CH.fmt(ag.n)],
    ['agree', CH.fmt(ag.n_agree)],
    ['agreement', ag.pct_agree == null ? null : ag.pct_agree.toFixed(1) + ' %'],
    ['not scored', ag.n_unscored ? CH.fmt(ag.n_unscored) : null]
  ]);
  const conf = el('an-conf'); conf.innerHTML = '';
  const humans = CR.LABELS.filter(l => ag.cells.some(c => c.human === l));
  const autos = [...new Set(ag.cells.map(c => c.auto))].sort();
  const idx = {};
  ag.cells.forEach(c => { idx[c.human + ' ' + c.auto] = c.n; });
  CH.heatmap(conf, {
    rowKeys: humans, colKeys: autos,
    get: (r, c) => idx[r + ' ' + c],
    emptyNote: 'It fills in once you have judged crops that carry an llm_verdict.',
    aria: 'your label against the automated verdict'
  });

  const s = j.stats || {};
  CR.kv(el('an-stats'), [
    ['tasks', CH.fmt(s.n_tasks)], ['labelled', CH.fmt(s.n_labeled)],
    ['remaining', CH.fmt(s.n_remaining)],
    ['sequences', CH.fmt(s.n_sequences_labeled)]
  ]);
}
// the banner stays up and the page retries itself; a toast that fades leaves
// an empty grid that reads as "you have never annotated anything"
const reload = CR.watchdog(load, { label: 'your annotations' });

document.addEventListener('DOMContentLoaded', () => {
  if (!CR.requires(['f-label', 'f-queue', 'f-type', 'f-order', 'f-mine', 'an-grid',
                    'an-count', 'an-page', 'an-prev', 'an-next', 'an-mix',
                    'an-agree', 'an-conf', 'an-stats'])) return;
  ['f-show', 'f-label', 'f-queue', 'f-type', 'f-order', 'f-mine'].forEach(id =>
    el(id) && el(id).addEventListener('change', () => { offset = 0; reload(); }));
  // this whole page is scoped to "me", so a change of identity re-runs it
  document.addEventListener('catdash:annotator', () => { offset = 0; reload(); });
  // a tray is a transient choice: Escape drops it, and so does clicking away
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeTrays();
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest || !e.target.closest('.acard')) closeTrays();
  });
  el('an-prev').onclick = () => { offset = Math.max(0, offset - PAGE); reload(); };
  el('an-next').onclick = () => { if (offset + PAGE < total) { offset += PAGE; reload(); } };
  reload();
});
