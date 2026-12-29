// Overview. Everything on this page comes from one /api/analytics round trip;
// the hot review path keeps its own two cheap counters and never touches it.
function el(id) { return document.getElementById(id); }
function queue() { return el('f-queue').value; }

function bucketLabel(t, bucket) {
  // '2026-09-06T14' -> '14:00'   ·   '2026-09-06' -> '6 Sep'
  if (bucket === 'hour') return t.slice(11) + ':00';
  const d = new Date(t + 'T00:00:00Z');
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' });
}

function fillQueueFilter(qs) {
  const sel = el('f-queue'), had = sel.value;
  sel.innerHTML = '<option value="all">all queues</option>';
  qs.forEach(q => {
    const o = document.createElement('option');
    o.value = q.queue_name; o.textContent = q.queue_name;
    sel.appendChild(o);
  });
  if (had) sel.value = had;
}

function render(a) {
  const t = a.totals;
  renderAlerts(a.unreachable_image_roots || [], a.n_unreachable_tasks);

  // -- the one number the page leads with --------------------------------
  // Progress is reported over the tasks this dashboard can actually serve.
  // Counting the rest made the headline a number nobody could move: the page
  // said 74% and "5,749 still to judge" while crop review -- the only review
  // surface there is -- was finished, so a reviewer followed the backlog to an
  // empty page and reasonably read it as the dashboard being broken.
  const total = (t.n_reviewable === undefined) ? t.n_tasks : t.n_reviewable;
  const labelled = (t.n_reviewable_labeled === undefined)
    ? t.n_labeled : t.n_reviewable_labeled;
  const parked = t.n_no_surface || 0;
  el('k-labelled').textContent = CH.fmt(labelled);
  el('k-meter').innerHTML = '';
  el('k-meter').appendChild(CH.meter(labelled, total));
  el('k-meterfoot').textContent =
    CH.pct(labelled, total).toFixed(1) + '% of ' + CH.fmt(total) + ' reviewable tasks' +
    (t.n_crop_adjusted ? ' · ' + CH.fmt(t.n_crop_adjusted) + ' with a corrected crop' : '');

  el('k-remaining').textContent = CH.fmt(
    t.n_reviewable_remaining === undefined ? t.n_remaining : t.n_reviewable_remaining);
  // tasks still unlabelled, by type -- not labels written, which is what this
  // line used to show underneath the "still to judge" figure
  // Only the types that have a page. The others are named separately below,
  // as parked rather than outstanding, because listing them here is what made
  // "still to judge" a promise the dashboard could not keep.
  const rvTypes = t.reviewable_task_types || [];
  const rvLeft = Object.entries(a.remaining_by_task_type || {})
    .filter(([k]) => !rvTypes.length || rvTypes.indexOf(k) !== -1);
  el('k-remaining-foot').textContent =
    rvLeft.map(([k, v]) => CH.fmt(v) + ' ' + k).join(' · ') ||
    (t.n_tasks ? 'nothing left to review in this queue' : 'no tasks imported');
  const park = el('k-parked');
  if (park) {
    park.textContent = parked
      ? CH.fmt(parked) + ' task(s) have no review page on this dashboard and are '
        + 'not counted above. They stay in the database for the export.'
      : '';
    park.hidden = !parked;
  }
  el('k-seq').textContent = CH.fmt(t.n_sequences_labeled);

  CR.kv(el('k-who'), (a.by_annotator || []).map(w => [
    w.annotator || '(unnamed)', CH.fmt(w.n)]));

  const views = Object.entries(a.by_view_used || {}).sort((x, y) => y[1] - x[1]);
  CR.kv(el('k-how'), views.map(([k, v]) => [
    k === 'grid' ? 'grid sweep' : k, CH.fmt(v)]));

  // -- pace --------------------------------------------------------------
  el('k-p50').textContent = CH.ms(a.pace.p50_ms);
  el('k-pace-foot').textContent = a.pace.n
    ? 'median over ' + CH.fmt(a.pace.n) + ' crop decisions · 90th percentile ' +
      CH.ms(a.pace.p90_ms)
    : 'no timed decisions yet';
  const sp = el('k-spark'); sp.innerHTML = '';
  sp.appendChild(CH.sparkline(a.pace.recent_ms, 260, 30));
  // say what window is on screen: a chart that shows part of the history must
  // not look like it shows all of it
  const tpTotal = (a.throughput.points || []).reduce((n, p) => n + p.n, 0);
  el('c-trend-cap').textContent = tpTotal === t.n_labeled
    ? ''
    : 'showing ' + CH.fmt(tpTotal) + ' of ' + CH.fmt(t.n_labeled) + ' labels — the chart ' +
      'covers the most recent ' + (a.throughput.window || 'window');
  el('k-spark-cap').textContent = a.pace.recent_ms.length >= 5
    ? 'last ' + a.pace.recent_ms.length + ' crop decisions, oldest first'
    : 'a pace curve appears after five timed decisions';

  // -- class mix ---------------------------------------------------------
  const mix = el('c-mix'); mix.innerHTML = '';
  CH.stackedShare(mix, {
    header: mix.parentElement.querySelector('.sh'),
    aria: 'share of human labels by class',
    items: a.by_label.map(d => ({ key: d.label, label: d.label, n: d.n, color: CR.hex(d.label) }))
  });

  // -- throughput --------------------------------------------------------
  const tr = el('c-trend'); tr.innerHTML = '';
  CH.trend(tr, {
    header: tr.parentElement.querySelector('.sh'),
    bucket: a.throughput.bucket,
    aria: 'labels recorded per ' + a.throughput.bucket,
    points: a.throughput.points.map(p => ({ n: p.n, label: bucketLabel(p.t, a.throughput.bucket) }))
  });

  // -- queues: a table with a meter per row, not a chart ------------------
  const tb = el('t-queues').querySelector('tbody');
  tb.innerHTML = '';
  if (!a.queues.length) {
    const tr2 = document.createElement('tr'), td = document.createElement('td');
    td.colSpan = 5;
    td.innerHTML = '<div class="empty"><b>No queues imported</b>Drop a ' +
      '<code>queue_&lt;name&gt;.parquet</code> file into the queue directory, then press ' +
      'Reload queues from disk.</div>';
    tr2.appendChild(td); tb.appendChild(tr2);
  }
  a.queues.forEach(q => {
    const tr2 = document.createElement('tr');
    const c = (html, cls) => {
      const td = document.createElement('td');
      if (cls) td.className = cls;
      if (html && html.nodeType) td.appendChild(html); else td.innerHTML = html;
      return td;
    };
    tr2.appendChild(c('<code>' + CR.esc(q.queue_name) + '</code>'));
    tr2.appendChild(c(CH.fmt(q.n_tasks), 'num'));
    tr2.appendChild(c(CH.fmt(q.n_done), 'num'));
    const m = document.createElement('div');
    m.appendChild(CH.meter(q.n_done, q.n_tasks));
    const cap = document.createElement('div');
    cap.className = 'tiny muted'; cap.style.marginTop = '4px';
    cap.textContent = CH.pct(q.n_done, q.n_tasks).toFixed(1) + '% · ' +
      CH.fmt(q.n_remaining) + ' left';
    m.appendChild(cap);
    tr2.appendChild(c(m));
    // only "review": /frames went with the frame boxes surface, and the link
    // outlived it, so every queue row offered a button that led to a 404
    tr2.appendChild(c('<a class="btn ghost" href="/review?queue=' +
      encodeURIComponent(q.queue_name) + '">review</a>'));
    tb.appendChild(tr2);
  });

  // -- agreement ---------------------------------------------------------
  const ag = a.agreement || { cells: [] };
  const host = el('c-agree'); host.innerHTML = '';
  const humans = CR.LABELS.filter(l => ag.cells.some(c => c.human === l));
  const autos = [...new Set(ag.cells.map(c => c.auto))].sort();
  const idx = {};
  ag.cells.forEach(c => { idx[c.human + ' ' + c.auto] = c.n; });
  CH.heatmap(host, {
    header: host.parentElement.querySelector('.sh'),
    rowKeys: humans, colKeys: autos,
    get: (r, c) => idx[r + ' ' + c],
    emptyNote: 'It fills in once crop labels exist alongside an llm_verdict.',
    aria: 'human label against automated verdict'
  });
  el('c-agree-scope').textContent = queue() === 'all'
    ? 'every queue' : 'queue ' + queue();
  CR.kv(el('k-agree'), [
    ['compared', CH.fmt(ag.n)],
    ['agree', CH.fmt(ag.n_agree)],
    ['agreement', ag.pct_agree == null ? null : ag.pct_agree.toFixed(1) + ' %'],
    // candidates the model never scored are not disagreements; they are the
    // part of the queue this comparison says nothing about
    ['not scored', ag.n_unscored ? CH.fmt(ag.n_unscored) : null]
  ]);
}

/* A queue whose frames sit outside the configured image roots answers 403 on
   every picture. On its own that looks like a broken dashboard rather than a
   configuration that has not caught up with a new queue, so it gets said here
   in full, with the fix. */
function renderAlerts(bad, nUnreachable) {
  const sec = el('alerts');
  // The server sends the detail list to staff only — it names absolute
  // directories on the host — but a reviewer whose pictures are 403ing still
  // has to be told why, so the count comes through either way.
  const total = bad.length ? bad.reduce((s, r) => s + r.n_tasks, 0)
                           : (nUnreachable || 0);
  sec.hidden = !total;
  if (!total) return;
  if (!bad.length) {
    el('alert-body').textContent =
      CH.fmt(total) + ' task' + (total === 1 ? '' : 's') + ' point at pictures this ' +
      'server is not configured to read, so those pictures do not load. Tell whoever ' +
      'runs the dashboard; they can see which directories are missing.';
    el('alert-table').hidden = true;
    return;
  }
  el('alert-table').hidden = false;
  const n = total;
  const dirs = [...new Set(bad.map(r => r.prefix))].join(':');
  el('alert-body').innerHTML =
    CH.fmt(n) + ' task' + (n === 1 ? '' : 's') + ' point at frames outside the directories ' +
    'this server is allowed to read, so their pictures answer 403 and the review pages show ' +
    'nothing. Either move the frames under an allowed root, or start the server with ' +
    '<code>CATDASH_IMAGE_ROOTS=' + CR.esc(dirs) + '</code>.';
  const tb = el('alert-table').querySelector('tbody');
  tb.innerHTML = '';
  bad.forEach(r => {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td><code>' + CR.esc(r.queue_name) + '</code></td>' +
      '<td class="num">' + CH.fmt(r.n_tasks) + '</td>' +
      '<td class="path">' + CR.esc(r.example) + '</td>';
    tb.appendChild(tr);
  });
}

async function load() {
  const j = await CR.api('/api/analytics?queue=' + encodeURIComponent(queue()) +
    '&annotator=' + encodeURIComponent(CR.annotator()));
  if (!el('f-queue').dataset.filled) {
    fillQueueFilter(j.queues);
    el('f-queue').dataset.filled = '1';
  }
  render(j);
}

document.addEventListener('DOMContentLoaded', () => {
  if (!CR.requires(['f-queue', 'reload', 'export', 'msg', 'k-labelled', 'c-mix',
                    'c-trend', 't-queues', 'c-agree', 'alerts'])) return;
  const msg = el('msg');
  // one failed round trip used to leave this page showing an em dash in every
  // field for as long as the tab stayed open
  const reload = CR.watchdog(load, { label: 'the review database' });
  el('f-queue').addEventListener('change', () => reload(true));
  // the deferral count on this page is per-reviewer
  document.addEventListener('catdash:annotator', reload);

  el('reload').onclick = async () => {
    msg.textContent = 'Reading queue files...';
    try {
      const j = await CR.post('/api/reload', {});
      const n = j.loaded.reduce((a, r) => a + r.n_imported, 0);
      const pruned = j.loaded.reduce((a, r) => a + (r.n_pruned || 0), 0);
      msg.textContent = j.loaded.length
        ? 'Imported ' + CH.fmt(n) + ' rows from ' + j.loaded.length + ' queue file(s)' +
          (pruned ? ', dropped ' + CH.fmt(pruned) + ' candidates the files no longer list' : '') + '.'
        : 'No queue_*.parquet found in the queue directory.';
      el('f-queue').dataset.filled = '';
      await load();
    } catch (e) { msg.textContent = 'Reload failed: ' + e.message; }
  };

  el('export').onclick = async () => {
    msg.textContent = 'Writing export...';
    try {
      const j = await CR.post('/api/export', {});
      msg.textContent = 'Wrote ' + j.paths.verified_parquet + ' — ' + CH.fmt(j.n_labels) +
        ' labels across ' + CH.fmt(j.n_sequences) + ' sequences, ' +
        j.seq_straddles_split + ' sequences straddling the split' +
        (j.crops && j.crops.n_crop_adjusted_recut
          ? ', ' + j.crops.n_crop_adjusted_recut + ' corrected crops re-cut' : '') + '.';
    } catch (e) { msg.textContent = 'Export failed: ' + e.message; }
  };

  reload();
});
