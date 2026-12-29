// The Sweep tab: the cat detector sweep (and, after it, the cat gate), read
// from /api/sweep/overview. Read-only, like the page.
//
// Polled every 5 s while a sweep is running and the tab is visible, every
// 30 s otherwise. The img/s sparkline is this page's own memory of the last
// 180 samples; it starts empty on every load and that is fine -- the
// sustained rate is the server's.
//
// DOM is built with createElement + textContent: drive, region and run names
// come off disk and never go through innerHTML.
const CRSweep = (function () {
  const LIVE_MS = 5000, IDLE_MS = 30000, SPARK_N = 180, TILES_MS = 60000;
  let timer = null, tilesAt = 0, stage = 'detect', reload = null, last = null;
  // which detector's store: ?store= if the link names one, else the server's
  // choice (the store a sweep is writing now), kept once it has answered
  let store = new URLSearchParams(location.search).get('store');
  const spark = [];
  let storesSig = '';
  function q() { return store ? '?store=' + encodeURIComponent(store) : ''; }

  // A store answers in two to five seconds. From the click until then the
  // page says so: the pill turns into "loading", and the panels, which still
  // hold the previous store's numbers, are dimmed. Without it the click looks
  // as if it did nothing. Only a switch and the first load do this; the
  // refresh every few seconds does not.
  let busy = false;
  function setBusy(what) {
    busy = true;
    const pill = el('s-state');
    pill.textContent = what ? 'loading ' + what + '…' : 'loading…';
    pill.className = 'tag quiet busy';
    el('s-readout').textContent = '';
    el('s-updated').textContent = '';
    ['s-detect', 's-gate'].forEach(function (id) {
      el(id).classList.add('reloading');
      el(id).setAttribute('aria-busy', 'true');
    });
  }
  function clearBusy() {
    busy = false;
    ['s-detect', 's-gate'].forEach(function (id) {
      el(id).classList.remove('reloading');
      el(id).removeAttribute('aria-busy');
    });
  }

  function el(id) { return document.getElementById(id); }
  function mk(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function n(v) { return (v === null || v === undefined) ? '—' : Number(v).toLocaleString('en-US'); }
  function pct(a, b) { return b ? 100 * a / b : 0; }
  function eta(s) {
    if (s === null || s === undefined || !isFinite(s)) return '—';
    if (s < 60) return '<1 min';
    if (s < 3600) return Math.round(s / 60) + ' min';
    if (s < 172800) return (s / 3600).toFixed(1) + ' h';
    return (s / 86400).toFixed(1) + ' days';
  }
  function ago(s) {
    if (s === null || s === undefined) return '';
    if (s < 90) return Math.round(s) + ' s ago';
    if (s < 5400) return Math.round(s / 60) + ' min ago';
    if (s < 172800) return (s / 3600).toFixed(1) + ' h ago';
    return (s / 86400).toFixed(1) + ' days ago';
  }
  function rate(v) { return (v === null || v === undefined) ? '—' : Number(v).toFixed(1); }

  const STATE = {
    running: ['running', 'tag'],
    starting: ['starting', 'tag quiet'],
    died: ['stopped without saying so: crashed or killed', 'tag bad'],
    stopped: ['stopped', 'tag quiet'],
    complete: ['complete', 'tag'],
    planned: ['planned, not started', 'tag quiet'],
    not_initialized: ['not set up', 'tag quiet'],
  };

  const GSTATE = {
    running: ['running', 'tag'],
    stalled: ['running, but no progress for over 2 minutes', 'tag bad'],
    died: ['stopped without saying so: crashed or killed', 'tag bad'],
    complete: ['complete', 'tag'],
    stopped: ['stopped', 'tag quiet'],
    planned: ['planned, not started', 'tag quiet'],
    not_planned: ['not planned', 'tag quiet'],
  };

  // the pill and the 'updated' line belong to the stage on screen
  function drawPill(j) {
    const pill = el('s-state');
    let s, ro = '', up = '';
    if (stage === 'gate') {
      const g = j.gate || {};
      s = GSTATE[g.planned ? g.state : 'not_planned'] || [g.state, 'tag quiet'];
      ro = g.running ? 'live, updates every 5 s' : '';
      up = g.age_s !== null && g.age_s !== undefined ? 'progress.json ' + ago(g.age_s) : '';
    } else {
      s = STATE[j.state] || [j.state, 'tag quiet'];
      ro = j.live ? 'live, updates every 5 s' : '';
      up = j.status ? 'status.json ' + ago(j.age_s) : '';
    }
    pill.textContent = s[0];
    pill.className = s[1];
    el('s-readout').textContent = ro;
    el('s-updated').textContent = up;
  }

  function drawStores(j) {
    // optional: a page rendered before the picker existed has neither element
    const host = el('s-stores'), rows = j.stores || [], cmds = el('s-cmds');
    if (!host) return;
    // the commands below are the main store's; another store is run by its own script
    if (cmds) cmds.hidden = j.main === false;
    const sig = JSON.stringify([j.store, rows]);
    if (sig === storesSig) return;     // unchanged: keep the buttons, and the focus on them
    storesSig = sig;
    host.hidden = rows.length < 2;
    const held = host.contains(document.activeElement);   // rebuilt below: keep the focus
    host.textContent = '';
    rows.forEach(function (r) {
      const on = r.key === j.store;
      const b = mk('button', 'btn' + (on ? ' on' : ''), r.label + (r.running ? ' · running' : ''));
      b.type = 'button';
      b.title = r.title;
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', on ? 'true' : 'false');
      b.addEventListener('click', function () {
        if (r.key === store) return;
        store = r.key;
        spark.length = 0;
        tilesAt = 0;
        el('s-tiles').textContent = '';
        el('s-tilesnote').textContent = '';
        // the tab moves now, not when the server answers
        Array.prototype.forEach.call(host.children, function (o) {
          o.classList.toggle('on', o === b);
          o.setAttribute('aria-selected', o === b ? 'true' : 'false');
        });
        setBusy(r.label);
        try { history.replaceState(null, '', location.pathname + q()); } catch (e) { /* file:// */ }
        reload();
      });
      host.appendChild(b);
      if (on && held) b.focus();
    });
  }

  function bars(host, rows, emptyText) {
    host.textContent = '';
    if (!rows.length) { host.appendChild(mk('p', 'note', emptyText)); return; }
    rows.forEach(function (r) {
      const row = mk('div', 'drow' + (r.done ? ' done' : '') + (r.idle ? ' idle' : ''));
      row.appendChild(mk('span', 'dn', r.name));
      const t = mk('span', 'dt');
      const f = mk('i');
      f.style.width = Math.max(0, Math.min(100, r.pct)).toFixed(2) + '%';
      t.appendChild(f);
      row.appendChild(t);
      const v = mk('span', 'dv', r.pct.toFixed(r.pct > 0 && r.pct < 10 ? 2 : 1) + '% · ' + r.tail);
      if (r.stalled) {
        const b = mk('b', 'stall', ' stalled');
        v.appendChild(b);
      }
      row.appendChild(v);
      host.appendChild(row);
    });
  }

  function drawSpark() {
    const host = el('s-spark');
    host.textContent = '';
    if (spark.length < 4) return;
    const W = 200, H = 40, max = Math.max.apply(null, spark) || 1;
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    svg.setAttribute('preserveAspectRatio', 'none');
    const d = spark.map(function (v, i) {
      return (i ? 'L' : 'M') + (W * i / (spark.length - 1)).toFixed(1) + ',' +
             (H - 2 - (H - 6) * v / max).toFixed(1);
    }).join('');
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('d', d);
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', CR.tok('acc', '#f0a53a'));
    p.setAttribute('stroke-width', '1.5');
    p.setAttribute('vector-effect', 'non-scaling-stroke');
    svg.appendChild(p);
    host.appendChild(svg);
  }

  function drawDetect(j) {
    const st = j.status, plan = j.plan || {}, c = j.counts || {}, pv = j.provenance;
    // Progress comes from the store (rows committed), not from status.json:
    // after a --drives run status.json counts the drives it left out as
    // done. While the store is still being counted, status.json stands in.
    const total = plan.total || (st && st.imgs_total) || 0;
    const fromStore = c.files_total && !c.partial;
    const done = fromStore ? (c.frames_read || 0) : ((st && st.imgs_done) || 0);
    const any = !!(st || c.files_total);
    const p = pct(done, total);
    el('s-pct').textContent = any ? p.toFixed(2) + '%' : '—';
    el('s-pctf').textContent = total ? 'of ' + n(total) + ' frames' : 'no worklist yet';
    el('s-fill').style.width = p.toFixed(3) + '%';
    el('s-bar').setAttribute('aria-valuenow', p.toFixed(2));
    el('s-done').textContent = any ? n(done) : '—';
    el('s-donef').textContent = any ? n(Math.max(0, total - done)) + ' to go' +
                                      (fromStore ? '' : ' (counting the store)') : '';
    el('s-eta').textContent = j.live ? eta(st.eta_s) : (j.state === 'complete' ? 'complete' : '—');
    el('s-etaf').textContent = j.live ? 'at the sustained rate' : '';
    el('s-cats').textContent = c.files_total ? n(c.frames_hit) : '—';
    el('s-catsf').textContent = c.files_total
      ? n(c.boxes_hit) + ' boxes ≥ ' + Number(c.thr).toFixed(3) + ', before the gate' +
        (c.partial ? ' · counting (' + n(c.files_read) + ' of ' + n(c.files_total) + ' files)' : '')
      : 'at conf ≥ ' + Number(c.thr || 0).toFixed(3);
    const ips = (st && st.img_per_sec) || {};
    el('s-now').textContent = j.live ? rate(ips.w60) : '—';
    el('s-sus').textContent = j.live ? rate(ips.w900) : '—';
    if (!j.live) {
      spark.length = 0;              // a stopped sweep has no rate; a new run starts a new line
    } else if (ips.w60 !== undefined && ips.w60 !== null) {
      spark.push(Number(ips.w60));
      while (spark.length > SPARK_N) spark.shift();
    }
    drawSpark();

    el('s-model').textContent = pv
      ? pv.detector + ' · engine ' + (pv.engine_sha8 || '?') + ' · stored at conf ≥ ' +
        (pv.store_conf === null || pv.store_conf === undefined ? '0.05' : pv.store_conf) +
        ', counted at ≥ ' + Number(pv.count_conf).toFixed(4)
      : 'no catsweep.json yet: run init';

    const cnt = [];
    if (st) {
      cnt.push('all-time: ' + n(done) + ' of ' + n(total) + ' frames in the store');
      cnt.push(n(st.boxes_total) + ' boxes stored');
      cnt.push(n(st.positives) + ' frames with any box ≥ 0.05');
    } else if (plan.total) {
      cnt.push('planned: ' + n(plan.total) + ' frames over ' + n(plan.pairs) + ' cell × drive folders in ' +
               n(plan.cells) + ' cells, ' + n(plan.shards) + ' shards of 4,000 (worklist ' + plan.sha256 + ')');
    } else {
      cnt.push('no worklist yet: run init (below) to copy the dog sweep\'s frozen worklist into data/sweep');
    }
    if (c.files_total && c.frames_read) {
      cnt.push(n(c.frames_hit) + ' detector hits: distinct frames with a box ≥ ' + Number(c.thr).toFixed(4) +
               ' (' + pct(c.frames_hit, c.frames_read).toFixed(3) + '% of the frames read so far; before the cat gate)');
    }
    const gg = j.gate || {};
    if (gg.planned && gg.judged) {
      cnt.push('cat gate: ' + n(gg.cat_frames) + ' cat frames so far (' + n(gg.cats) + ' cat boxes of ' +
               n(gg.judged) + ' judged boxes)');
    }
    el('s-count').textContent = cnt.join(' · ');

    const run = [];
    if (st) {
      run.push((j.live ? 'this run: ' : 'last run: ') + n(st.run_imgs_done) + ' frames · ' +
               n(st.run_positives) + ' with a box · started ' + (st.started_at || '?'));
      if (!j.live) run.push('last update ' + ago(j.age_s));
    }
    const runs = j.runs || [], nr = j.runs_total || runs.length;
    if (runs.length) {
      const r = runs[0];                  // newest first
      run.push(nr + ' run' + (nr === 1 ? '' : 's') + ', newest started ' + (r.started || '?') +
               ' with engine ' + (r.sha8 || '?'));
    }
    el('s-run').textContent = run.join(' · ');

    // per drive: rows committed per drive (the store) over the plan's
    // totals; the rate, queue and stall flags come from the live status
    const drows = [];
    const sd = (st && st.drives) || {};
    const rd = c.rows_by_drive || {};
    const dnames = Object.keys(Object.assign({}, plan.drives || {}, sd)).sort();
    dnames.forEach(function (d) {
      const s = sd[d] || {};
      const tot = (plan.drives || {})[d] || s.total || 0;
      const dn = fromStore ? (rd[d] || 0) : (s.done || 0);
      const tail = n(dn) + ' / ' + n(tot) +
                   (j.live && s.rate ? ' · ' + rate(s.rate) + ' img/s' : '') +
                   (j.live && s.queue_depth ? ' · queue ' + n(s.queue_depth) : '');
      drows.push({ name: d, pct: pct(dn, tot), tail: tail, done: tot && dn >= tot,
                   idle: !dn, stalled: j.live && s.stalled });
    });
    bars(el('s-drives'), drows, 'no drives: there is no worklist yet');

    // per region: exact rows from the store over the plan; status.json's
    // percentages are rounded to 0.1, so 99.95% would read as complete
    const sr = (st && st.regions) || {};
    const pr = plan.regions || {};
    const rr = c.rows_by_region || {};
    const rows = Object.keys(Object.assign({}, pr, sr)).map(function (r) {
      const tot = pr[r] || 0;
      const dn = fromStore ? (rr[r] || 0) : null;
      const p2 = dn !== null ? pct(dn, tot) : Math.min(Number(sr[r] || 0), 99.9);
      return { name: r.replace(/_/g, ' '), pct: p2, done: dn !== null && tot > 0 && dn >= tot,
               idle: p2 <= 0, tail: (dn !== null ? n(dn) + ' / ' : '') + n(tot) + ' frames' };
    });
    rows.sort(function (a, b) {
      const ga = a.done ? 1 : a.idle ? 2 : 0, gb = b.done ? 1 : b.idle ? 2 : 0;
      if (ga !== gb) return ga - gb;
      if (ga === 0) return b.pct - a.pct;
      return a.name < b.name ? -1 : 1;
    });
    const live = rows.filter(function (r) { return !r.done && !r.idle; }).length;
    const fin = rows.filter(function (r) { return r.done; }).length;
    el('s-regionsh').textContent = rows.length
      ? 'per region · ' + (j.live ? live + ' of ' + rows.length + ' in progress'
                                  : fin + ' of ' + rows.length + ' complete')
      : 'per region';
    bars(el('s-regions'), rows, 'no regions: there is no worklist yet');

    // errors
    const eh = el('s-errs');
    eh.textContent = '';
    const errs = (st && st.errors) || {};
    const tot = Object.keys(errs).reduce(function (a, k) { return a + (Number(errs[k]) || 0); }, 0);
    if (!st) {
      eh.appendChild(mk('p', 'note', 'none yet: the sweep has not run'));
    } else {
      eh.appendChild(mk('p', tot ? 'note warn' : 'note', tot ? n(tot) + ' frames failed' : '0 errors'));
      if (tot) {
        const dl = mk('dl', 'kv');
        Object.keys(errs).sort().forEach(function (k) {
          if (!errs[k]) return;
          dl.appendChild(mk('dt', null, k));
          dl.appendChild(mk('dd', null, n(errs[k])));
        });
        eh.appendChild(dl);
      }
      if (st.last_error) eh.appendChild(mk('p', 'note path', 'last: ' + st.last_error));
    }

    const meta = [];
    if (st) {
      meta.push(['run id', st.run_id]);
      meta.push(['gen', st.gen]);
      if (st.boxes_per_img != null) meta.push(['boxes / frame', Number(st.boxes_per_img).toFixed(3)]);
      if (j.live && st.gpu) {
        const q = function (v) { return v == null ? '?' : v; };
        meta.push(['gpu', q(st.gpu.util) + '% · ' + q(st.gpu.temp) + ' °C · ' +
                   (st.gpu.mem_used_mb == null ? '?' : n(st.gpu.mem_used_mb)) + ' / ' +
                   (st.gpu.mem_total_mb == null ? '?' : n(st.gpu.mem_total_mb)) + ' MiB']);
      }
      if (j.pids && j.pids.length) meta.push(['process', 'pid ' + j.pids.join(', ')]);
    } else {
      meta.push(['state', 'nothing has run yet']);
    }
    if (pv) meta.push(['set up', pv.created || '?']);
    CR.kv(el('s-meta'), meta);
  }

  function drawGate(j) {
    const g = j.gate || {}, pv = j.provenance || {};
    el('g-model').textContent = (pv.gate || 'catgate_cv_v1 dino_gate final') +
      (pv.gate_threshold ? ' · cat at p ≥ ' + Number(pv.gate_threshold).toFixed(3) : '');
    if (!g.planned) {
      ['g-pct', 'g-done', 'g-cats', 'g-catb', 'g-errs', 'g-rate'].forEach(function (id) {
        el(id).textContent = '—';
      });
      el('g-pctf').textContent = '';
      el('g-donef').textContent = '';
      el('g-catbf').textContent = '';
      el('g-fill').style.width = '0%';
      el('g-bar').setAttribute('aria-valuenow', '0');
      el('g-note').textContent = 'Not planned yet. The cat gate judges every detector box at conf ≥ ' +
        Number((j.counts || {}).thr || 0).toFixed(3) + ' once the detector sweep has finished: ' +
        'gate plan, then gate run (below). A hit is a cat when the gate gives it p ≥ the threshold.';
      return;
    }
    el('g-pct').textContent = Number(g.pct).toFixed(2) + '%';
    el('g-pctf').textContent = 'of ' + n(g.rows) + ' boxes';
    el('g-done').textContent = n(g.done);
    el('g-donef').textContent = n(g.images) + ' frames in the plan';
    el('g-cats').textContent = n(g.cat_frames);
    el('g-catsf').textContent = 'distinct frames';
    el('g-catb').textContent = n(g.cats);
    el('g-catbf').textContent = g.judged ? pct(g.cats, g.judged).toFixed(1) + '% of judged boxes' : '';
    el('g-errs').textContent = n(g.errors);
    el('g-rate').textContent = g.running ? rate(g.box_s) : '—';
    el('g-fill').style.width = Number(g.pct).toFixed(3) + '%';
    el('g-bar').setAttribute('aria-valuenow', Number(g.pct).toFixed(2));
    el('g-note').textContent = (GSTATE[g.state] || [g.state])[0] + ' · ' + n(g.shards) +
      ' shard' + (g.shards === 1 ? '' : 's') + ' written · planned ' + (g.created || '?') +
      (g.partial ? ' while the sweep was at ' + n(g.sweep_rows) + ' of ' + n(g.worklist_total) +
                   ' frames: plan again after it finishes to add the rest' : '');
  }

  async function loadTiles(force) {
    if (!force && Date.now() - tilesAt < TILES_MS) return;
    tilesAt = Date.now();
    let r;
    const asked = store, host = el('s-tiles');
    // asked for by a person, or nothing to show yet: say the strip is coming
    if (force || !host.children.length) {
      host.classList.add('reloading');
      el('s-tilesnote').textContent = 'Loading detector hits…';
    }
    try { r = await CR.api('/api/sweep/recent' + q()); } catch (e) {
      if (asked === store) {
        host.classList.remove('reloading');
        el('s-tilesnote').textContent = 'The strip could not be loaded. Shuffle to try again.';
      }
      return;
    }
    if (asked !== store) return;       // the picker moved on while this was loading
    host.classList.remove('reloading');
    host.textContent = '';
    el('s-tilesnote').textContent = r.items.length
      ? 'A random ' + r.items.length + ' of the boxes at conf ≥ ' + Number(r.thr).toFixed(3) +
        ' in the ' + r.files + ' newest shard parts. These are detector hits, before the cat gate, ' +
        'so dogs and livestock show up here too. Click one for the frame around it.'
      : (r.files ? 'No box at conf ≥ ' + Number(r.thr).toFixed(3) + ' in the ' + r.files +
                   ' newest shard parts.'
                 : 'Nothing yet: the strip fills once the sweep has committed its first shard part.');
    r.items.forEach(function (it) {
      const b = mk('button');
      b.type = 'button';
      b.title = it.image_id + ' · ' + it.region.replace(/_/g, ' ') + ' · ' + it.drive +
                ' · conf ' + it.conf;
      const img = mk('img');
      img.loading = 'lazy';
      img.alt = 'detection ' + it.image_id;
      img.src = '/api/sweep/crop?w=320&key=' + encodeURIComponent(it.key);
      b.appendChild(img);
      b.appendChild(mk('span', 'badge', it.conf.toFixed(2)));
      b.addEventListener('click', function () { openFull(it, b); });
      host.appendChild(b);
    });
  }

  let opener = null;
  function openFull(it, from) {
    const cap = el('s-full-cap'), im = el('s-full-img');
    cap.textContent = it.image_id + ' · ' + it.region.replace(/_/g, ' ') + ' · conf ' + it.conf;
    im.removeAttribute('src');          // never the previous frame under the new caption
    im.alt = 'the frame around detection ' + it.image_id;
    im.onerror = function () {
      cap.textContent = it.image_id + ' · could not be loaded (Shuffle for a fresh strip)';
    };
    im.src = '/api/sweep/crop?view=context&w=1400&key=' + encodeURIComponent(it.key);
    opener = from;
    el('s-full').hidden = false;
    el('s-full-close').focus();
  }
  function closeFull() {
    el('s-full').hidden = true;
    el('s-full-img').removeAttribute('src');
    if (opener) opener.focus();
    opener = null;
  }

  function setStage(s) {
    stage = s;
    ['detect', 'gate'].forEach(function (k) {
      const on = k === s;
      el('s-' + k).hidden = !on;
      const t = el('s-tab-' + k);
      t.classList.toggle('on', on);
      t.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    try { localStorage.setItem('catdash_sweep_stage', s); } catch (e) { /* private mode */ }
    if (last && !busy) drawPill(last);  // while a store loads the pill says so
  }

  async function load() {
    const asked = store;
    const j = await CR.api('/api/sweep/overview' + q());
    if (asked !== store) return;       // the picker moved on: its own load is on the way
    if (!store) store = j.store;
    last = j;
    clearBusy();
    drawStores(j);
    drawPill(j);
    drawDetect(j);
    drawGate(j);
    if (stage === 'detect' && !document.hidden && (j.live || !tilesAt)) loadTiles(false);
    if (timer) clearTimeout(timer);
    timer = setTimeout(function () { reload(); },
                       (j.live || j.state === 'starting' || (j.gate && j.gate.running)) &&
                       !document.hidden ? LIVE_MS : IDLE_MS);
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!CR.requires(['s-state', 's-readout', 's-updated', 's-pct', 's-pctf', 's-fill', 's-bar',
                      's-done', 's-donef', 's-eta', 's-etaf', 's-cats', 's-catsf', 's-now',
                      's-sus', 's-spark', 's-model', 's-count', 's-run', 's-drives',
                      's-regions', 's-regionsh', 's-errs', 's-meta', 's-tiles', 's-tilesnote',
                      's-shuffle', 's-detect', 's-gate', 's-tab-detect', 's-tab-gate',
                      'g-model', 'g-pct', 'g-pctf', 'g-done', 'g-donef', 'g-cats', 'g-catsf',
                      'g-catb', 'g-catbf', 'g-errs', 'g-rate',
                      'g-fill', 'g-bar', 'g-note', 's-full', 's-full-img', 's-full-cap',
                      's-full-close'])) return;
    let saved = null;
    try { saved = localStorage.getItem('catdash_sweep_stage'); } catch (e) { /* private mode */ }
    setStage(saved === 'gate' ? 'gate' : 'detect');
    ['detect', 'gate'].forEach(function (k) {
      el('s-tab-' + k).addEventListener('click', function () {
        setStage(k);
        if (k === 'detect') loadTiles(true);
      });
    });
    el('s-shuffle').addEventListener('click', function () { loadTiles(true); });
    const full = el('s-full');
    full.addEventListener('click', function (e) { if (e.target === full) closeFull(); });
    el('s-full-close').addEventListener('click', closeFull);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !full.hidden) closeFull();
    });
    reload = CR.watchdog(load, { label: 'the sweep page' });
    document.addEventListener('visibilitychange', function () {
      if (!document.hidden) reload();
    });
    setBusy('');
    reload();
  });

  return { last: function () { return last; } };
})();
