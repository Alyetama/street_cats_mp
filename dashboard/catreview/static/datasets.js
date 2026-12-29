/* Datasets.
 *
 * Two things on one page. The label export: what would come out of one run now
 * (computed from the database, never by dry-running one), what came out of the
 * previous ones (read from each export's own report), and Build. And the
 * training sets of the cat detector and the cat gate, read from the record
 * each build left; nothing here builds one of those.
 *
 * The export is a JOB, not a request. /api/export still exists and still runs
 * inline -- the CLI and the overview button use it -- but a real export here is
 * ~15,400 symlinks and ~100 crop re-cuts off four drives, and this site is
 * served through a tunnel whose origin timeout would cut that request off while
 * the work carried on writing. So the button starts something and the page
 * watches it.
 */
(function () {
  function el(id) { return document.getElementById(id); }

  var last = null;
  var reload = null;
  var timer = null;

  function params() {
    var p = new URLSearchParams();
    p.set('queue', el('d-queue').value);
    p.set('val_frac', el('d-valfrac').value || '0.2');
    return p;
  }

  function drawPreview(j) {
    var p = j.preview || {};
    CR.kv(el('d-preview'), [
      ['labels that would go in', Number(p.n_labels || 0).toLocaleString()],
      ['sequences', Number(p.n_sequences || 0).toLocaleString()],
      ['of those, val', Number(p.n_sequences_val || 0).toLocaleString() +
                        ' (' + Math.round(100 * (p.n_sequences_val || 0) /
                                          Math.max(1, p.n_sequences || 0)) + '%)'],
      ['detection labels', Number(p.detection_labels || 0).toLocaleString()],
      ['queue', p.queue],
      ['split salt', p.split_salt],
    ]);

    // The class mix, in the one order the whole application uses.
    var mix = el('d-mix');
    mix.innerHTML = '';
    var items = CR.LABELS.map(function (lab) {
      return { label: lab, n: (p.by_label || {})[lab] || 0, color: CR.hex(lab) };
    });
    // charts.js is loaded by this page, but a missing figure must not cost
    // the counts beside it: the same mistake as gating the map's panels on its
    // geometry, which blanked that whole tab.
    if (typeof CH !== 'undefined' && items.some(function (d) { return d.n > 0; })) {
      CH.stackedShare(mix, { items: items, total: p.n_labels || 0 });
    }

    el('d-readout').textContent =
      Number(p.n_labels || 0).toLocaleString() + ' labels · ' +
      Number(p.n_sequences || 0).toLocaleString() + ' sequences';
  }

  /* The two things an export cannot tell you afterwards: that the detection
   * layout will be empty, and that a drive holding source frames is missing.
   * Both are reported in the export's own report only as a number, after the
   * build, by which time the artefact already exists and looks fine. */
  function drawWarnings(j) {
    var p = j.preview || {};
    var host = el('d-warnings');
    host.innerHTML = '';
    var any = false;

    if ((p.detection_labels || 0) === 0 && (p.detection_backlog || 0) > 0) {
      any = true;
      host.appendChild(note(
        'The detection layout will be empty. yolo_<date>/ is built only from ' +
        'frame_boxes labels and none of the ' +
        Number(p.detection_backlog).toLocaleString() + ' frame tasks has been ' +
        'reviewed, so the export writes four empty directories beside a ' +
        'dataset.yaml that looks valid. A trainer pointed at it reports a ' +
        'dataset error rather than the reason.'));
    }

    var gone = (p.frame_roots || []).filter(function (r) { return !r.reachable; });
    if (gone.length) {
      any = true;
      var n = gone.reduce(function (t, r) { return t + r.n; }, 0);
      host.appendChild(note(
        n.toLocaleString() + ' of ' + Number(p.frames_total || 0).toLocaleString() +
        ' candidates have frames on a drive that is not mounted (' +
        gone.map(function (r) { return r.mount; }).join(', ') + '). ' +
        'Their crops still export — those are linked from this disk — but any ' +
        'corrected crop whose frame lives there cannot be re-cut, and is ' +
        'quietly replaced by the detector’s original rectangle.'));
      var tbl = document.createElement('table');
      tbl.className = 'tbl';
      var tb = document.createElement('tbody');
      (p.frame_roots || []).forEach(function (r) {
        var tr = document.createElement('tr');
        [r.reachable ? 'mounted' : 'MISSING', r.mount,
         Number(r.n).toLocaleString()].forEach(function (v, i) {
          var td = document.createElement('td');
          if (i === 2) td.className = 'num';
          if (i === 0 && !r.reachable) td.className = 'status failed';
          td.textContent = v;
          tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
      tbl.appendChild(tb);
      host.appendChild(tbl);
    }
    el('d-warnpanel').hidden = !any;
  }

  function note(text) {
    var p = document.createElement('p');
    p.className = 'note';
    p.textContent = text;
    return p;
  }

  function drawExports(j) {
    var tb = el('d-exports');
    tb.innerHTML = '';
    var rows = j.exports || [];
    (rows).forEach(function (e) {
      var tr = document.createElement('tr');
      var cells = [
        e.date,
        Number(e.n_labels || 0).toLocaleString(),
        Number(e.n_sequences_val || 0).toLocaleString(),
        e.products_present ? 'on disk' : 'report only',
      ];
      cells.forEach(function (v, i) {
        var td = document.createElement('td');
        if (i === 1 || i === 2) td.className = 'num';
        if (i === 3 && !e.products_present) td.className = 'status';
        td.textContent = v;
        tr.appendChild(td);
      });
      tr.title = e.report_path;
      tb.appendChild(tr);
    });
    el('d-exportnote').textContent = rows.length
      ? (rows.filter(function (e) { return !e.products_present; }).length
          ? 'A row marked "report only" is an export whose products have since ' +
            'been deleted. The report is then the only record that it happened.'
          : '')
      : 'No export has been built yet. data/labels/exports/ is empty.';
    el('d-dir').textContent = j.export_dir || '';
  }

  function drawJob(j) {
    var running = (j.lanes && j.lanes.holders && j.lanes.holders.export) || null;
    var jobs = j.jobs || [];
    var show = running || jobs[0] || null;
    el('d-jobpanel').hidden = !show;
    if (show) CRJobs.card(el('d-job'), show, act);
    el('d-build').disabled = !!running;
    el('d-build').textContent = running ? 'A build is running' : 'Build an export';
  }

  async function act(what, job) {
    try {
      if (await CRJobs.act(what, job)) reload();
    } catch (e) {
      CR.flash(String((e && e.message) || e), 6000, true);
    }
  }

  async function build() {
    var body = {
      val_frac: parseFloat(el('d-valfrac').value || '0.2'),
      queue: el('d-queue').value,
      copy_images: el('d-copy').checked,
    };
    if (!window.confirm(
        'Build an export now?\n\nIt writes into ' +
        (last && last.export_dir ? last.export_dir : 'the exports directory') +
        ' and REPLACES any export already written under today’s date.')) {
      return;
    }
    el('d-build').disabled = true;
    try {
      await CR.api('/api/datasets/build', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      CR.flash('The export has started.');
    } catch (e) {
      CR.flash(String((e && e.message) || e), 8000, true);
    }
    reload();
  }

  /* The training sets of the two models, as the server read them off each
   * build's own record: one column per model, newest first. Redrawn only
   * when the answer changes -- the page polls, and a redraw would shut the
   * list of stages somebody had just opened. */
  var setsDrawn = null;

  function mk(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }

  function named(tag, name, text) {
    var n = mk(tag);
    if (name) {
      n.appendChild(mk('code', null, name));
      n.appendChild(document.createTextNode(' '));
    }
    n.appendChild(document.createTextNode(text || ''));
    return n;
  }

  function setCard(s) {
    var card = mk('article', 'dset');
    var head = mk('div', 'dhead');
    head.appendChild(mk('h3', 'mname', s.name));
    if (s.latest) head.appendChild(mk('span', 'tag quiet', 'latest'));
    card.appendChild(head);
    card.appendChild(mk('p', 'mhint', s.what));

    var dl = mk('dl');
    CR.kv(dl, [['built', s.built || 'not recorded']].concat(s.rows || [])
                .concat([['files', s.files]]));
    card.appendChild(dl);

    if ((s.tests || []).length) {
      card.appendChild(mk('div', 'micro', 'frozen tests, never trained on'));
      var tl = mk('ul', 'dlist');
      s.tests.forEach(function (t) { tl.appendChild(named('li', t.name, t.text)); });
      card.appendChild(tl);
    }

    card.appendChild(mk('div', 'micro', 'trained on it'));
    if ((s.used || []).length) {
      var ul = mk('ul', 'dlist');
      s.used.forEach(function (u) {
        var li = named('li', u.run, u.text);
        if (u.in_use) li.className = 'on';
        ul.appendChild(li);
      });
      card.appendChild(ul);
    } else {
      card.appendChild(mk('p', 'mhint', 'No run on this disk names it as its training set.'));
    }

    if ((s.steps || []).length) {
      var d = mk('details', 'dsteps');
      d.appendChild(mk('summary', null, 'How it was built'));
      var ol = mk('ol', 'dlist');
      s.steps.forEach(function (st) { ol.appendChild(named('li', st[0], st[1])); });
      d.appendChild(ol);
      card.appendChild(d);
    }
    return card;
  }

  function drawSets(j) {
    var sets = j.sets || {};
    var sig = JSON.stringify(sets);
    if (sig === setsDrawn) return;
    setsDrawn = sig;
    var host = el('d-sets');
    host.innerHTML = '';
    [['detector', 'cat detector'], ['gate', 'cat gate']].forEach(function (k) {
      var col = mk('div', 'dcol');
      col.appendChild(mk('div', 'micro', k[1]));
      var rows = sets[k[0]] || [];
      if (!rows.length) {
        col.appendChild(mk('p', 'mhint', 'No training set of the ' + k[1] +
                                         ' has left a record on this disk.'));
      }
      rows.forEach(function (s) { col.appendChild(setCard(s)); });
      host.appendChild(col);
    });
  }

  async function load() {
    var j = await CR.api('/api/datasets?' + params().toString());
    last = j;
    drawPreview(j);
    drawWarnings(j);
    drawExports(j);
    drawJob(j);
    drawSets(j);

    // One timer, re-armed from the answer: fast while something is running,
    // slow when nothing is. A fixed interval either hammers an idle page or
    // makes a live one feel broken.
    var live = !!(j.lanes && j.lanes.holders && j.lanes.holders.export);
    if (timer) clearTimeout(timer);
    timer = setTimeout(function () { reload(); },
                       live ? CRJobs.LIVE_MS : CRJobs.IDLE_MS);
    var host = el('d-job');
    if (live && host && host._crLog) CRJobs.pullLog(j.lanes.holders.export.id, host._crLog);
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!CR.requires(['d-queue', 'd-valfrac', 'd-copy', 'd-build', 'd-readout',
                      'd-preview', 'd-mix', 'd-warnpanel', 'd-warnings',
                      'd-jobpanel', 'd-job', 'd-exports', 'd-exportnote',
                      'd-dir', 'd-sets'])) return;
    reload = CR.watchdog(load, { label: 'the dataset page' });
    ['d-queue', 'd-valfrac'].forEach(function (id) {
      el(id).addEventListener('change', function () { reload(); });
    });
    el('d-build').addEventListener('click', build);
    // A page left open in a background tab should not keep polling a job.
    document.addEventListener('visibilitychange', function () {
      if (!document.hidden) reload();
    });
    reload();
  });
})();
