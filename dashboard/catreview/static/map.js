/* Where the candidates are.
 *
 * echarts, vendored and served from this origin -- the Content-Security-Policy
 * is script-src 'self' and there is no CDN in this application. world.json is
 * echarts' own map geometry, fetched and handed over already parsed: given a
 * STRING, echarts' geoJSON reader falls back to `new Function` when JSON.parse
 * is missing, and that would need 'unsafe-eval' in the policy. An object never
 * reaches that branch.
 *
 * Two kinds of thing can be shown. The candidates people review, narrowed by
 * queue, label and reviewer; and a LAYER, the cats one detector generation
 * found across every photo it swept (tools/catsweep/catmap.py), which nobody
 * has labelled and which those three filters therefore do not apply to. A
 * layer is an option of the "show" selector whose value is "sweep:<store>";
 * the server only offers one for a store whose file has been built.
 *
 * The server bins the counts before they get here. One mark per candidate is
 * 22,000 marks that overlap into a smear at world zoom and tell you nothing;
 * a bin is also the honest unit for the question the page asks.
 */
(function () {
  function el(id) { return document.getElementById(id); }

  var chart = null;
  var worldReady = null;
  var last = null;

  function tok(name, fallback) {
    // The LEXICAL binding, not window.CR: common.js declares `const CR` at
    // script top level, which is a global binding but not a property of
    // window, so `window.CR` was permanently undefined and every token here
    // silently fell back to the hex literal beside it. Harmless only for as
    // long as each fallback happens to equal its token.
    return (typeof CR !== 'undefined' && CR.tok) ? CR.tok(name, fallback) : fallback;
  }

  function num(n) { return Number(n || 0).toLocaleString(); }

  function world() {
    if (worldReady) return worldReady;
    // the same versioned url the page was given, so it follows a deploy
    var src = el('m-map').dataset.world;
    worldReady = fetch(src, { credentials: 'same-origin' })
      .then(function (r) {
        if (!r.ok) throw new Error('world.json answered ' + r.status);
        return r.json();                 // an object, never a string: see above
      })
      .then(function (geo) { echarts.registerMap('world', geo); return true; })
      // A REJECTED promise is still truthy, so caching one latched the tab:
      // the retry the watchdog offers re-awaited the same settled failure,
      // never sent a second request, and only a page reload recovered. Forget
      // it instead, so the next attempt actually refetches.
      .catch(function (e) { worldReady = null; throw e; });
    return worldReady;
  }

  // The store key when the selector is on a detector layer, else null.
  function layerKey() {
    var v = el('m-show').value || '';
    return v.indexOf('sweep:') === 0 ? v.slice(6) : null;
  }

  function params() {
    var p = new URLSearchParams();
    var show = el('m-show').value;
    if (layerKey()) {
      p.set('layer', layerKey());
      p.set('bin', el('m-bin').value || '1');
      return p;
    }
    if (show === 'cat') { p.set('label', 'cat'); p.set('only_labelled', '1'); }
    else if (show === 'labelled') { p.set('only_labelled', '1'); }
    p.set('queue', el('m-queue').value);
    p.set('bin', el('m-bin').value || '1');
    if (el('m-mine').checked) p.set('mine', '1');
    return p;
  }

  // Area of the mark carries the count, not its radius: a radius that scales
  // with n makes ten look like a hundred.
  function sizeOf(n, max) {
    var s = Math.sqrt(n / Math.max(1, max));
    return 4 + s * 26;
  }

  // Which number the "show" selector is asking about, and the bins that have
  // any of it. Shared by both halves of the render.
  function selection(j) {
    var showing = j.layer ? 'sweep' : el('m-show').value;
    var key = showing === 'cat' ? 'n_cat' : (showing === 'labelled' ? 'n_labelled' : 'n');
    return { showing: showing, key: key,
             pts: (j.points || []).filter(function (p) { return p[key] > 0; }) };
  }

  function drawChart(j, sel) {
    var key = sel.key, pts = sel.pts;
    var max = pts.reduce(function (m, p) { return Math.max(m, p[key]); }, 1);
    // a person's "cat" and the detector's are not the same claim, so they do
    // not share a colour: green is a confirmed cat everywhere on this board
    var colour = sel.showing === 'cat' ? tok('cat', '#2eaa7b')
               : (sel.showing === 'sweep' ? tok('unsure', '#8d82e6') : tok('acc', '#f0a53a'));

    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item',
        backgroundColor: tok('panel', '#20252c'),
        borderColor: tok('line', '#545b66'),
        textStyle: { color: tok('ink', '#e3e8f0'), fontSize: 12 },
        formatter: function (o) {
          var d = o.data && o.data.raw;
          if (!d) return '';
          if (sel.showing === 'sweep') {
            return '<b>' + d.lat.toFixed(2) + ', ' + d.lon.toFixed(2) + '</b><br>' +
                   num(d.n) + (d.n === 1 ? ' cat' : ' cats') + ' found by the detector';
          }
          return '<b>' + d.lat.toFixed(2) + ', ' + d.lon.toFixed(2) + '</b><br>' +
                 num(d.n_cat) + ' cat · ' + num(d.n_labelled) + ' reviewed · ' +
                 num(d.n) + ' candidates';
        }
      },
      geo: {
        map: 'world',
        roam: true,                       // pan and zoom
        center: [0, 10],
        zoom: 1.1,
        itemStyle: {
          areaColor: tok('raised', '#2d323a'),
          borderColor: tok('line', '#545b66'),
          borderWidth: 0.5
        },
        emphasis: { disabled: true },     // countries are the backdrop, not the data
        silent: true
      },
      series: [{
        type: 'scatter',
        coordinateSystem: 'geo',
        data: pts.map(function (p) {
          return { value: [p.lon, p.lat, p[key]], raw: p,
                   symbolSize: sizeOf(p[key], max) };
        }),
        itemStyle: { color: colour, opacity: 0.8,
                     borderColor: tok('panel', '#20252c'), borderWidth: 0.5 },
        large: pts.length > 2000,
        progressive: 4000
      }]
    }, { notMerge: true });
  }

  // Everything beside the map. None of it needs the geometry or the chart --
  // the counts are already in hand -- but it all used to be written inside the
  // same function that drew the scatter, AFTER the basemap had been awaited.
  // One failed world.json therefore took the country table, the stat list, the
  // readout and the note down with it, and the tab went blank for want of a map.
  function drawPanels(j, sel) {
    var key = sel.key, pts = sel.pts;
    var total = pts.reduce(function (t, p) { return t + p[key]; }, 0);
    el('m-count').textContent =
      num(total) + ' in ' + num(pts.length) + (pts.length === 1 ? ' bin' : ' bins');

    // the queue and "only mine" narrow candidates; a layer has neither
    var L = j.layer || null;
    el('m-queue').disabled = !!L;
    el('m-mine').disabled = !!L;
    var head = el('m-chead');
    if (head) {
      var cols = L ? ['iso3', 'cats'] : ['iso3', 'cats', 'reviewed', 'candidates'];
      head.innerHTML = '';
      cols.forEach(function (c, i) {
        var th = document.createElement('th');
        if (i) th.className = 'num';
        th.textContent = c;
        head.appendChild(th);
      });
    }
    if (L) { drawLayerPanels(j, L, total, pts.length); return; }

    var cov = j.coverage || {};
    var missing = (cov.n_tasks || 0) - (cov.n_with_coords || 0);
    CR.kv(el('m-stats'), [
      ['bin size', j.bin_deg + '°'],
      ['occupied bins', num(pts.length)],
      ['cats', num(j.points.reduce(function (t, p) { return t + p.n_cat; }, 0))],
      ['reviewed', num(j.points.reduce(function (t, p) { return t + p.n_labelled; }, 0))],
      ['candidates placed', num(cov.n_with_coords)],
      ['without a position', missing ? num(missing) : null]
    ]);
    el('m-note').textContent = missing
      ? (num(missing) + ' candidate(s) have no recorded position and are not on the map. ' +
         'Run `run_dashboard.py backfill-coords` to place them.')
      : '';

    var tb = el('m-countries');
    tb.innerHTML = '';
    // every row the server sent. It used to cut to 60 of the 144 it is handed
    // with nothing saying so, and the panel is already a 420px scroller, so
    // the cut bought nothing. db.map_countries' own LIMIT 250 is the real bound.
    (j.countries || []).forEach(function (c) {
      var tr = document.createElement('tr');
      [c.iso3, num(c.n_cat), num(c.n_labelled), num(c.n)].forEach(function (v, i) {
        var td = document.createElement('td');
        if (i) td.className = 'num';
        td.textContent = v;                        // textContent, never markup
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }

  // The same two panels for a detector layer. Its numbers are the detector's
  // and the gate's, so nothing here is called "reviewed" or "confirmed".
  function drawLayerPanels(j, L, total, nBins) {
    CR.kv(el('m-stats'), [
      ['detector', L.label],
      ['bin size', j.bin_deg + '°'],
      ['occupied bins', num(nBins)],
      ['cats in view', num(total)],
      ['cats found', num(L.cats)],
      ['in photos', num(L.photos)],
      ['without a position', L.without_position ? num(L.without_position) : null],
      ['without a country', L.without_country ? num(L.without_country) : null],
      ['built', L.built ? String(L.built).slice(0, 10) : null]
    ]);
    el('m-note').textContent =
      'Cats the ' + L.label + ' detector found and the cat gate passed, over every photo ' +
      'it swept. No person has checked them, so some are dogs or other animals.' +
      (L.without_position
        ? ' ' + num(L.without_position) + ' are in photos with no recorded position and ' +
          'are not on the map.'
        : '');
    var tb = el('m-countries');
    tb.innerHTML = '';
    (j.countries || []).forEach(function (c) {
      var tr = document.createElement('tr');
      [c.iso3, num(c.n)].forEach(function (v, i) {
        var td = document.createElement('td');
        if (i) td.className = 'num';
        td.textContent = v;                        // textContent, never markup
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }

  async function load() {
    // The counts first, and the panels drawn from them straight away. They are
    // the answer to the page's question and they do not need a map to be read.
    var j = await CR.api('/api/map?' + params().toString());
    last = j;
    if (!el('m-bin').options.length) {
      (j.bins || [1]).forEach(function (b) {
        var o = document.createElement('option');
        o.value = String(b); o.textContent = b + '°';
        if (b === j.bin_deg) o.selected = true;
        el('m-bin').appendChild(o);
      });
    }
    var sel = selection(j);
    drawPanels(j, sel);

    // Only the chart needs the geometry and the library. If either fails the
    // page keeps everything above and says so, and the throw still reaches the
    // watchdog so its retry is offered -- which now refetches, since world()
    // no longer remembers a failure.
    try {
      await world();
      if (!chart) {
        chart = echarts.init(el('m-map'), null, { renderer: 'canvas' });
        window.addEventListener('resize', function () { chart.resize(); });
      }
      drawChart(j, sel);
    } catch (e) {
      el('m-note').textContent =
        'The map itself could not be drawn (' + ((e && e.message) || e) + '). ' +
        'The counts beside it are complete. ' + el('m-note').textContent;
      throw e;
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!CR.requires(['m-map', 'm-show', 'm-queue', 'm-bin', 'm-mine',
                      'm-count', 'm-stats', 'm-countries', 'm-note'])) return;
    if (typeof echarts === 'undefined') {
      el('m-note').textContent =
        'The map library did not load, so the map cannot be drawn. Everything ' +
        'else on this dashboard is unaffected.';
      return;
    }
    var reload = CR.watchdog(load, { label: 'the map' });
    ['m-show', 'm-queue', 'm-bin', 'm-mine'].forEach(function (id) {
      el(id).addEventListener('change', function () { reload(); });
    });
    document.addEventListener('catdash:annotator', function () { reload(); });
    reload();
  });
})();
