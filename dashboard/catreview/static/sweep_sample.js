/* The Sweep sample page: a random handful of one sweep store's boxes.
 *
 * Everything is one GET, /api/sweep/sample, whose reply carries the boxes
 * drawn, how many matched, and the country list counted under the other
 * filters. The filters live in the address bar, so a reload (or a link sent
 * to someone) shows the same handful: the server draws by seed, and the seed
 * only changes on "New sample".
 *
 * A picture is asked for by store and row number of the store's index, with
 * the index's stamp; no path and no drive is ever in this page.
 */
'use strict';

const CRSample = (function () {
  const FIELDS = ['kind', 'country', 'sort', 'n', 'det_lo', 'det_hi', 'gate_lo', 'gate_hi'];
  const INPUT = { kind: 'q-kind', country: 'q-country', sort: 'q-sort', n: 'q-n',
                  det_lo: 'q-dlo', det_hi: 'q-dhi', gate_lo: 'q-glo', gate_hi: 'q-ghi' };
  const DEFAULTS = { kind: 'cats', country: '', sort: 'random', n: '48',
                     det_lo: '', det_hi: '', gate_lo: '', gate_hi: '' };
  const KIND_WORDS = {
    cats: 'boxes the cat gate judged a cat',
    not_cats: 'boxes the cat gate judged not a cat',
    judged: 'boxes the cat gate judged',
    all: 'boxes the detector stored',
    unjudged: 'boxes the detector stored and the cat gate never saw',
  };
  let store = null, seed = null, last = null, asked = 0, at = -1, opener = null, typing = null;

  function el(id) { return document.getElementById(id); }
  function mk(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function num(v) { return Number(v).toLocaleString('en-US'); }
  function score(v) { return Number(v).toFixed(2); }
  function place(it) { return it.country || it.iso3 || 'no country'; }

  function state() {
    const s = {};
    FIELDS.forEach(function (k) { s[k] = el(INPUT[k]).value.trim(); });
    return s;
  }
  function query(s) {
    const p = new URLSearchParams();
    if (store) p.set('store', store);
    FIELDS.forEach(function (k) { if (s[k] !== '' && s[k] !== DEFAULTS[k]) p.set(k, s[k]); });
    if (seed !== null) p.set('seed', seed);
    return p;
  }

  function markStore() {
    el('q-stores').querySelectorAll('button').forEach(function (b) {
      const on = b.dataset.store === store;
      b.classList.toggle('on', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
  }

  function drawCountries(j) {
    const sel = el('q-country'), want = j.country || '';
    const all = j.countries.reduce(function (a, c) { return a + c.n; }, 0) + (j.no_country || 0);
    sel.textContent = '';
    const add = function (value, text) {
      const o = mk('option', null, text);
      o.value = value;
      sel.appendChild(o);
    };
    add('', 'all countries (' + num(all) + ')');
    let seen = want === '';
    j.countries.forEach(function (c) {
      add(c.iso3, (c.name || c.iso3) + ' (' + num(c.n) + ')');
      if (c.iso3 === want) seen = true;
    });
    if (j.no_country) add('none', 'no country recorded (' + num(j.no_country) + ')');
    if (want === 'none' && j.no_country) seen = true;
    // a country the other filters have emptied stays selectable, so the
    // control never shows a choice the reader did not make
    if (!seen) add(want, (want === 'none' ? 'no country recorded' : want) + ' (0)');
    sel.value = want;
  }

  // the verdict is said in words; the dot only repeats it, because the class
  // colours are bright enough for a mark and not always for 10px type
  function badge(it) {
    if (it.verdict !== 'cat' && it.verdict !== 'not_cat') return null;
    const cat = it.verdict === 'cat';
    const b = mk('span', 'sbadge gate ' + (cat ? 'cat' : 'not'));
    b.appendChild(mk('span', 'dot'));
    b.appendChild(document.createTextNode((cat ? 'cat ' : 'not cat ') + score(it.p_cat)));
    return b;
  }
  function words(it) {
    const gate = it.verdict === 'cat' ? 'gate ' + score(it.p_cat) + ', a cat'
      : it.verdict === 'not_cat' ? 'gate ' + score(it.p_cat) + ', not a cat'
      : it.verdict === 'error' ? 'the gate could not read it' : 'not sent to the gate';
    return 'detector ' + score(it.conf) + ' · ' + gate + ' · ' + place(it);
  }
  function src(it, view, w) {
    return '/api/sweep/sample/crop?store=' + encodeURIComponent(last.store) + '&row=' + it.row +
           '&v=' + encodeURIComponent(last.v) + (view ? '&view=' + view : '') + '&w=' + w;
  }

  function drawGrid(j) {
    const host = el('q-grid');
    host.textContent = '';
    j.items.forEach(function (it, i) {
      const b = mk('button', 'scard');
      b.type = 'button';
      b.title = words(it);
      const well = mk('span', 'swell');
      const img = mk('img');
      img.loading = 'lazy';
      img.alt = words(it);
      // a crop is cut from a photo on a spinning disk; say so while it is on its way
      well.classList.add('wait');
      img.onload = function () { well.classList.remove('wait'); };
      img.onerror = function () { well.classList.remove('wait'); well.classList.add('gone'); };
      img.src = src(it, '', 320);
      well.appendChild(img);
      well.appendChild(mk('span', 'sbadge det', 'det ' + score(it.conf)));
      const g = badge(it);
      if (g) well.appendChild(g);
      b.appendChild(well);
      b.appendChild(mk('span', 'splace', place(it)));
      b.addEventListener('click', function () { openFull(i, b); });
      host.appendChild(b);
    });
  }

  function drawNotes(j) {
    const info = j.info, src0 = j.sources.filter(function (s) { return s.key === j.store; })[0];
    const label = src0 ? src0.label : j.store;
    el('q-readout').textContent = j.total
      ? num(j.items.length) + ' of ' + num(j.total) + ' matching boxes'
      : 'no box matches';
    el('q-built').textContent = label + ' · indexed ' + String(info.built || '').slice(0, 10);
    const floor = info.gate_conf_floor, thr = info.gate_threshold;
    el('q-about').textContent = label + ' (' + (info.detector || 'detector') + '): ' +
      num(info.boxes) + ' boxes stored from detector score ' + info.detector_conf_floor + ' up. ' +
      'The cat gate judged the ' + num(info.judged) + ' at ' + floor + ' or more: ' +
      num(info.cats) + ' cats (gate score ' + Number(thr).toFixed(3) + ' or more), ' +
      num(info.not_cats) + ' not cats. ' + num(info.unjudged) + ' were never sent to it. ' +
      'No person has checked any of these.';
    const st = el('q-stale');
    st.hidden = !info.stale;
    st.textContent = info.stale
      ? 'The sweep or the gate has written to this store since the index was built, so the ' +
        'newest boxes are not in it. Rebuild it from a terminal: tools/catsweep/catsample.py build'
      : '';
    const e = el('q-empty');
    e.hidden = j.total > 0;
    e.textContent = j.total > 0 ? ''
      : 'No ' + KIND_WORDS[j.kind] + ' match these filters (' + num(j.in_kind) +
        ' before the score and country filters). Widen a score range or clear the filters.';
    el('q-gatebox').classList.toggle('off', j.kind === 'unjudged');
    el('q-glo').disabled = el('q-ghi').disabled = j.kind === 'unjudged';
  }

  async function load(newSeed) {
    if (newSeed) seed = null;
    const mine = ++asked, s = state();
    el('q-readout').textContent = 'drawing…';
    let j;
    try {
      j = await CR.api('/api/sweep/sample?' + query(s).toString());
    } catch (e) {
      if (mine !== asked || e.signedOut) return;
      if (e.status === 404 && store) {  // a link to a store that is no longer indexed
        store = null;
        seed = null;
        return load(false);
      }
      el('q-readout').textContent = 'could not draw a sample';
      el('q-empty').hidden = false;
      el('q-empty').textContent = 'The sample could not be drawn: ' + e.message + '.';
      el('q-grid').textContent = '';
      return;
    }
    if (mine !== asked) return;         // a newer request is on its way
    if (j.rebuilding || !j.info) {
      el('q-readout').textContent = 'the index is being rebuilt';
      el('q-grid').textContent = '';
      el('q-empty').hidden = false;
      el('q-empty').textContent = 'This store\'s index is being rebuilt. Try again in a minute.';
      return;
    }
    last = j;
    store = j.store;
    seed = j.seed;
    // the server is the authority on what was applied: a score typed as 7
    // comes back as 1, an unknown sort as random
    // ... but never under the cursor: a box still being typed in is left alone
    FIELDS.forEach(function (k) {
      const inp = el(INPUT[k]), v = j[k];
      if (k === 'country' || inp === document.activeElement) return;
      const text = (v === null || v === undefined) ? '' : String(v);
      if (inp.type === 'number' && inp.value !== '' && text !== '' &&
          Number(inp.value) === Number(text)) return;
      inp.value = text;
    });
    markStore();
    drawCountries(j);
    drawNotes(j);
    drawGrid(j);
    history.replaceState(null, '', location.pathname + '?' + query(state()).toString());
  }

  function show(i) {
    const it = last.items[i];
    if (!it) return;
    at = i;
    const cap = el('q-full-cap'), im = el('q-full-img');
    cap.textContent = words(it);
    const pos = (i + 1) + ' of ' + last.items.length;
    // a frame is cut from a photo on a spinning disk: it can take seconds
    el('q-full-pos').textContent = pos + ' · loading…';
    el('q-full-meta').textContent = 'photo ' + it.image_id + ' · box ' + (it.det_idx + 1) +
      ' in it, ' + it.w + ' × ' + it.h + ' px · ' + String(it.region || '').replace(/_/g, ' ') +
      ' · the box is outlined in the frame';
    im.removeAttribute('src');          // never the previous frame under the new caption
    im.alt = 'the frame around the box: ' + words(it);
    im.classList.add('wait');
    im.onload = function () {
      if (at !== i) return;
      im.classList.remove('wait');
      el('q-full-pos').textContent = pos;
    };
    im.onerror = function () {
      if (at !== i) return;
      el('q-full-pos').textContent = pos;
      cap.textContent = 'This frame could not be loaded (the photo may have moved, or the ' +
                        'index was rebuilt: draw a new sample)';
    };
    im.src = src(it, 'context', 1400);
    el('q-prev').disabled = i <= 0;
    el('q-next').disabled = i >= last.items.length - 1;
  }
  function openFull(i, from) {
    opener = from;
    el('q-full').hidden = false;
    show(i);
    el('q-full-close').focus();
  }
  function closeFull() {
    el('q-full').hidden = true;
    el('q-full-img').removeAttribute('src');
    if (opener && document.contains(opener)) opener.focus();
    opener = null;
    at = -1;
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!CR.requires(['q-stores', 'q-kind', 'q-country', 'q-sort', 'q-n', 'q-dlo', 'q-dhi',
                      'q-glo', 'q-ghi', 'q-gatebox', 'q-reset', 'q-draw', 'q-readout', 'q-built',
                      'q-stale', 'q-about', 'q-grid', 'q-empty', 'q-full', 'q-full-cap',
                      'q-full-pos', 'q-full-meta', 'q-full-img', 'q-prev', 'q-next',
                      'q-full-close'])) return;
    const p = new URLSearchParams(location.search);
    store = p.get('store');
    seed = p.get('seed');
    FIELDS.forEach(function (k) {
      const v = p.get(k);
      if (v === null) return;
      const inp = el(INPUT[k]);
      if (k === 'country') {            // its options arrive with the first reply
        const o = mk('option', null, v);
        o.value = v;
        inp.appendChild(o);
      }
      inp.value = v;
    });

    el('q-stores').querySelectorAll('button').forEach(function (b) {
      b.addEventListener('click', function () {
        if (b.dataset.store === store) return;
        store = b.dataset.store;
        markStore();
        load(true);
      });
    });
    ['q-kind', 'q-country', 'q-sort', 'q-n'].forEach(function (id) {
      el(id).addEventListener('change', function () { load(false); });
    });
    ['q-dlo', 'q-dhi', 'q-glo', 'q-ghi'].forEach(function (id) {
      // while typing "0.75" the box passes through "0." and "0.7": wait for a pause
      el(id).addEventListener('input', function () {
        clearTimeout(typing);
        typing = setTimeout(function () { load(false); }, 450);
      });
      el(id).addEventListener('change', function () { clearTimeout(typing); load(false); });
    });
    el('q-draw').addEventListener('click', function () { load(true); });
    el('q-reset').addEventListener('click', function () {
      FIELDS.forEach(function (k) { if (k !== 'n' && k !== 'sort') el(INPUT[k]).value = DEFAULTS[k]; });
      load(false);
    });

    const full = el('q-full');
    full.addEventListener('click', function (e) { if (e.target === full) closeFull(); });
    el('q-full-close').addEventListener('click', closeFull);
    el('q-prev').addEventListener('click', function () { show(at - 1); });
    el('q-next').addEventListener('click', function () { show(at + 1); });
    document.addEventListener('keydown', function (e) {
      if (full.hidden) return;
      if (e.key === 'Escape') closeFull();
      else if (e.key === 'ArrowLeft' && at > 0) show(at - 1);
      else if (e.key === 'ArrowRight' && last && at < last.items.length - 1) show(at + 1);
    });
    load(false);
  });

  return { last: function () { return last; } };
})();
