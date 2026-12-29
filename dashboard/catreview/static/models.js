/* The Models page: the detector and the cat gate each sweep ran with.
 *
 * The cards are written by the server; this script switches generation and
 * runs the demos. A demo is one POST of the dropped picture, which answers
 * at once with a run id, and then a GET of that run every second until it
 * is done. The pictures a run made (the frame's preview, the crop the gate
 * saw of each box) are asked for by run id and name -- the page's content
 * policy allows pictures from this server only, so the dropped file itself
 * is never shown from the browser's copy.
 */
'use strict';

const CRModels = (function () {
  const STEP = { detector: 'The detector is looking for animals', gate: 'The cat gate is scoring the boxes' };
  const WHERE = { cuda: 'on the graphics card', cpu: 'on the processor' };
  const MAX_CHIPS = 40, MAX_TAGS = 20;
  let busy = false, opener = null;

  function el(id) { return document.getElementById(id); }
  function mk(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function score(v) { return Number(v).toFixed(2); }
  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : many); }
  function img(run, name) {
    return '/api/models/demo/img?id=' + encodeURIComponent(run.id) + '&name=' + encodeURIComponent(name);
  }

  // ── generations ──────────────────────────────────────────────────────────
  function pick(key, write) {
    const tabs = Array.from(el('m-gens').querySelectorAll('button'));
    if (!tabs.some(function (b) { return b.dataset.gen === key; })) key = tabs[0].dataset.gen;
    tabs.forEach(function (b) {
      const on = b.dataset.gen === key;
      b.classList.toggle('on', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    document.querySelectorAll('.modelgen').forEach(function (s) {
      s.hidden = s.dataset.gen !== key;
      if (!s.hidden) el('m-when').textContent = s.dataset.created ? 'swept from ' + s.dataset.created : '';
    });
    if (write) {
      const p = new URLSearchParams(location.search);
      if (key === tabs[0].dataset.gen) p.delete('gen'); else p.set('gen', key);
      const q = p.toString();
      history.replaceState(null, '', location.pathname + (q ? '?' + q : ''));
    }
  }

  // ── a picture with its boxes ─────────────────────────────────────────────
  // boxes: [{box:[x1,y1,x2,y2] in the frame's own pixels, cls, tag}]
  function stage(run, boxes, alt) {
    const r = run.result, wrap = mk('div', 'mstage');
    const pic = mk('img');
    pic.alt = alt;
    pic.src = img(run, r.preview);
    wrap.appendChild(pic);
    // best first in the list, so drawn last: where two boxes sit on one
    // animal, the better score is the one left readable
    boxes.slice().reverse().forEach(function (b, k) {
      const i = boxes.length - 1 - k;
      const d = mk('span', 'mbox ' + b.cls);
      d.dataset.i = String(b.i === undefined ? i : b.i);
      d.style.left = (100 * b.box[0] / r.width) + '%';
      d.style.top = (100 * b.box[1] / r.height) + '%';
      d.style.width = (100 * (b.box[2] - b.box[0]) / r.width) + '%';
      d.style.height = (100 * (b.box[3] - b.box[1]) / r.height) + '%';
      if (b.tag && boxes.length <= MAX_TAGS) d.appendChild(mk('span', 'mtag', b.tag));
      wrap.appendChild(d);
    });
    return wrap;
  }

  function openFull(run, boxes, alt, caption, from) {
    const r = run.result, host = el('m-full-stage');
    opener = from;
    host.replaceChildren(stage(run, boxes, alt));
    // as large as the window allows without letting the picture and its
    // boxes come apart: the frame keeps its own shape
    host.firstChild.style.aspectRatio = r.width + ' / ' + r.height;
    host.firstChild.style.width = 'min(100%, calc((100vh - 170px) * ' + (r.width / r.height) + '))';
    el('m-full-cap').textContent = caption;
    el('m-full').hidden = false;
    el('m-full-close').focus();
  }
  function closeFull() {
    if (el('m-full').hidden) return;
    el('m-full').hidden = true;
    el('m-full-stage').replaceChildren();
    if (opener && document.contains(opener)) opener.focus();
    opener = null;
  }

  function zoomable(node, run, getBoxes, alt, caption) {
    const b = mk('button', 'mzoom');
    b.type = 'button';
    b.title = 'Open larger';
    b.setAttribute('aria-label', 'Open the picture larger');
    b.appendChild(node);
    b.addEventListener('click', function () { openFull(run, getBoxes(), alt, caption, b); });
    return b;
  }

  function footer(run) {
    const r = run.result, parts = [];
    ['detector', 'gate'].forEach(function (k) {
      if (r.timing[k] === undefined || r.timing[k] === null) return;
      parts.push((k === 'gate' ? 'cat gate' : k) + ' ' + Number(r.timing[k]).toFixed(1) + ' s ' +
                 (WHERE[r.devices[k]] || ''));
    });
    parts.push('picture ' + r.width.toLocaleString('en-US') + ' × ' + r.height.toLocaleString('en-US'));
    let text = parts.join(' · ');
    if (run.fell_back) text += ' · the graphics card run failed, so it ran on the processor';
    return mk('p', 'mhint', text);
  }

  // ── the detector's answer ────────────────────────────────────────────────
  function showDetector(card, run) {
    const r = run.result, out = card.querySelector('.mresult');
    const floor = Math.min(1, Math.max(0, Number(card.dataset.floor) || 0.05));
    const line = mk('p', 'mline'), holder = mk('div'), chips = mk('div', 'mchips');
    const ctl = mk('label', 'field micro mmin', 'show boxes scoring at least ');
    const inp = mk('input');
    inp.type = 'number'; inp.min = '0'; inp.max = '1'; inp.step = '0.05';
    inp.inputMode = 'decimal';
    inp.value = String(floor);
    ctl.appendChild(inp);

    function shown() {
      const v = inp.value.trim() === '' ? floor : Number(inp.value);
      const cut = isFinite(v) ? v : floor;
      return r.detections.map(function (d, i) { return { d: d, i: i }; })
        .filter(function (x) { return x.d.conf >= cut; })
        .map(function (x) { return { box: x.d.box, cls: 'det', i: x.i, tag: score(x.d.conf),
                                     name: x.d.cls, conf: x.d.conf }; });
    }
    function draw() {
      const boxes = shown(), all = r.detections.length;
      line.textContent = !all ? 'The detector found nothing in this picture.'
        : plural(boxes.length, 'box', 'boxes') + ' shown of ' + all + ' found' +
          (boxes.length < all ? ' (the rest score lower)' : '') + '.';
      const alt = 'The picture you dropped, with ' + plural(boxes.length, 'box', 'boxes') + ' drawn';
      holder.replaceChildren(zoomable(stage(run, boxes, alt), run, shown, alt,
                                      'detector · ' + plural(boxes.length, 'box', 'boxes')));
      chips.replaceChildren();
      boxes.slice(0, MAX_CHIPS).forEach(function (b) {
        const c = mk('span', 'mchip', (b.name || 'box') + ' ' + score(b.conf));
        c.tabIndex = 0;
        const hot = function (on) {
          const t = holder.querySelector('.mbox[data-i="' + b.i + '"]');
          if (t) t.classList.toggle('hot', on);
        };
        c.addEventListener('mouseenter', function () { hot(true); });
        c.addEventListener('mouseleave', function () { hot(false); });
        c.addEventListener('focus', function () { hot(true); });
        c.addEventListener('blur', function () { hot(false); });
        chips.appendChild(c);
      });
      if (boxes.length > MAX_CHIPS) chips.appendChild(mk('span', 'micro', '+' + (boxes.length - MAX_CHIPS) + ' more'));
    }
    inp.addEventListener('input', draw);
    out.replaceChildren(line, ctl, holder, chips, footer(run));
    ctl.hidden = !r.detections.length;
    draw();
    out.hidden = false;
  }

  // ── the gate's answer ────────────────────────────────────────────────────
  function showGate(card, run) {
    const r = run.result, out = card.querySelector('.mresult');
    const cats = r.gate.filter(function (g) { return g.cat; }).length;
    const failed = r.gate.filter(function (g) { return g.p === null; }).length;
    let text;
    if (r.whole) {
      const g = r.gate[0];
      text = 'The detector found no box ' + (r.below_floor ? 'scoring ' + r.floor + ' or more' : 'at all') +
        ', so the gate looked at the whole picture instead: ' +
        (g.p === null ? 'it could not read it.' : (g.cat ? 'cat' : 'not a cat') + ', ' + score(g.p) + '.') +
        ' It was trained on boxes, not whole photos, so read this one loosely.';
    } else {
      text = plural(r.gate.length, 'box', 'boxes') + ' scored: ' + plural(cats, 'cat', 'cats') + ', ' +
        (r.gate.length - cats - failed) + ' not.';
      if (failed) text += ' ' + plural(failed, 'box', 'boxes') + ' could not be read.';
      if (r.below_floor) text += ' ' + plural(r.below_floor, 'more box', 'more boxes') + ' scored under ' +
        r.floor + ' with the detector and ' + (r.below_floor === 1 ? 'was' : 'were') +
        ' not sent, as in the sweep.';
      if (r.not_sent) text += ' ' + plural(r.not_sent, 'box', 'boxes') + ' beyond the first ' +
        r.gate.length + ' were left out.';
    }
    const boxes = r.whole ? [] : r.gate.map(function (g, i) {
      return { box: g.box, cls: g.cat ? 'cat' : 'not', i: i,
               tag: g.p === null ? '?' : (g.cat ? 'cat ' : 'not ') + score(g.p) };
    });
    const alt = 'The picture you dropped, with ' + plural(boxes.length, 'box', 'boxes') + ' drawn';
    const holder = zoomable(stage(run, boxes, alt), run, function () { return boxes; }, alt,
                            'cat gate · ' + plural(cats, 'cat', 'cats') + ' of ' + plural(boxes.length, 'box', 'boxes'));
    const crops = mk('div', 'mcrops');
    r.gate.forEach(function (g, i) {
      const f = mk('figure', 'mcrop ' + (g.cat ? 'cat' : 'not'));
      const well = mk('span', 'swell');
      if (g.crop) {
        const pic = mk('img');
        pic.alt = 'What the gate saw of box ' + (i + 1);
        pic.loading = 'lazy';
        pic.src = img(run, g.crop);
        well.appendChild(pic);
      } else {
        well.classList.add('gone');
      }
      const badge = mk('span', 'sbadge gate ' + (g.cat ? 'cat' : 'not'));
      badge.appendChild(mk('span', 'dot'));
      badge.appendChild(document.createTextNode(
        g.p === null ? 'not read' : (g.cat ? 'cat ' : 'not cat ') + score(g.p)));
      well.appendChild(badge);
      f.appendChild(well);
      f.appendChild(mk('figcaption', 'mhint', g.conf === null ? 'whole picture' : 'detector ' + score(g.conf)));
      const hot = function (on) {
        const t = holder.querySelector('.mbox[data-i="' + i + '"]');
        if (t) t.classList.toggle('hot', on);
      };
      f.addEventListener('mouseenter', function () { hot(true); });
      f.addEventListener('mouseleave', function () { hot(false); });
      crops.appendChild(f);
    });
    out.replaceChildren(mk('p', 'mline', text), holder, crops,
                        mk('p', 'mhint', 'A box is a cat at ' + Number(r.threshold).toFixed(3) + ' or more.'),
                        footer(run));
    out.hidden = false;
  }

  // ── running one ──────────────────────────────────────────────────────────
  function say(card, text, bad) {
    const s = card.querySelector('.mstatus');
    s.textContent = text || '';
    s.hidden = !text;
    s.classList.toggle('bad', !!bad);
  }
  function lock(on) {
    busy = on;
    document.querySelectorAll('.mdrop').forEach(function (z) {
      z.classList.toggle('off', on);
      z.setAttribute('aria-disabled', on ? 'true' : 'false');
    });
  }

  async function run(card, file) {
    if (busy) { CR.flash('A demo is already running. Wait for it to finish.', 3000, true); return; }
    const cap = Number(el('m-gens').dataset.uploadMb) || 25;
    if (!file) return;
    if (!/^image\/(jpeg|png|webp)$/.test(file.type)) {
      say(card, 'That is not a JPEG, PNG or WebP picture.', true); return;
    }
    if (file.size > cap * 1048576) {
      say(card, 'That picture is ' + (file.size / 1048576).toFixed(0) + ' MB; the most a demo takes is ' +
          cap + ' MB.', true);
      return;
    }
    lock(true);
    card.classList.add('running');
    card.querySelector('.mresult').hidden = true;
    say(card, 'Sending ' + file.name + '…');
    try {
      const body = new FormData();
      body.append('gen', card.dataset.gen);
      body.append('slot', card.dataset.slot);
      body.append('image', file, file.name);
      const started = await CR.api('/api/models/demo', { method: 'POST', body: body });
      let view = null;
      for (;;) {
        view = await CR.api('/api/models/demo?id=' + encodeURIComponent(started.id));
        if (view.state !== 'running') break;
        say(card, (STEP[view.step] || 'Working') + (WHERE[view.device] ? ' ' + WHERE[view.device] : '') +
            '… ' + Math.round(view.elapsed) + ' s');
        await CR._sleep(1000);
      }
      if (view.state !== 'done') throw new Error(view.error || 'the demo failed');
      say(card, '');
      if (card.dataset.slot === 'gate') showGate(card, view); else showDetector(card, view);
    } catch (e) {
      if (!e.signedOut) say(card, 'It did not work: ' + e.message, true);
    } finally {
      card.classList.remove('running');
      lock(false);
    }
  }

  function wire(card) {
    const zone = card.querySelector('.mdrop');
    if (!zone) return;
    const input = zone.querySelector('input[type=file]');
    let depth = 0;
    zone.addEventListener('click', function () { if (!busy) input.click(); });
    zone.addEventListener('keydown', function (e) {
      if ((e.key === 'Enter' || e.key === ' ') && !busy) { e.preventDefault(); input.click(); }
    });
    input.addEventListener('click', function (e) { e.stopPropagation(); });
    input.addEventListener('change', function () {
      const f = input.files && input.files[0];
      input.value = '';
      run(card, f);
    });
    zone.addEventListener('dragenter', function (e) { e.preventDefault(); depth++; zone.classList.add('over'); });
    zone.addEventListener('dragover', function (e) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
    zone.addEventListener('dragleave', function () { if (--depth <= 0) { depth = 0; zone.classList.remove('over'); } });
    zone.addEventListener('drop', function (e) {
      e.preventDefault();
      depth = 0;
      zone.classList.remove('over');
      const files = e.dataTransfer && e.dataTransfer.files;
      if (!files || !files.length) { say(card, 'Drop a picture file, not a link or text.', true); return; }
      run(card, files[0]);
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    if (!CR.requires(['m-gens', 'm-when', 'm-full', 'm-full-cap', 'm-full-stage', 'm-full-close'])) return;
    el('m-gens').addEventListener('click', function (e) {
      const b = e.target.closest('button[data-gen]');
      if (b) pick(b.dataset.gen, true);
    });
    pick(new URLSearchParams(location.search).get('gen'), false);
    document.querySelectorAll('.mcard').forEach(wire);
    // a picture dropped beside a card must not replace the page with itself
    ['dragover', 'drop'].forEach(function (name) {
      window.addEventListener(name, function (e) {
        if (!e.target.closest || !e.target.closest('.mdrop')) e.preventDefault();
      });
    });
    el('m-full-close').addEventListener('click', closeFull);
    el('m-full').addEventListener('click', function (e) { if (e.target === el('m-full')) closeFull(); });
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closeFull(); });
  });

  return { pick: pick };
})();
