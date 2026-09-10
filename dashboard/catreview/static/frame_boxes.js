// frame_boxes — exhaustive annotation for the recall calibration set.
// Boxes are stored in SOURCE-FRAME pixel coordinates regardless of the
// downscaled view actually rendered (panos reach 11000x5500).
const BOX_LABELS = ['cat', 'dog', 'other_animal', 'unsure'];
const BOXKEY = { '1': 'cat', '2': 'dog', '3': 'other_animal', '4': 'unsure',
                 c: 'cat', d: 'dog', o: 'other_animal', u: 'unsure' };
const QUEUE = CR.qs('queue', 'all');

let buf = [], task = null, img = null, boxes = [], sel = -1, noAnimals = false;
let scale = 1, ox = 0, oy = 0, f = 1, srcW = 1, srcH = 1, viewW = 1, viewH = 1;
let drag = null, pan = null, shownAt = 0, session = { n: 0, boxes: 0 }, busy = false;
let unknownScale = false;   // true when the task has no width/height to map to
let caps = {};

const cv = () => document.getElementById('cv');
const wrap = () => document.getElementById('canvaswrap');
function $(id) { return document.getElementById(id); }

function resize() {
  const c = cv(), w = wrap();
  const dpr = window.devicePixelRatio || 1;
  c.width = w.clientWidth * dpr; c.height = w.clientHeight * dpr;
  c.style.width = w.clientWidth + 'px'; c.style.height = w.clientHeight + 'px';
  c.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
function fit() {
  if (!img) return;
  const w = wrap();
  scale = Math.min(w.clientWidth / viewW, w.clientHeight / viewH);
  ox = (w.clientWidth - viewW * scale) / 2; oy = (w.clientHeight - viewH * scale) / 2;
  draw();
}
function s2i(mx, my) { return [(mx - ox) / (scale * f), (my - oy) / (scale * f)]; }
function i2s(x, y) { return [x * f * scale + ox, y * f * scale + oy]; }

function draw() {
  const c = cv(), g = c.getContext('2d');
  g.save(); g.setTransform(window.devicePixelRatio || 1, 0, 0, window.devicePixelRatio || 1, 0, 0);
  g.clearRect(0, 0, c.width, c.height);
  if (img) g.drawImage(img, ox, oy, viewW * scale, viewH * scale);
  boxes.forEach((b, i) => {
    const [x1, y1] = i2s(b.x1, b.y1), [x2, y2] = i2s(b.x2, b.y2);
    const col = b.label ? CR.hex(b.label) : '#f0a53a';
    g.lineWidth = (i === sel) ? 3 : 2;
    g.strokeStyle = col;
    g.setLineDash(b.label ? [] : [6, 4]);
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.setLineDash([]);
    const tag = (b.label ? CR.nice(b.label) : 'unlabelled') + '  ' + (i + 1);
    g.font = '11px ui-monospace,monospace';
    const tw = g.measureText(tag).width + 8;
    g.fillStyle = col;
    g.fillRect(x1, Math.max(0, y1 - 16), tw, 16);
    g.fillStyle = CR.tok('well', '#05070a');
    g.fillText(tag, x1 + 4, Math.max(12, y1 - 4));
  });
  if (drag) {
    g.strokeStyle = CR.tok('ink', '#e3e8f0'); g.setLineDash([4, 4]); g.lineWidth = 1;
    g.strokeRect(drag.x0, drag.y0, drag.x1 - drag.x0, drag.y1 - drag.y0); g.setLineDash([]);
  }
  if (noAnimals) {
    g.fillStyle = 'rgba(5,7,10,.82)';
    g.fillRect(10, 10, 342, 30);
    // not a class hue: this plate says there is NO animal, and it was painted
    // in the old cat green -- a taxonomy colour claiming the opposite of the
    // message it carries
    g.fillStyle = CR.tok('ink', '#e3e8f0');
    g.font = '600 13px ui-sans-serif,system-ui,sans-serif';
    g.fillText('No animals in this frame — press Enter to confirm', 20, 30);
  }
  g.restore();
  renderBoxList();
  paintStrip();
}

function renderBoxList() {
  const ol = $('boxlist'); ol.innerHTML = '';
  boxes.forEach((b, i) => {
    const li = document.createElement('li');
    if (i === sel) li.className = 'sel';
    li.innerHTML = '<span class="swatch" style="background:' +
      (b.label ? CR.color(b.label) : 'var(--acc)') + '"></span>' +
      '<span>' + (b.label ? CR.nice(b.label) : 'UNLABELLED') + '</span>' +
      '<span class="grow"></span><span>' +
      Math.round(b.x2 - b.x1) + '×' + Math.round(b.y2 - b.y1) + '</span>';
    li.onclick = () => { sel = i; draw(); };
    ol.appendChild(li);
  });
  if (!boxes.length) {
    const li = document.createElement('li');
    li.className = 'muted';
    li.textContent = noAnimals ? 'confirmed empty' : 'none drawn yet';
    ol.appendChild(li);
  }
}

/* The keycap strip, same instrument as crop review: the fill is this frame's
   share of boxes by class, so the distribution is visible while drawing. */
function buildStrip() {
  const bar = $('labelbar');
  bar.innerHTML = '';
  caps = {};
  BOX_LABELS.forEach((l, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'cap'; b.dataset.l = l;
    b.style.setProperty('--c', CR.color(l));
    b.innerHTML = '<span class="cap-fill" style="height:0"></span>' +
      '<span class="cap-top"><kbd>' + (i + 1) + '</kbd><span class="cap-n">0</span></span>' +
      '<span class="cap-name">' + CR.nice(l) + '</span>';
    b.onclick = () => {
      if (sel >= 0) { boxes[sel].label = l; noAnimals = false; draw(); }
      else CR.flash('Draw a box first, then label it');
    };
    bar.appendChild(b); caps[l] = b;
  });
  const nb = document.createElement('button');
  // this key writes not_animal, so it wears not_animal's hue
  nb.type = 'button'; nb.className = 'cap'; nb.style.setProperty('--c', 'var(--not_animal)');
  nb.innerHTML = '<span class="cap-fill" style="height:0"></span>' +
    '<span class="cap-top"><kbd>x</kbd></span>' +
    '<span class="cap-name">no animals</span>';
  nb.onclick = () => {
    if (boxes.length) CR.flash('Delete the boxes first');
    else { noAnimals = !noAnimals; draw(); }
  };
  bar.appendChild(nb); caps._none = nb;

  const sb = document.createElement('button');
  sb.type = 'button'; sb.className = 'cap aux';
  sb.innerHTML = '<span class="cap-top"><kbd>enter</kbd></span>' +
    '<span class="cap-name">submit</span>';
  sb.onclick = submitFrame;
  bar.appendChild(sb);
}

function paintStrip() {
  const total = Math.max(1, boxes.length);
  BOX_LABELS.forEach(l => {
    const n = boxes.filter(b => b.label === l).length;
    const c = caps[l];
    if (!c) return;
    c.querySelector('.cap-n').textContent = n;
    c.querySelector('.cap-fill').style.height = (boxes.length ? 100 * n / total : 0) + '%';
  });
  if (caps._none) caps._none.querySelector('.cap-fill').style.height = noAnimals ? '100%' : '0';
}

function loadTask(t) {
  task = t; boxes = []; sel = -1; noAnimals = false; unknownScale = false;
  if (!t) {
    img = null; draw();
    CR.kv($('meta'), [['status', 'no unlabelled frame tasks left in this queue']]);
    return;
  }
  srcW = t.src_width || 0; srcH = t.src_height || 0;
  $('fullres').href = t.urls.frame_full;
  const im = new Image();
  im.onload = () => {
    img = im; viewW = im.naturalWidth; viewH = im.naturalHeight;
    // Boxes are stored in SOURCE pixels. Without the source size the mapping
    // is unknowable, and assuming view == source silently records boxes in the
    // downscaled frame's coordinates -- wrong by the downscale factor, and
    // invisible until the YOLO export.
    unknownScale = !(srcW && srcH);
    if (unknownScale) { srcW = viewW; srcH = viewH; }
    f = viewW / srcW;                      // view px per source px
    shownAt = performance.now(); fit();
    if (unknownScale) {
      CR.flash('This frame does not carry its source dimensions, so a box cannot be ' +
        'placed in source pixels. Submitting is disabled for it — press s to move on.', 9000, true);
    }
  };
  im.onerror = () => CR.flash('Could not load the frame for ' + t.cand_id, 5000, true);
  im.src = t.urls.frame + '?box=0&w=' + (t.view_maxdim || 1600);
  CR.kv($('meta'), [
    ['cand_id', t.cand_id], ['image_id', t.image_id], ['seq', t.seq],
    ['stratum', t.stratum], ['camera', t.camera_type], ['pano', t.is_pano ? 'yes' : 'no'],
    ['source', (t.src_width || '?') + '×' + (t.src_height || '?')],
    ['cell', t.cell], ['iso3', t.iso3], ['ts', t.ts]
  ]);
  const a = t.advisory || {};
  CR.kv($('adv'), [
    ['siglip cat', CR.fmt(a.siglip_cat)], ['siglip top1', a.siglip_top1],
    ['llm verdict', a.llm_verdict], ['source pool', a.source_pool],
    ['priority', CR.fmt(a.priority)]
  ]);
}

function setStats(s) {
  if (!s) return;
  $('progress').textContent =
    s.n_labeled.toLocaleString('en-US') + ' / ' + s.n_tasks.toLocaleString('en-US') +
    ' labelled · ' + s.n_remaining.toLocaleString('en-US') + ' left';
  CR.kv($('sess'), [['frames done', session.n], ['boxes drawn', session.boxes],
                    ['queue', QUEUE]]);
}

async function loadNext() {
  const j = await CR.api('/api/next?' + new URLSearchParams(
    { queue: QUEUE, task_type: 'frame_boxes', n: '3', annotator: CR.annotator() }));
  buf = j.tasks; setStats(j.stats); loadTask(buf[0] || null);
}

async function submitFrame() {
  if (!task || busy) return;
  if (unknownScale) {
    CR.flash('Refusing to save: this frame has no source dimensions, so the boxes ' +
      'would be recorded in the wrong coordinate space.', 7000, true);
    return;
  }
  if (boxes.some(b => !b.label)) { CR.flash('Every box needs a class: 1-4'); return; }
  if (!boxes.length && !noAnimals) {
    CR.flash('Draw a box, or press x to confirm there are no animals in this frame', 2600);
    return;
  }
  busy = true;
  try {
    const j = await CR.post('/api/label', {
      cand_id: task.cand_id, label: noAnimals && !boxes.length ? 'not_animal' : undefined,
      boxes: boxes.map(b => ({
        x1: Math.round(b.x1), y1: Math.round(b.y1),
        x2: Math.round(b.x2), y2: Math.round(b.y2), label: b.label
      })),
      annotator: CR.annotator(), duration_ms: Math.round(performance.now() - shownAt),
      view_used: 'frame', queue: QUEUE, task_type: 'frame_boxes',
      refill: 3, exclude: buf.map(t => t.cand_id)
    });
    session.n++; session.boxes += boxes.length;
    CR.flash('Saved as ' + CR.nice(j.saved.label) + ' with ' + boxes.length +
      (boxes.length === 1 ? ' box' : ' boxes'));
    buf = (j.tasks && j.tasks.length) ? j.tasks : buf.slice(1);
    setStats(j.stats); loadTask(buf[0] || null);
  } catch (e) { CR.flash('Save failed: ' + e.message, 5000, true); }
  finally { busy = false; }
}

function onDown(e) {
  if (!img) return;
  const r = cv().getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if (e.button === 1 || e.shiftKey) { pan = { mx, my, ox, oy }; return; }
  if (e.button !== 0) return;
  drag = { x0: mx, y0: my, x1: mx, y1: my };
}
function onMove(e) {
  const r = cv().getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if (pan) { ox = pan.ox + (mx - pan.mx); oy = pan.oy + (my - pan.my); draw(); return; }
  if (drag) { drag.x1 = mx; drag.y1 = my; draw(); }
}
function onUp() {
  if (pan) { pan = null; return; }
  if (!drag) return;
  const [ax, ay] = s2i(Math.min(drag.x0, drag.x1), Math.min(drag.y0, drag.y1));
  const [bx, by] = s2i(Math.max(drag.x0, drag.x1), Math.max(drag.y0, drag.y1));
  drag = null;
  if ((bx - ax) < 2 || (by - ay) < 2) { draw(); return; }   // a click, not a box
  boxes.push({
    x1: Math.max(0, ax), y1: Math.max(0, ay),
    x2: Math.min(srcW, bx), y2: Math.min(srcH, by), label: null
  });
  sel = boxes.length - 1; noAnimals = false; draw();
  CR.flash('Label it: 1 cat · 2 dog · 3 other · 4 unsure', 1400);
}
function onWheel(e) {
  if (!img) return;
  e.preventDefault();
  const r = cv().getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const k = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  const nx = mx - (mx - ox) * k, ny = my - (my - oy) * k;
  scale *= k; ox = nx; oy = ny; draw();
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (BOXKEY[k] !== undefined && sel >= 0) {
    boxes[sel].label = BOXKEY[k]; noAnimals = false; draw(); e.preventDefault(); return;
  }
  if (k === 'x') {
    if (boxes.length) CR.flash('Delete the boxes first');
    else { noAnimals = !noAnimals; draw(); }
    e.preventDefault(); return;
  }
  if (k === 'enter') { submitFrame(); e.preventDefault(); return; }
  if (k === 'delete' || k === 'backspace') {
    if (sel >= 0) { boxes.splice(sel, 1); sel = Math.min(sel, boxes.length - 1); draw(); }
    e.preventDefault(); return;
  }
  if (k === 'z') { boxes.pop(); sel = boxes.length - 1; draw(); e.preventDefault(); return; }
  if (k === 'tab') { if (boxes.length) { sel = (sel + 1) % boxes.length; draw(); } e.preventDefault(); return; }
  if (k === '+' || k === '=') { scale *= 1.2; draw(); e.preventDefault(); return; }
  if (k === '-') { scale /= 1.2; draw(); e.preventDefault(); return; }
  if (k === '0') { fit(); e.preventDefault(); return; }
  if (k.startsWith('arrow')) {
    const d = 60;
    if (k === 'arrowleft') ox += d; if (k === 'arrowright') ox -= d;
    if (k === 'arrowup') oy += d; if (k === 'arrowdown') oy -= d;
    draw(); e.preventDefault();
  }
});

document.addEventListener('DOMContentLoaded', () => {
  if (!CR.requires(['cv', 'canvaswrap', 'labelbar', 'boxlist', 'meta', 'adv',
                    'sess', 'progress', 'fullres', 'zin', 'zout', 'zfit'])) return;
  buildStrip();
  const c = cv();
  c.addEventListener('mousedown', onDown);
  window.addEventListener('mousemove', onMove);
  window.addEventListener('mouseup', onUp);
  c.addEventListener('wheel', onWheel, { passive: false });
  c.addEventListener('contextmenu', e => e.preventDefault());
  $('zin').onclick = () => { scale *= 1.2; draw(); };
  $('zout').onclick = () => { scale /= 1.2; draw(); };
  $('zfit').onclick = fit;
  window.addEventListener('resize', resize);
  resize();
  CR.watchdog(loadNext, { label: 'the frame queue' })();
});
