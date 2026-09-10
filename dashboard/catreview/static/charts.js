/* charts.js — the plotting layer. No library, no CDN: every mark below is
 * hand-built SVG, because this application ships nothing it did not write.
 *
 * House rules, applied by construction rather than by taste:
 *   · the form follows the data's job — a share is a stacked bar, a trend is
 *     an area, a grid of magnitudes is a heatmap, one number is a stat tile;
 *   · thin marks, hairline solid grid, 2px surface gaps between touching
 *     fills, >=8px markers with a 2px surface ring;
 *   · a legend whenever two or more series are on screen, plus *selective*
 *     direct labels — never a number on every mark;
 *   · text wears text colours, never the series colour: identity comes from
 *     the swatch beside the text;
 *   · every chart has a table twin, so no value is reachable only by hover.
 */
const CH = (function () {
  const NS = 'http://www.w3.org/2000/svg';
  // Read from the stylesheet rather than copied out of it: these were
  // duplicates of the tokens, so re-stepping the theme left the charts
  // painting their gaps in the old panel colour.
  const T = (n, f) => CR.tok(n, f);
  const SURFACE = T('panel', '#20252c');   // what the 2px gaps are painted in
  const GAP = 2;

  // amber sequential ramp, low -> high magnitude on the dark surface
  const SEQ = [1, 2, 3, 4, 5, 6, 7].map((i, k) =>
    T('seq-' + i, ['#372c1d', '#554124', '#74562b', '#956d30',
                   '#b88535', '#dc9d39', '#ffb63b'][k]));
  const ACC = T('acc', '#f0a53a');
  const INK = T('ink', '#e3e8f0');
  const INK2 = T('ink-2', '#b4bbc6');
  const ON_ACC = T('on-acc', '#19130a');   // ink printed on a filled mark
  const LINE = T('line-soft', '#3c414a');

  let _measure = null;
  function textWidth(s, px, mono) {
    if (!_measure) _measure = document.createElement('canvas').getContext('2d');
    _measure.font = px + 'px ' + (mono ? 'ui-monospace,monospace' : 'system-ui,sans-serif');
    return _measure.measureText(s).width;
  }

  function el(name, attrs, kids) {
    const n = document.createElementNS(NS, name);
    for (const k in (attrs || {})) if (attrs[k] !== null && attrs[k] !== undefined)
      n.setAttribute(k, attrs[k]);
    for (const c of (kids || [])) n.appendChild(c);
    return n;
  }
  function txt(s, attrs) {
    const n = el('text', attrs); n.textContent = s; return n;
  }
  function div(cls, html) {
    const d = document.createElement('div');
    if (cls) d.className = cls;
    if (html !== undefined) d.innerHTML = html;
    return d;
  }

  /* 1284 · 12.9K · 1.4M — compact, so a stat tile never wraps */
  function fmt(n) {
    if (n === null || n === undefined) return '—';
    n = Number(n);
    if (!isFinite(n)) return '—';
    if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
    if (Math.abs(n) >= 1e4) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'K';
    return n.toLocaleString('en-US');
  }
  function pct(a, b) { return b ? (100 * a / b) : 0; }
  function ms(v) {
    if (v === null || v === undefined) return '—';
    return v >= 1000 ? (v / 1000).toFixed(1) + ' s' : Math.round(v) + ' ms';
  }
  /* axis ticks land on clean numbers, so the values you did not direct-label
     are still readable off the axis */
  function niceMax(v) {
    if (v <= 0) return 1;
    const mag = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10]) if (v <= m * mag) return m * mag;
    return 10 * mag;
  }

  /* ── shared hover layer ────────────────────────────────────────────────
     A tooltip enhances; it never gates. Everything it shows is also in the
     chart's table twin, and focusing a mark by keyboard shows the same. */
  function tipFor(host) {
    let t = host.querySelector(':scope > .tip');
    if (!t) { t = div('tip'); host.appendChild(t); }
    return t;
  }
  function showTip(host, x, y, rows) {
    const t = tipFor(host);
    t.innerHTML = rows.map(r => Array.isArray(r)
      ? '<div><span class="k">' + r[0] + '</span> <span class="v">' + r[1] + '</span></div>'
      : '<div>' + r + '</div>').join('');
    t.classList.add('on');
    const hb = host.getBoundingClientRect(), tb = t.getBoundingClientRect();
    let left = x - tb.width / 2;
    left = Math.max(2, Math.min(left, hb.width - tb.width - 2));
    t.style.left = left + 'px';
    t.style.top = Math.max(2, y - tb.height - 10) + 'px';
  }
  function hideTip(host) { const t = host.querySelector(':scope > .tip'); if (t) t.classList.remove('on'); }

  /* ── table twin ────────────────────────────────────────────────────────
     Every chart carries one. It is the WCAG-clean equivalent and the reason
     no value in this app is colour-only or hover-only. */
  function tableTwin(host, head, rows, headerEl) {
    const wrap = div('tableview'); wrap.hidden = true;
    const t = document.createElement('table'); t.className = 'tbl';
    const thead = document.createElement('thead'), tr = document.createElement('tr');
    head.forEach((h, i) => {
      const th = document.createElement('th');
      th.textContent = typeof h === 'string' ? h : h.label;
      if (i > 0) th.className = 'num';
      tr.appendChild(th);
    });
    thead.appendChild(tr); t.appendChild(thead);
    const tb = document.createElement('tbody');
    rows.forEach(r => {
      const tr2 = document.createElement('tr');
      r.forEach((c, i) => {
        const td = document.createElement('td');
        if (i === 0 && c && c.swatch) {
          td.appendChild(div('', '<span style="display:inline-block;width:9px;height:9px;' +
            'border-radius:2px;margin-right:7px;background:' + c.swatch + '"></span>' + c.label));
        } else { td.textContent = c; td.className = i > 0 ? 'num' : ''; }
        tr2.appendChild(td);
      });
      tb.appendChild(tr2);
    });
    t.appendChild(tb); wrap.appendChild(t); host.appendChild(wrap);
    if (headerEl) {
      // a re-render must replace this control, not stack another dead one
      // beside it -- /annotations re-renders on every filter change
      const old = headerEl.querySelector(':scope > .tabletoggle');
      if (old) old.remove();
      const b = document.createElement('button');
      b.className = 'btn ghost tabletoggle';
      b.type = 'button';
      b.textContent = 'table';
      b.setAttribute('aria-expanded', 'false');
      b.onclick = () => {
        wrap.hidden = !wrap.hidden;
        b.classList.toggle('on', !wrap.hidden);
        b.setAttribute('aria-expanded', String(!wrap.hidden));
      };
      headerEl.appendChild(b);
    }
    return wrap;
  }

  function legend(host, items) {
    const l = div('legend');
    items.forEach(it => {
      const i = div('item');
      i.innerHTML = '<span class="swatch" style="background:' + it.color + '"></span>' +
        '<span>' + it.label + '</span><span class="n">' + it.value + '</span>';
      l.appendChild(i);
    });
    host.appendChild(l);
    return l;
  }

  /* ── part-to-whole: one horizontal stacked bar ─────────────────────────
     Chosen over a pie because the segments are compared against each other
     and against the whole, and several of them are small. Direct labels ride
     only the segments wide enough to hold them; the rest are carried by the
     legend and the tooltip. */
  function stackedShare(host, opts) {
    // The bar only draws classes that occurred -- a zero-width segment is not
    // a mark -- but the legend and the table keep the whole vocabulary, so a
    // class nobody has assigned reads as "0", not as missing.
    const all = opts.items;
    const items = all.filter(d => d.n > 0);
    const total = opts.total || items.reduce((a, b) => a + b.n, 0);
    host.classList.add('chart');
    const plot = div('chart'); plot.style.position = 'relative';
    host.appendChild(plot);

    if (!total) {
      plot.appendChild(div('empty', '<b>No labels yet</b>The class mix appears once the first ' +
        'candidate is judged.'));
      return;
    }
    const H = 30, W = 1000;                       // viewBox units, scaled by CSS
    const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H,
                            role: 'img', 'aria-label': opts.aria || 'class mix' });
    const inner = W - GAP * Math.max(0, items.length - 1);
    let x = 0;
    items.forEach((d, i) => {
      const w = Math.max(1, inner * d.n / total);
      const r = 4;
      // rounded only at the two outer ends; the interior joins stay square
      const first = i === 0, last = i === items.length - 1;
      const path = first || last
        ? roundedRect(x, 0, w, H, first ? r : 0, last ? r : 0)
        : null;
      const mark = path
        ? el('path', { d: path, fill: d.color })
        : el('rect', { x: x, y: 0, width: w, height: H, fill: d.color });
      mark.setAttribute('tabindex', '0');
      mark.setAttribute('role', 'listitem');
      mark.setAttribute('aria-label', d.label + ' ' + d.n + ', ' + pct(d.n, total).toFixed(1) + '%');
      const cx = x + w / 2;
      const rows = [[d.label, fmt(d.n)], ['share', pct(d.n, total).toFixed(1) + '%']];
      const at = () => {
        const b = svg.getBoundingClientRect(), h = plot.getBoundingClientRect();
        showTip(plot, (cx / W) * b.width + (b.left - h.left), b.top - h.top, rows);
      };
      mark.addEventListener('mouseenter', at);
      mark.addEventListener('focus', at);
      mark.addEventListener('mouseleave', () => hideTip(plot));
      mark.addEventListener('blur', () => hideTip(plot));
      svg.appendChild(mark);

      // a label goes inside the segment only if it fits with padding; it is
      // never clipped, and the value always survives in the legend + table
      const s = String(d.n);
      const scale = W / (host.clientWidth || 700);
      if (!isFinite(scale) || scale <= 0) { x += w + GAP; return; }
      if (textWidth(s, 11 * scale, true) + 16 * scale < w) {
        svg.appendChild(txt(s, {
          x: cx, y: H / 2 + 4, 'text-anchor': 'middle',
          fill: ON_ACC, 'font-size': 11 * scale,
          'font-family': 'ui-monospace,monospace', 'font-weight': 600
        }));
      }
      x += w + GAP;
    });
    plot.appendChild(svg);

    legend(host, all.map(d => ({
      color: d.color, label: d.label.replace(/_/g, ' '),
      value: fmt(d.n) + '  ' + pct(d.n, total).toFixed(0) + '%'
    })));
    tableTwin(host,
      ['class', 'labels', 'share'],
      all.map(d => [{ swatch: d.color, label: d.label }, fmt(d.n),
                    pct(d.n, total).toFixed(1) + '%']),
      opts.header);
  }

  function roundedRect(x, y, w, h, rl, rr) {
    rl = Math.min(rl, w / 2); rr = Math.min(rr, w / 2);
    return 'M' + (x + rl) + ',' + y +
      'H' + (x + w - rr) + (rr ? 'a' + rr + ',' + rr + ' 0 0 1 ' + rr + ',' + rr : '') +
      'V' + (y + h - rr) + (rr ? 'a' + rr + ',' + rr + ' 0 0 1 ' + (-rr) + ',' + rr : '') +
      'H' + (x + rl) + (rl ? 'a' + rl + ',' + rl + ' 0 0 1 ' + (-rl) + ',' + (-rl) : '') +
      'V' + (y + rl) + (rl ? 'a' + rl + ',' + rl + ' 0 0 1 ' + rl + ',' + (-rl) : '') + 'Z';
  }

  /* ── trend: one series over time ───────────────────────────────────────
     A single series, so no legend box — the card title already names what is
     plotted. Amber, because throughput is instrument output and not a class. */
  function trend(host, opts) {
    const pts = opts.points || [];
    const plot = div('chart'); host.appendChild(plot);
    if (pts.length < 2) {
      plot.appendChild(div('empty',
        '<b>' + (pts.length ? fmt(pts[0].n) + ' labels so far' : 'Nothing recorded yet') + '</b>' +
        'A throughput curve needs at least two ' + (opts.bucket || 'day') + 's of review.'));
      return;
    }
    const W = 720, H = 190, m = { t: 14, r: 46, b: 26, l: 40 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const max = niceMax(Math.max.apply(null, pts.map(p => p.n)));
    const X = i => m.l + (pts.length === 1 ? iw / 2 : iw * i / (pts.length - 1));
    const Y = v => m.t + ih - ih * (v / max);

    const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H,
                            role: 'img', 'aria-label': opts.aria || 'throughput' });

    const g = el('g', { class: 'grid' });
    for (let i = 0; i <= 2; i++) {
      const v = max * i / 2;
      g.appendChild(el('line', { x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v) }));
      g.appendChild(txt(fmt(v), { x: m.l - 8, y: Y(v) + 3.5, 'text-anchor': 'end', class: 'val' }));
    }
    svg.appendChild(g);

    const line = pts.map((p, i) => (i ? 'L' : 'M') + X(i) + ',' + Y(p.n)).join('');
    svg.appendChild(el('path', {
      d: line + 'L' + X(pts.length - 1) + ',' + (m.t + ih) + 'L' + X(0) + ',' + (m.t + ih) + 'Z',
      fill: ACC, 'fill-opacity': .1
    }));
    svg.appendChild(el('path', {
      d: line, fill: 'none', stroke: ACC, 'stroke-width': 2,
      'stroke-linejoin': 'round', 'stroke-linecap': 'round'
    }));

    // end marker: >=8px, with a 2px surface ring so it stays legible on the line
    const last = pts[pts.length - 1];
    svg.appendChild(el('circle', { cx: X(pts.length - 1), cy: Y(last.n), r: 5,
                                   fill: ACC, stroke: SURFACE, 'stroke-width': 2 }));
    svg.appendChild(txt(fmt(last.n), {
      x: X(pts.length - 1) + 10, y: Y(last.n) + 4, class: 'val', 'font-size': 11
    }));

    // x ticks: first, middle, last only — a tick per bucket is unreadable
    [0, Math.floor((pts.length - 1) / 2), pts.length - 1].filter((v, i, a) => a.indexOf(v) === i)
      .forEach(i => svg.appendChild(txt(pts[i].label, {
        x: X(i), y: H - 8, 'text-anchor': i === 0 ? 'start' : (i === pts.length - 1 ? 'end' : 'middle')
      })));

    const cross = el('line', { class: 'crosshair', y1: m.t, y2: m.t + ih, opacity: 0 });
    svg.appendChild(cross);
    const dot = el('circle', { r: 5, fill: ACC, stroke: SURFACE, 'stroke-width': 2, opacity: 0 });
    svg.appendChild(dot);

    // one wide hit band per point: the target is the band, never the 5px dot
    pts.forEach((p, i) => {
      const bw = iw / pts.length;
      const hit = el('rect', {
        class: 'hit', x: Math.max(m.l, X(i) - bw / 2), y: m.t,
        width: Math.max(bw, 24), height: ih, tabindex: 0, role: 'listitem',
        'aria-label': p.label + ': ' + p.n
      });
      const on = () => {
        cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i));
        cross.setAttribute('opacity', 1);
        dot.setAttribute('cx', X(i)); dot.setAttribute('cy', Y(p.n)); dot.setAttribute('opacity', 1);
        const b = svg.getBoundingClientRect(), h = plot.getBoundingClientRect();
        showTip(plot, (X(i) / W) * b.width + (b.left - h.left),
                (Y(p.n) / H) * b.height + (b.top - h.top),
                [[opts.bucket === 'hour' ? 'hour' : 'day', p.label], ['labels', fmt(p.n)]]);
      };
      const off = () => { cross.setAttribute('opacity', 0); dot.setAttribute('opacity', 0); hideTip(plot); };
      hit.addEventListener('mouseenter', on); hit.addEventListener('focus', on);
      hit.addEventListener('mouseleave', off); hit.addEventListener('blur', off);
      svg.appendChild(hit);
    });
    plot.appendChild(svg);
    tableTwin(host, [opts.bucket === 'hour' ? 'hour' : 'day', 'labels'],
      pts.slice().reverse().map(p => [p.label, fmt(p.n)]), opts.header);
  }

  /* ── heatmap: magnitude on a grid ──────────────────────────────────────
     One hue, light-to-dark reversed for a dark surface. A zero cell is left
     as bare surface with a hairline, so "none" reads as absence rather than
     as the smallest amount. */
  function heatmap(host, opts) {
    const rows = opts.rowKeys, cols = opts.colKeys, get = opts.get;
    const plot = div('chart'); host.appendChild(plot);
    if (!rows.length || !cols.length) {
      plot.appendChild(div('empty', '<b>No comparison yet</b>' + (opts.emptyNote || '')));
      return;
    }
    let max = 0;
    rows.forEach(r => cols.forEach(c => { max = Math.max(max, get(r, c) || 0); }));
    // size the columns to the labels they carry: class names like
    // "other_animal" printed on top of each other in a fixed 62px column
    const colW = Math.max.apply(null, cols.map(c => textWidth(String(c), 10, true)));
    const rowW = Math.max.apply(null, rows.map(r => textWidth(String(r), 10, true)));
    const cw = Math.max(62, Math.ceil(colW) + 14);
    const chh = 30, lw = Math.max(80, Math.ceil(rowW) + 16), th = 22;
    const W = lw + cols.length * cw, H = th + rows.length * chh + 4;
    const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H,
                            role: 'img', 'aria-label': opts.aria || 'agreement matrix' });

    cols.forEach((c, j) => svg.appendChild(txt(c, {
      x: lw + j * cw + cw / 2, y: th - 8, 'text-anchor': 'middle'
    })));
    rows.forEach((r, i) => {
      svg.appendChild(txt(r, { x: lw - 10, y: th + i * chh + chh / 2 + 3.5, 'text-anchor': 'end' }));
      cols.forEach((c, j) => {
        const n = get(r, c) || 0;
        const step = n ? SEQ[Math.min(SEQ.length - 1,
          Math.max(1, Math.round((SEQ.length - 1) * Math.sqrt(n / max))))] : 'none';
        const x = lw + j * cw + GAP / 2, y = th + i * chh + GAP / 2;
        const cell = el('rect', {
          x: x, y: y, width: cw - GAP, height: chh - GAP, rx: 3,
          fill: step === 'none' ? SURFACE : step,
          stroke: (r === c && n) ? INK : (step === 'none' ? LINE : 'none'),
          'stroke-width': (r === c && n) ? 1.5 : 1, tabindex: 0, role: 'listitem',
          'aria-label': 'you ' + r + ', automated ' + c + ': ' + n
        });
        const on = () => {
          const b = svg.getBoundingClientRect(), h = plot.getBoundingClientRect();
          showTip(plot, ((x + cw / 2) / W) * b.width + (b.left - h.left),
                  ((y) / H) * b.height + (b.top - h.top),
                  [['you', r], ['automated', c], ['cases', fmt(n)],
                   r === c ? 'agreement' : 'disagreement']);
        };
        cell.addEventListener('mouseenter', on); cell.addEventListener('focus', on);
        cell.addEventListener('mouseleave', () => hideTip(plot));
        cell.addEventListener('blur', () => hideTip(plot));
        svg.appendChild(cell);
        if (n) svg.appendChild(txt(String(n), {
          x: x + (cw - GAP) / 2, y: y + (chh - GAP) / 2 + 3.5, 'text-anchor': 'middle',
          fill: SEQ.indexOf(step) >= 4 ? ON_ACC : INK2,
          'font-size': 10.5, 'font-family': 'ui-monospace,monospace'
        }));
      });
    });
    plot.appendChild(svg);

    // scale legend: the ramp always ships with its own key
    const l = div('legend');
    l.innerHTML = '<span class="item"><span class="n">0</span>' +
      SEQ.slice(1).map(c => '<span class="swatch" style="background:' + c + '"></span>').join('') +
      '<span class="n">' + fmt(max) + '</span></span>' +
      '<span class="item"><span class="swatch" style="background:transparent;' +
      'border:1.5px solid ' + INK + '"></span><span>outlined = human and automated agree' +
      '</span></span>';
    host.appendChild(l);

    const trows = [];
    rows.forEach(r => cols.forEach(c => { if (get(r, c)) trows.push([r + ' / ' + c, fmt(get(r, c))]); }));
    tableTwin(host, ['you / automated', 'cases'], trows, opts.header);
  }

  /* ── meter: one ratio against a limit ──────────────────────────────────
     The track is the darkest step of the same ramp the fill comes from, so
     the state reads across the whole bar rather than only where it is full. */
  function meter(value, total) {
    const d = div('meter');
    const s = document.createElement('span');
    s.style.width = Math.max(total ? 1.5 : 0, pct(value, total)) + '%';
    d.appendChild(s);
    d.setAttribute('role', 'meter');
    d.setAttribute('aria-valuenow', String(value));
    d.setAttribute('aria-valuemax', String(total || 0));
    d.setAttribute('aria-label', fmt(value) + ' of ' + fmt(total));
    return d;
  }

  /* ── sparkline: trend inside a stat tile, no axes, no labels ─────────── */
  function sparkline(values, w, h) {
    w = w || 120; h = h || 26;
    // Under five samples there is no shape to see, and a two-point line reads
    // as a trend that is not there.
    if (!values || values.length < 5) return div('');
    const max = Math.max.apply(null, values) || 1;
    const X = i => (w * i) / (values.length - 1);
    const Y = v => h - 2 - (h - 4) * (v / max);
    const d = values.map((v, i) => (i ? 'L' : 'M') + X(i).toFixed(1) + ',' + Y(v).toFixed(1)).join('');
    const wrap = div('chart');
    const svg = el('svg', { viewBox: '0 0 ' + w + ' ' + h, height: h, 'aria-hidden': 'true' });
    // no area fill: a nearly flat series fills the box and reads as a solid
    // bar rather than as a line that happens to be flat
    svg.appendChild(el('line', { x1: 0, x2: w, y1: h - 1, y2: h - 1,
                                 stroke: LINE, 'stroke-width': 1 }));
    svg.appendChild(el('path', { d: d, fill: 'none', stroke: ACC, 'stroke-width': 1.5,
                                 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    wrap.appendChild(svg);
    return wrap;
  }

  return { fmt, pct, ms, stackedShare, trend, heatmap, meter, sparkline, legend,
           tableTwin, SEQ, ACC, div };
})();
