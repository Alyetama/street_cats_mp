// shared helpers — no third-party code, nothing loaded from a CDN
const CR = {
  // The label vocabulary, in the one order the whole application uses: the
  // legend, the decision strip, the class-mix bar and the agreement matrix
  // all read left-to-right in this order, so a colour always sits where the
  // reviewer last saw it.
  LABELS: ['cat', 'dog', 'other_animal', 'not_animal', 'unsure'],
  KEYS: { cat: 'c', dog: 'd', other_animal: 'o', not_animal: 'n', unsure: 'u' },

  color(label) { return 'var(--' + label + ')'; },
  // Any design token, resolved. Canvas strokes and SVG attributes cannot take
  // a var(), so they used to carry copies of the token values and went stale
  // the moment the theme was re-stepped. One source of truth: the stylesheet.
  tok(name, fallback) {
    return getComputedStyle(document.documentElement)
      .getPropertyValue('--' + name).trim() || fallback || '#979fab';
  },
  // resolved hex, for SVG marks and canvas strokes
  hex(label) {
    return getComputedStyle(document.documentElement)
      .getPropertyValue('--' + label).trim() || '#979fab';
  },
  nice(label) { return String(label || '').replace(/_/g, ' '); },

  // Anything a person typed that ends up inside an innerHTML string goes
  // through here first. A delegated-work note is written by an administrator
  // and read by whoever it was delegated to, so an unescaped one executes in
  // that reviewer's session -- including the owner's.
  esc(value) {
    return String(value === null || value === undefined ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  },

  qs(k, d) { return new URLSearchParams(location.search).get(k) || d; },
  // Who "I" am, resolved the same way the server resolves it on a write.
  // The server attributes a label with no annotator to the name it was started
  // with, so a browser that asked for the empty string was reading back under
  // an identity nothing is ever stored under -- "my annotations" came up empty
  // while the queue counted hundreds of labels.
  annotator() {
    let a = localStorage.getItem('catdash_annotator');
    if (!a) a = CR.qs('annotator', '') || '';
    if (!a) {
      const el = document.getElementById('annotator');
      a = (el && el.dataset.default) || '';
    }
    return a;
  },
  setAnnotator(a) { localStorage.setItem('catdash_annotator', a); },

  // The gate wants proof that a state-changing request came from our own
  // page. The cookie is SameSite=Lax, which already blocks a cross-site form
  // post; this is the second lock and the one that survives a browser that
  // gets Lax wrong.
  csrf() {
    const m = document.querySelector('meta[name="csrf-token"]');
    return (m && m.content) || '';
  },

  // A read that fails because the server was restarting, or because the link
  // dropped for a second, is not a real answer -- and it used to become one:
  // one failed fetch left the page empty until somebody reloaded it by hand.
  // Reads are retried; writes never are, because a repeated POST /api/label
  // is a second opinion nobody gave.
  RETRIES: [250, 700, 1600],
  _retryable(status) { return !status || status === 502 || status === 503 || status === 504; },
  _sleep(ms) { return new Promise(r => setTimeout(r, ms)); },

  async api(path, opts) {
    opts = opts || {};
    const method = (opts.method || 'GET').toUpperCase();
    const idempotent = method === 'GET' || method === 'HEAD';
    if (!idempotent) {
      opts.headers = Object.assign({ 'X-CSRF-Token': CR.csrf() }, opts.headers || {});
    }
    let attempt = 0;
    for (;;) {
      let r = null, netErr = null;
      try {
        r = await fetch(path, opts);
      } catch (e) {
        netErr = e;                       // no response at all: down, or offline
      }
      if (r) {
        // A 200 whose body is not JSON is not an answer. This used to be
        // swallowed and returned as null, so the page rendered nothing at all
        // and the server log showed a perfectly healthy 200 -- a truncated
        // reply from a dropped connection reads exactly like an empty project.
        let j = null, unreadable = false;
        if (r.status !== 204) {
          try { j = await r.json(); } catch (e) { unreadable = true; }
        }
        if (r.status === 401) {
          // the session went away underneath us; say so once rather than
          // scattering "load failed" across every panel
          const to = (j && j.login) || '/login';
          CR.flash('Your session has ended. Taking you back to sign in…', 4000, true);
          setTimeout(() => { location.href = to + '?next=' +
            encodeURIComponent(location.pathname + location.search); }, 900);
          const e = new Error('signed out'); e.signedOut = true; throw e;
        }
        if (r.ok && !unreadable) return j;
        if (r.ok) {
          if (idempotent && attempt < CR.RETRIES.length) { await CR._sleep(CR.RETRIES[attempt++]); continue; }
          const e = new Error('the reply could not be read as JSON');
          e.transient = true; throw e;
        }
        if (!(idempotent && CR._retryable(r.status) && attempt < CR.RETRIES.length)) {
          const e = new Error((j && j.error) || (r.status + ' ' + r.statusText));
          e.status = r.status; e.transient = CR._retryable(r.status);
          throw e;
        }
      } else if (!(idempotent && attempt < CR.RETRIES.length)) {
        const e = new Error(navigator.onLine === false
          ? 'this browser is offline'
          : 'the dashboard did not answer (' + (netErr && netErr.message) + ')');
        e.transient = true; throw e;
      }
      await CR._sleep(CR.RETRIES[attempt++]);
    }
  },
  post(path, body) {
    return CR.api(path, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
  },

  flash(msg, ms, bad) {
    const d = document.createElement('div');
    d.className = 'flash' + (bad ? ' bad' : '');
    d.setAttribute('role', bad ? 'alert' : 'status');
    d.textContent = msg;
    document.body.appendChild(d);
    CR._stackFlashes();
    setTimeout(() => { d.remove(); CR._stackFlashes(); }, ms || 1800);
  },
  /* A toast that carries one action, for a write that has already happened.

     Undo is the case it exists for: the reviewer is told what was saved and
     given a few seconds to take it back, without having to remember a key or
     leave the page.

     It is a .flash, so it stacks through _stackFlashes() with every other
     toast rather than landing on top of one -- a reviewer labelling at speed
     gets a column of them, not a pile. Beyond MAX_ACTION_TOASTS the oldest is
     dismissed early: those are the ones closest to expiring anyway, and a
     stack tall enough to run off the top of the window is not an offer of
     anything.

     Returns { dismiss }, so a caller that undoes the same thing by another
     route can take its toast down instead of leaving a button that would
     act on a row which is no longer there. */
  MAX_ACTION_TOASTS: 4,

  actionToast(opts) {
    opts = opts || {};
    const live = [...document.querySelectorAll('.flash.act')];
    for (const old of live.slice(0, Math.max(0, live.length - (CR.MAX_ACTION_TOASTS - 1)))) {
      if (old._dismiss) old._dismiss();
    }

    const d = document.createElement('div');
    d.className = 'flash act';
    d.setAttribute('role', 'status');

    // A picture, when the caller has one. Four toasts that differ only by a
    // candidate id are four identical toasts; the thumbnail is what makes
    // "which one was that" answerable without reading a hex string.
    if (opts.thumb) {
      const im = document.createElement('img');
      im.className = 'act-thumb';
      im.alt = '';                                 // decorative: the text says it
      im.loading = 'eager';
      // a missing source file must not leave a broken-image glyph sitting in
      // the toast -- the toast is still useful without the picture
      im.onerror = () => { im.remove(); CR._stackFlashes(); };
      im.src = opts.thumb;
      d.appendChild(im);
    }

    const msg = document.createElement('span');
    msg.className = 'act-text';
    msg.textContent = opts.text || '';           // textContent: never innerHTML
    d.appendChild(msg);

    const b = document.createElement('button');
    b.className = 'btn ghost';
    b.type = 'button';
    b.textContent = opts.action || 'Undo';
    d.appendChild(b);

    let done = false;
    let timer = null;
    function dismiss() {
      if (done) return;
      done = true;
      if (timer) { clearTimeout(timer); timer = null; }
      d.remove();
      CR._stackFlashes();
    }
    d._dismiss = dismiss;

    b.addEventListener('click', () => {
      if (done) return;
      // disabled before the handler runs: the action is a write, and a second
      // click while the first is in flight is a second withdrawal of a row
      // that is already gone
      b.disabled = true;
      const act = opts.onAction;
      dismiss();
      if (act) act();
    });

    document.body.appendChild(d);
    CR._stackFlashes();
    timer = setTimeout(dismiss, opts.ms || 5000);
    return { dismiss };
  },

  // they used to share one fixed position, so a failure landed underneath the
  // success it was contradicting
  _stackFlashes() {
    let y = 18;
    // `body > .flash`, not `.flash`: this writes style.bottom on what it
    // finds, so it must only ever find the toasts it owns -- which are the
    // ones appended to the body. Anything else that happens to share the
    // class name is somebody else's element to position.
    [...document.querySelectorAll('body > .flash')].reverse().forEach(f => {
      f.style.bottom = y + 'px';
      y += f.offsetHeight + 8;
    });
  },

  /* A page that cannot reach the API used to say so in a toast that faded
     after five seconds, leaving every field showing an em dash. A dash is how
     this app writes "nothing recorded", so a failed load was indistinguishable
     from an empty project, and it stayed that way until somebody reloaded by
     hand -- which is why a restart, or a moment of bad network, looked like a
     dashboard that could not get any data.

     A page hands its loader to this instead. A failure raises a banner that
     STAYS until a load succeeds, and the page retries itself: on a backoff, on
     the tab being looked at again, and on the network coming back. */
  watchdog(run, opts) {
    opts = opts || {};
    const label = opts.label || 'the dashboard';
    let inflight = false, healthy = false, attempt = 0, timer = null, slow = null;
    let pending = false, errored = false;
    const BACKOFF = [3000, 8000, 20000, 45000];

    function host() {
      let b = document.getElementById('cr-banner');
      if (!b) {
        b = document.createElement('div');
        b.id = 'cr-banner';
        b.setAttribute('role', 'alert');
        const main = document.querySelector('main') || document.body;
        main.insertBefore(b, main.firstChild);
      }
      return b;
    }
    function clear() {
      const b = document.getElementById('cr-banner');
      if (b) b.remove();
    }
    function show(msg, retryIn) {
      const b = host();
      // role="alert" re-announces whatever is rebuilt inside it, and this is
      // rebuilt on every backoff attempt: leave an unchanged message alone so
      // a screen reader is not told the same thing every three seconds
      const key = 'e' + msg + '|' + (retryIn || 0);
      if (b.dataset.said === key) return;
      b.dataset.said = key;
      b.className = 'banner bad';
      b.innerHTML = '';
      const t = document.createElement('div');
      const said = String(msg || '');
      t.innerHTML = '<b>Could not reach ' + CR.esc(label) + '.</b> ' +
        CR.esc(said.charAt(0).toUpperCase() + said.slice(1)) +
        (retryIn ? ' Trying again in ' + Math.round(retryIn / 1000) + 's.' : '');
      const btn = document.createElement('button');
      btn.className = 'btn'; btn.textContent = 'Try again now';
      btn.onclick = () => go(true);
      b.appendChild(t); b.appendChild(btn);
    }
    function waiting() {
      // once something has failed, the failure is the message: a retry behind
      // it must not flip the banner back to "loading" every few seconds
      if (healthy || errored) return;
      const b = host();
      b.dataset.said = 'loading';
      b.className = 'banner';
      b.textContent = 'Loading ' + label + '…';
    }

    async function go(manual) {
      // A second call while one is in flight used to be dropped. The caller is
      // usually a person -- the next page, a different queue -- and the state
      // they changed has already moved, so dropping the load leaves the page
      // showing the previous answer under the new label. Run it after.
      if (inflight) { pending = true; return; }
      if (timer) { clearTimeout(timer); timer = null; }
      if (manual) attempt = 0;
      inflight = true;
      // a first load that is merely slow must not look like a broken one
      slow = setTimeout(waiting, 600);
      try {
        await run();
        healthy = true; errored = false; attempt = 0; clear();
      } catch (e) {
        if (e && e.signedOut) return;     // the redirect is already happening
        healthy = false; errored = true;
        const wait = BACKOFF[Math.min(attempt, BACKOFF.length - 1)];
        show(e && e.message ? e.message : String(e), wait);
        attempt++;
        timer = setTimeout(() => { timer = null; go(); }, wait);
      } finally {
        inflight = false;
        clearTimeout(slow);
        if (pending) { pending = false; go(true); }
      }
    }

    // the two moments a person expects a stuck page to sort itself out
    window.addEventListener('online', () => { if (!healthy) go(true); });
    document.addEventListener('visibilitychange', () => {
      if (!healthy && document.visibilityState === 'visible') go(true);
    });
    return go;
  },

  // key/value readout. Empty values are dropped rather than rendered as a
  // dash, because a rail full of dashes reads as broken.
  kv(el, pairs) {
    el.innerHTML = '';
    el.className = 'kv';
    for (const [k, v] of pairs) {
      if (v === null || v === undefined || v === '') continue;
      const dt = document.createElement('dt'); dt.textContent = k;
      const dd = document.createElement('dd');
      if (v && v.nodeType) dd.appendChild(v); else dd.textContent = v;
      el.appendChild(dt); el.appendChild(dd);
    }
    if (!el.children.length) {
      const dd = document.createElement('dd');
      dd.className = 'muted'; dd.style.gridColumn = '1/-1'; dd.textContent = 'nothing recorded';
      el.appendChild(dd);
    }
  },

  // A page script that runs against markup it does not match dies on the first
  // null and takes the whole page with it -- no images, no data, no message.
  // That is exactly what a half-deployed server produces: static files are read
  // from disk on every request while templates and Python are held in the
  // running process, so new assets meet old markup. Say so, instead of throwing.
  requires(ids) {
    const missing = ids.filter(id => !document.getElementById(id));
    if (!missing.length) return true;
    console.error('catreview: page is missing elements its script needs:', missing);
    const host = document.querySelector('main') || document.body;
    const b = document.createElement('div');
    b.className = 'stale';
    b.setAttribute('role', 'alert');
    b.innerHTML =
      '<b>This page could not start.</b> Its script needs elements this page does not have (' +
      missing.slice(0, 6).map(m => '<code>#' + m + '</code>').join(', ') +
      (missing.length > 6 ? ', and ' + (missing.length - 6) + ' more' : '') + ').<br>' +
      'That almost always means the server is running an older build than the static files it ' +
      'is serving. Restart it, then reload this page.';
    host.prepend(b);
    return false;
  },

  fmt(v, n) {
    return (v === null || v === undefined || v === '') ? null
      : (typeof v === 'number' ? v.toFixed(n === undefined ? 3 : n) : String(v));
  },

  // A probability is easier to feel as a length than to read as a decimal, so
  // the advisory panel shows both. Amber, never a class hue: this is machine
  // output and must not look like a vote for one of the five labels.
  pbar(value) {
    const w = document.createElement('div'); w.className = 'pbar';
    const t = document.createElement('div'); t.className = 'pbar-track';
    const f = document.createElement('div'); f.className = 'pbar-fill';
    f.style.width = Math.max(0, Math.min(100, value * 100)).toFixed(1) + '%';
    t.appendChild(f);
    const v = document.createElement('span'); v.className = 'pbar-val';
    v.textContent = value.toFixed(3);
    w.appendChild(t); w.appendChild(v);
    return w;
  }
};

document.addEventListener('DOMContentLoaded', () => {
  const inp = document.getElementById('annotator');
  // signed in: the identity is the account, and the box is a hidden carrier
  // for it rather than something to type into
  if (inp && inp.type !== 'hidden') {
    // show the effective name rather than an empty box: the reviewer has to be
    // able to see which identity their work is being filed under
    inp.value = CR.annotator();
    inp.addEventListener('change', () => {
      const v = inp.value.trim();
      CR.setAnnotator(v || (inp.dataset.default || ''));
      inp.value = CR.annotator();
      CR.flash('Labels are now attributed to "' + (CR.annotator() || '(unset)') + '"');
      // whoever is showing "mine" needs to know it means someone else now
      document.dispatchEvent(new CustomEvent('catdash:annotator',
                                             { detail: CR.annotator() }));
    });
  }
  // mark the page you are on — the old nav gave no indication at all
  document.querySelectorAll('.topbar nav a').forEach(a => {
    const p = a.getAttribute('href').split('?')[0];
    if (p === location.pathname) a.setAttribute('aria-current', 'page');
  });
});
