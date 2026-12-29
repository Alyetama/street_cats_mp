/* The job card of the dataset page.
 *
 * Four questions about work that is running somewhere else -- is it alive,
 * how far has it got, what is it saying, and can I stop it -- asked in one
 * place, so a second page that starts jobs does not ask them again.
 *
 * A lexical `const`, not a property of window: common.js declares CR the same
 * way, and a page that guards on `window.CRJobs` would find it undefined
 * forever. (map.js guarded on window.CR and silently fell back to its default
 * for every design token until that was fixed.)
 *
 * Everything here builds DOM with createElement and textContent. The policy is
 * script-src 'self' with no 'unsafe-eval' and there is no templating in this
 * application; a job's argv and a log tail are the two things on these pages
 * most likely to contain a '<'.
 */
const CRJobs = {
  // 3s while something is running, 20s when nothing is. One timer, re-armed
  // after each answer rather than a fixed interval, so a slow reply cannot
  // stack requests on top of each other.
  LIVE_MS: 3000,
  IDLE_MS: 20000,

  ago(iso) {
    if (!iso) return '';
    const t = Date.parse(iso);
    if (isNaN(t)) return String(iso);
    let s = Math.max(0, (Date.now() - t) / 1000);
    if (s < 60) return Math.round(s) + 's ago';
    if (s < 3600) return Math.round(s / 60) + 'm ago';
    if (s < 86400) return (s / 3600).toFixed(1) + 'h ago';
    return Math.round(s / 86400) + 'd ago';
  },

  bytes(n) {
    if (n === null || n === undefined) return '';
    const u = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0, v = Number(n);
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (i ? v.toFixed(1) : String(v)) + ' ' + u[i];
  },

  el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  },

  stateTag(job) {
    const t = this.el('span', 'tag' + (job.running ? '' : ' quiet'), job.state);
    if (job.state === 'failed' || job.state === 'interrupted') {
      t.className = 'tag';
      t.style.background = 'var(--danger)';
      t.style.color = 'var(--on-acc)';
    }
    return t;
  },

  /* One job, drawn in full: what it is, how far it has got, what it was asked
   * to do, and the buttons that act on it. `onact` is called with
   * ('cancel'|'forget', job) and is responsible for the request. */
  card(host, job, onact) {
    host.innerHTML = '';
    if (!job) return;

    const head = this.el('div', 'toolrow');
    head.appendChild(this.stateTag(job));
    head.appendChild(this.el('span', 'micro', job.id));
    if (job.who) head.appendChild(this.el('span', 'micro', 'started by ' + job.who));
    head.appendChild(this.el('span', 'micro', this.ago(job.started_at)));
    if (job.running && !job.detached) {
      // The one fact an operator cannot get from anywhere else, and the
      // difference between `systemctl restart` being free and costing an hour.
      const w = this.el('span', 'tag', 'not detached');
      w.style.background = 'var(--danger)';
      w.style.color = 'var(--on-acc)';
      w.title = 'the user manager could not be reached, so restarting the '
              + 'dashboard would kill this job';
      head.appendChild(w);
    }
    head.appendChild(this.el('span', 'grow'));
    if (job.running) {
      const stop = this.el('button', 'btn ghost', 'Stop');
      stop.type = 'button';
      stop.addEventListener('click', () => onact && onact('cancel', job));
      head.appendChild(stop);
    } else {
      const f = this.el('button', 'btn ghost', 'Forget');
      f.type = 'button';
      f.addEventListener('click', () => onact && onact('forget', job));
      head.appendChild(f);
    }
    host.appendChild(head);

    if (job.progress && job.progress.total) {
      const frac = Math.max(0, Math.min(1, job.progress.done / job.progress.total));
      host.appendChild(CR.pbar(frac));
      host.appendChild(this.el('p', 'note',
        job.progress.done + ' of ' + job.progress.total + ' ' +
        (job.progress.what || '')));
    }
    if (!job.running) {
      const bits = [];
      if (job.exit_code !== null && job.exit_code !== undefined) {
        bits.push('exit ' + job.exit_code);
      }
      if (job.ended_at) bits.push('ended ' + this.ago(job.ended_at));
      if (job.note) bits.push(job.note);
      if (bits.length) host.appendChild(this.el('p', 'note', bits.join(' · ')));
    }

    // What that button actually did. The answer should not be "read the
    // source", so the argv is on the page.
    if (job.argv && job.argv.length) {
      const d = this.el('details');
      d.appendChild(this.el('summary', 'micro', 'the command'));
      d.appendChild(this.el('p', 'path mono', job.argv.join(' ')));
      host.appendChild(d);
    }

    const logwrap = this.el('div', 'logwrap');
    logwrap.appendChild(this.el('pre', null, ''));
    logwrap.hidden = true;
    const toggle = this.el('button', 'btn ghost', 'Show output');
    toggle.type = 'button';
    toggle.addEventListener('click', () => {
      logwrap.hidden = !logwrap.hidden;
      toggle.textContent = logwrap.hidden ? 'Show output' : 'Hide output';
      if (!logwrap.hidden) this.pullLog(job.id, logwrap);
    });
    host.appendChild(toggle);
    host.appendChild(logwrap);
    host._crLog = logwrap;
  },

  /* The log tail. Polled, never streamed: there is no SSE or websocket
   * anywhere in this application and a training log does not need one. The
   * server bounds what it reads AND what it sends. */
  async pullLog(jobId, logwrap) {
    if (!logwrap || logwrap.hidden) return;
    let j;
    try {
      j = await CR.api('/api/jobs/log?job=' + encodeURIComponent(jobId));
    } catch (e) {
      return;                       // the next tick will try again
    }
    const pre = logwrap.querySelector('pre');
    if (!pre) return;
    const atEnd = logwrap.scrollTop + logwrap.clientHeight >= logwrap.scrollHeight - 24;
    pre.textContent = j.log || '';
    // Follow the tail only if the reader was already at it; a reader who has
    // scrolled up is reading something and should not be yanked back.
    if (atEnd) logwrap.scrollTop = logwrap.scrollHeight;
  },

  /* A compact list of past jobs. */
  list(host, jobs, onact) {
    host.innerHTML = '';
    if (!jobs || !jobs.length) {
      host.appendChild(this.el('p', 'empty', 'Nothing has been run yet.'));
      return;
    }
    jobs.forEach(j => {
      const row = this.el('div', 'toolrow');
      row.appendChild(this.stateTag(j));
      const what = (j.meta && (j.meta.run || j.meta.queue)) || j.lane;
      row.appendChild(this.el('span', 'micro', what));
      row.appendChild(this.el('span', 'grow'));
      row.appendChild(this.el('span', 'status' + (j.state === 'failed' ? ' failed' : ''),
                              this.ago(j.started_at)));
      if (!j.running) {
        const f = this.el('button', 'btn ghost', '×');
        f.type = 'button';
        f.title = 'forget this job';
        f.addEventListener('click', () => onact && onact('forget', j));
        row.appendChild(f);
      }
      host.appendChild(row);
    });
  },

  /* cancel / forget, with the confirmation the destructive one deserves. */
  async act(what, job) {
    if (what === 'cancel' &&
        !window.confirm('Stop ' + job.id + '? Work already done is kept, but the '
                        + 'run itself does not resume.')) {
      return false;
    }
    await CR.api('/api/jobs/' + what, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: job.id }),
    });
    return true;
  },
};
