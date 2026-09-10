// What the signed-in reviewer has been asked to do.
//
// A delegated target lives in the accounts database and the work counted
// against it lives in the annotation database, so the server joins the two and
// this only draws the result. Progress counts labels written AFTER the target
// was set, which is why a fresh target starts at zero however much the person
// has already done.
(function () {
  function el(id) { return document.getElementById(id); }

  function card(a, labels) {
    const d = document.createElement('div');
    d.className = 'panel';
    d.style.padding = '12px 14px';
    d.style.marginBottom = '10px';
    const state = a.state === 'met' ? 'target met'
                : a.state === 'overdue' ? 'overdue' : 'in progress';
    const colour = a.state === 'met' ? 'var(--cat)'
                 : a.state === 'overdue' ? 'var(--danger)' : 'var(--acc)';
    d.innerHTML =
      '<div class="sh" style="display:flex;gap:8px;align-items:center">' +
        CR.esc(labels[a.surface] || a.surface) +
        '<span class="grow"></span>' +
        '<span style="color:' + colour + '">' + state + '</span></div>' +
      '<div class="stat"><div class="v sm">' + a.done + ' / ' + a.target + '</div></div>' +
      '<div class="meter thin" style="margin:10px 0 6px"><span style="width:' +
        a.pct.toFixed(1) + '%;background:' + colour + '"></span></div>' +
      '<div class="tiny muted">' +
        (a.remaining ? a.remaining + ' to go' : 'nothing left to do here') +
        (a.due_at ? ' · due ' + new Date(a.due_at * 1000)
                      .toISOString().slice(0, 10) : '') +
        (a.created_by_name ? ' · set by ' + CR.esc(a.created_by_name) : '') +
      '</div>' +
      (a.note ? '<div class="note" style="margin:8px 0 0">' + CR.esc(a.note) + '</div>' : '');
    return d;
  }

  async function load() {
    const host = el('my-assignments');
    if (!host) return;
    try {
      const j = await CR.api('/api/my_assignments');
      host.innerHTML = '';
      if (!j.assignments.length) {
        host.innerHTML = '<div class="empty"><b>Nothing delegated</b>' +
          'Nobody has set you a target. Review whatever the queue serves.</div>';
        return;
      }
      j.assignments.forEach(a => host.appendChild(card(a, j.surface_label)));
    } catch (e) {
      host.innerHTML = '<p class="note">Could not load your targets: ' + e.message + '</p>';
    }
  }

  document.addEventListener('DOMContentLoaded', load);
})();
