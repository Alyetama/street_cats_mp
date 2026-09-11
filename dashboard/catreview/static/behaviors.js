// The four small behaviours that used to be onclick="" attributes.
//
// They moved out of the markup so the Content-Security-Policy can say
// script-src 'self' with no 'unsafe-inline'. An inline handler and an injected
// <script> are the same thing to a browser, so a policy that permits one
// permits the other, and the header stops being a defence against XSS.
//
// Declarative, by data attribute, so a template asks for a behaviour rather
// than carrying a line of JavaScript:
//
//   data-close-target="help"     hide #help when this is clicked
//   data-select-on-click         select this field's whole contents on click
//   data-confirm="Are you sure?" ask before submitting, on the button
//   data-pwmeter                 draw the password strength meter here
//   data-pwmeter-username="me"   ...comparing against this literal name
//   data-pwmeter-username-from   ...or against the value of this field's id
(function () {
  function ready(fn) {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', fn);
    } else {
      fn();
    }
  }

  ready(function () {
    document.querySelectorAll('[data-close-target]').forEach(function (el) {
      el.addEventListener('click', function () {
        var t = document.getElementById(el.getAttribute('data-close-target'));
        if (t) t.hidden = true;
      });
    });

    document.querySelectorAll('[data-select-on-click]').forEach(function (el) {
      el.addEventListener('click', function () { el.select(); });
    });

    document.querySelectorAll('[data-confirm]').forEach(function (el) {
      el.addEventListener('click', function (ev) {
        if (!window.confirm(el.getAttribute('data-confirm'))) ev.preventDefault();
      });
    });

    // the strength meter, if this page has a password field and pwmeter.js
    // was loaded alongside it
    if (!window.CRPW) return;
    document.querySelectorAll('[data-pwmeter]').forEach(function (el) {
      var literal = el.getAttribute('data-pwmeter-username');
      var fromId = el.getAttribute('data-pwmeter-username-from');
      var src = literal !== null ? literal
              : fromId ? document.getElementById(fromId) : '';
      window.CRPW.attach(el, src);
    });
  });
})();
