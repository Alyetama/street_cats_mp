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

    // data-copy="<text>" — put it on the clipboard, and say so on the button.
    // The value is carried on the attribute rather than read out of the DOM so
    // what is copied is exactly what the server rendered, not whatever the
    // cell happens to look like after wrapping.
    document.querySelectorAll('[data-copy]').forEach(function (el) {
      el.addEventListener('click', function () {
        var text = el.getAttribute('data-copy') || '';
        var said = el.textContent;
        function done(ok) {
          el.textContent = ok ? 'copied' : 'press Ctrl+C';
          el.classList.toggle('on', ok);
          setTimeout(function () {
            el.textContent = said;
            el.classList.remove('on');
          }, 1400);
        }
        // The async clipboard needs a secure context and a permission that can
        // be refused, so there is always a second way through: a throwaway
        // textarea and the old execCommand, and failing that the text is left
        // selected for the person to copy by hand.
        if (navigator.clipboard && window.isSecureContext) {
          navigator.clipboard.writeText(text).then(function () { done(true); },
                                                   function () { fallback(); });
          return;
        }
        fallback();

        function fallback() {
          var ta = document.createElement('textarea');
          ta.value = text;
          ta.setAttribute('readonly', '');
          ta.style.position = 'fixed';
          ta.style.top = '-1000px';
          document.body.appendChild(ta);
          ta.select();
          var ok = false;
          try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
          ta.remove();
          done(ok);
        }
      });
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
