// Live feedback while a password is being chosen.
//
// THIS IS NOT THE POLICY. The policy is accounts.password_problem() on the
// server, which runs on all three paths that can set a password — creating an
// account, changing one, and redeeming an invitation — and which a request
// posted straight at the endpoint meets exactly as the form does. What follows
// is a mirror of the same rules, close enough to stop somebody typing a
// password the server is about to refuse, and it never decides anything.
//
// Nothing here is sent anywhere. The password is read out of the field in the
// page and never leaves it: a "check my password" endpoint would put every
// half-typed password into a request log.
(function () {
  var MIN = 12;

  // The head of the list the server holds. Enough to catch the common cases
  // as they are typed; the server has the rest, plus the system wordlist.
  var COMMON = ('password passwort qwerty qwertyuiop qwertyuiopasdfghjkl azerty ' +
    'asdfgh asdfghjkl zxcvbn zxcvbnm qazwsx 1qaz2wsx 1q2w3e4r qwer1234 ' +
    '123456 1234567 12345678 123456789 1234567890 987654321 abc123 abcd1234 ' +
    'letmein iloveyou welcome admin administrator root guest default changeme ' +
    'changeit secret trustno1 sunshine princess dragon monkey football ' +
    'baseball superman batman pokemon starwars computer internet google ' +
    'facebook liverpool manchester arsenal chelsea barcelona ' +
    'passwordpassword loveyouforever forgotpassword letmeinplease rememberme ' +
    'university dissertation research annotation catdashboard streetcats ' +
    'catreview biodiversity mapillary summer winter spring autumn ' +
    'january february september december monday tuesday wednesday thursday ' +
    'friday saturday sunday').split(' ');

  var WALKS = ['qwertyuiop', 'asdfghjkl', 'zxcvbnm', 'abcdefghijklmnopqrstuvwxyz',
               '0123456789', '9876543210', '1qaz2wsx3edc', '1q2w3e4r5t'];

  var LEET = { '0': 'o', '1': 'l', '3': 'e', '4': 'a', '5': 's', '7': 't',
               '8': 'b', '9': 'g', '@': 'a', '$': 's', '!': 'i', '|': 'l' };
  var LEET2 = { '0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '7': 't',
                '8': 'b', '9': 'g', '@': 'a', '$': 's', '!': 'l', '|': 'i' };

  function unleet(s, table) {
    return s.replace(/[013456789@$!|]/g, function (c) { return table[c] || c; });
  }

  // The same reductions the server makes: decoration comes off before the
  // list is consulted, so Password123! is looked up as password.
  function forms(pw) {
    var low = pw.toLowerCase();
    var out = {};
    var queue = [low];
    for (var round = 0; round < 4 && queue.length; round++) {
      var next = [];
      for (var i = 0; i < queue.length; i++) {
        var f = queue[i];
        if (!f || out[f]) continue;
        out[f] = true;
        next.push(unleet(f, LEET));
        next.push(unleet(f, LEET2));
        next.push(f.replace(/^[^a-z]+/, '').replace(/[^a-z]+$/, ''));
        next.push(f.replace(/[^a-z0-9]/g, ''));
        var half = f.length / 2;
        if (f.length % 2 === 0 && f.slice(0, half) === f.slice(half)) {
          next.push(f.slice(0, half));
        }
      }
      queue = next;
    }
    return out;
  }

  function longestRepeat(pw) {
    var best = pw ? 1 : 0, run = 1;
    for (var i = 1; i < pw.length; i++) {
      run = pw[i] === pw[i - 1] ? run + 1 : 1;
      if (run > best) best = run;
    }
    return best;
  }

  function longestWalk(pw) {
    var low = pw.toLowerCase(), best = 0;
    for (var n = low.length; n > 3; n--) {
      if (n <= best) break;
      for (var i = 0; i + n <= low.length; i++) {
        var seg = low.slice(i, i + n);
        var rev = seg.split('').reverse().join('');
        for (var w = 0; w < WALKS.length; w++) {
          if (WALKS[w].indexOf(seg) >= 0 || WALKS[w].indexOf(rev) >= 0) {
            best = n; break;
          }
        }
        if (best >= n) break;
      }
    }
    return best;
  }

  function bare(s) { return (s || '').toLowerCase().replace(/[^a-z0-9]/g, ''); }

  function problem(pw, username) {
    if (!pw) return null;                       // say nothing about an empty box
    if (pw.length < MIN) {
      return 'At least ' + MIN + ' characters — ' + (MIN - pw.length) + ' to go.';
    }
    if (pw !== pw.trim()) return 'It cannot start or end with a space.';
    var f = forms(pw);
    for (var i = 0; i < COMMON.length; i++) {
      if (f[COMMON[i]]) {
        return 'That is one of the passwords a guessing attack tries first, ' +
               'with or without the digits on the end.';
      }
    }
    var b = bare(pw);
    var u = bare(username);
    if (u && u.length >= 3 && b.indexOf(u) >= 0) {
      return 'Do not put your username in your password.';
    }
    var names = ['catreview', 'catdash', 'streetcats', 'dashboard', 'annotate'];
    for (var j = 0; j < names.length; j++) {
      if (b.indexOf(names[j]) >= 0) {
        return 'Do not put the name of this site in your password.';
      }
    }
    var distinct = {}, n = 0;
    for (var k = 0; k < pw.length; k++) {
      if (!distinct[pw[k]]) { distinct[pw[k]] = true; n++; }
    }
    if (n < 6) {
      return 'Too few different characters (' + n + '). Length made of one or ' +
             'two characters is not length.';
    }
    if (longestRepeat(pw) >= 4) return 'One character repeats too many times in a row.';
    if (longestWalk(pw) >= 6) return 'That is a run straight along the keyboard.';
    if (/^\d+$/.test(pw)) return 'An all-digit password is guessed too fast. Add words.';
    return null;
  }

  function score(pw, username) {
    if (!pw || problem(pw, username)) return 0;
    var distinct = {}, n = 0;
    for (var k = 0; k < pw.length; k++) {
      if (!distinct[pw[k]]) { distinct[pw[k]] = true; n++; }
    }
    var s = 1;
    if (pw.length >= 16) s++;
    if (pw.length >= 20) s++;
    if (n >= 12) s++;
    return Math.min(4, s);
  }

  var WORD = ['too short', 'acceptable', 'good', 'strong', 'very strong'];

  function attach(input, usernameSource) {
    if (!input) return;
    var wrap = document.createElement('div');
    wrap.style.margin = '2px 0 0';
    var bar = document.createElement('div');
    bar.className = 'meter thin';
    var fill = document.createElement('span');
    fill.style.width = '0%';
    fill.style.transition = 'width .12s linear';
    bar.appendChild(fill);
    var text = document.createElement('p');
    text.className = 'note';
    text.style.margin = '6px 0 0';
    // announced, but not on every keystroke: polite, and only when it changes
    text.setAttribute('aria-live', 'polite');
    wrap.appendChild(bar);
    wrap.appendChild(text);
    input.parentNode.insertBefore(wrap, input.nextSibling);

    function username() {
      if (!usernameSource) return '';
      if (typeof usernameSource === 'string') return usernameSource;
      return usernameSource.value || '';
    }

    var last = null;
    function draw() {
      var pw = input.value || '';
      var why = problem(pw, username());
      var s = score(pw, username());
      var pct = pw ? Math.max(6, (s / 4) * 100) : 0;
      fill.style.width = pct + '%';
      fill.style.background = s >= 3 ? 'var(--cat)'
                            : s === 2 ? 'var(--acc)'
                            : s === 1 ? 'var(--warn, var(--acc))' : 'var(--danger)';
      var msg = !pw ? '' : (why ? why : WORD[s] + ' — this one is fine.');
      if (msg !== last) { text.textContent = msg; last = msg; }
    }
    input.addEventListener('input', draw);
    if (usernameSource && usernameSource.addEventListener) {
      usernameSource.addEventListener('input', draw);
    }
    draw();
  }

  window.CRPW = { attach: attach, problem: problem, score: score, MIN: MIN };
})();
