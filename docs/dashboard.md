# Cat review dashboard (`catreview`)

Standalone human-review application for the street cats study. **Separate from
the street dogs dashboard in every respect**: its own code under
`dashboard/` in this repository, its own SQLite database, its own port and its own asset
cache. Nothing is imported from the dog project's checkout, no file is shared with it, and
nothing is ever written into it.

Paths in this document are relative to the checkout. Nothing tracked here names
one machine's account, drives or addresses: what is only true of the host it
runs on is in `dashboard/local.json`, which git does not track
(`dashboard/local.example.json` shows the keys; `catreview/local.py` reads it).

| | cat dashboard | dogs dashboard |
|---|---|---|
| code | `dashboard/` | `tools/dashboard/` in the dog project |
| port | **8611** | 8050 |
| database | `data/labels/labels.sqlite` | its own |
| asset cache | `dashboard/cache/` | its own |

Both can run at the same time.

## Launch

```bash
python dashboard/run_dashboard.py serve \
    --host 127.0.0.1 --port 8611 --annotator <your-name>
```

Then open <http://127.0.0.1:8611/>. To reach it from another machine on a
private network, a comma-separated list of addresses (the way the dogs service
takes one) is *not* supported here — pass a single interface, e.g.
`--host 0.0.0.0`, or tunnel with `ssh -L 8611:127.0.0.1:8611 <user>@<host>`.

`python` is the dashboard environment's interpreter, the only environment that
needs to be involved (flask, pillow, pyarrow). Startup imports every `queue_*.parquet` it finds; pass
`--no-import` to skip that.

Runtime knobs, all optional: `--root` (project root, default the checkout
the script is in), `--db` (override the SQLite path), `--cache` (asset cache dir).
Environment equivalents: `CATDASH_ROOT`, `CATDASH_PORT`, `CATDASH_CACHE`.
The server refuses to start on port 8050.

### Image roots

Frames and crops are served only from the directories listed as
`image_roots` in `dashboard/local.json`, plus the project root and anything in
`CATDASH_IMAGE_ROOTS` (`os.pathsep`-separated). A task whose `frame_path` falls
outside them answers **403** on its picture, which on its own looks like a
broken dashboard rather than a queue the configuration has not caught up with.

Startup therefore names any queue in that state, with the directory and the
exact variable to set, and the overview page carries the same list in an
**images that cannot be served** panel. `/api/image_roots` returns it as JSON.

The directory of the `other_animals_frames` queue is in that list because its
682 frames live there rather than on the four image drives; until it was added
the whole queue answered 403 on every picture. The list is a file rather than
only an environment variable because a queue
that goes dark whenever someone forgets a prefix is worse than an explicit,
reviewed entry. New entries are added one directory at a time — never a parent
"just in case" — because this list is what stops a queue file from pointing the
server at arbitrary paths on disk.

## Pointing it at a queue

Queue files are read from `data/candidates/` and must be named
`queue_<name>.parquet` with the columns of the interface contract
(`cand_id, task_type, image_id, det_idx, crop_path, frame_path, x1..y2,
box_px, siglip_cat, siglip_top1, siglip_top1_p, llm_verdict, llm_conf,
priority, source_pool, stratum, seq, cell, iso3, cam_grp, camera_type, ts,
is_pano, width, height`). `cand_id`, `task_type`, `image_id`, `det_idx`,
`frame_path`, `priority` and `seq` are mandatory; the rest may be null.

* Drop the file in and press **reload queues from disk** on the overview page,
  or run `run_dashboard.py import-queue [--queue <name>]`.
* Review one queue: <http://127.0.0.1:8611/review?queue=NAME> (crops) or
  <http://127.0.0.1:8611/frames?queue=NAME> (frame boxes). Omit `queue` to
  work across all of them in global priority order.
* Narrow to one pool: `?queue=NAME&source_pool=triage_cat`.
* Re-importing is idempotent — it refreshes the automated evidence on existing
  tasks and never touches a human label. A partially reviewed queue resumes
  exactly where it stopped; completed items are never served again.

## Accounts

Reviewing requires signing in. Every page and every API call is behind the gate;
only `/login`, `/healthz`, `/static/*`, `/favicon.ico` and a valid invitation
link are reachable without a session. `/healthz` answers `{"ok": true}` and
nothing else to an anonymous caller — it used to return the absolute path of
the annotation database.

This exists for provenance, not secrecy. Every label carries an `annotator`
column that is the study's record of who judged what, and while the browser
could name itself, that column was a claim rather than a fact — the same
mismatch that once made *my annotations* come up empty while the queue counted
hundreds of labels. With accounts on, `annotator` is the signed-in account and
nothing else: the request body's `annotator` field is ignored on every write.

### Roles

| role | may |
|---|---|
| **member** | review, label, adjust crops, see their own annotations and their own delegated targets |
| **admin** | all of that, plus invite people, enable/disable/promote accounts, delegate work |
| **owner** | all of that; cannot be demoted, disabled or deleted by an admin |

The last active administrator cannot be demoted, disabled or deleted, and nobody
can remove their own access — locking everyone out is a support call, not a
feature.

### Accounts on the command line

```bash
run_dashboard.py useradd <name> --role owner     # prompts twice, no echo
run_dashboard.py passwd <name>
run_dashboard.py users
```

`seed-admin` creates an account from an *existing password hash* instead of a
password, which is how somebody who already has an account on another dashboard
is given the same login here without a plaintext password existing anywhere in
between:

```bash
run_dashboard.py seed-admin <your-name> --role owner \
    --from-db <path-to-dog-project>/data/dashboard/accounts.db
```

Both dashboards store `scrypt$n=32768,p=1,r=8$<salt>$<digest>` — self-describing,
so the same password verifies here and the hash needs no upgrade. The hash is
copied once, at seed time; nothing is read from that repository at runtime and
nothing is ever written into it. **The two are not linked afterwards**: changing
the password on one dashboard does not change it on the other.

### Invitations

An admin creates an invitation on the members page and sends the link. The token
is shown **once** — only its SHA-256 is stored, so a copy of the accounts
database is not a set of working invitations. Redeeming one creates the account,
signs the person in, and burns the invitation. Invitations expire (48 hours by
default) and can be revoked.

The person redeeming picks their own username, because it is written into every
label they make and cannot be changed afterwards.

### Delegation

An admin can hand somebody a number to reach on one surface — *any review*,
*crop review*, *grid triage* or *frame boxes* — with an optional due date. The
reviewer sees their targets on their account page with progress against each.

Progress counts only labels written **after** the target was set, so raising a
target does not retroactively credit last month's work. One open target per
person per surface, enforced by a partial unique index rather than a
read-then-write check, because two admins submitting at the same moment is
exactly the hole such a check does not have. A delegation outlives the person
who set it; a delegation belonging to a deleted account goes with them, since a
target nobody can sign in to work on would read as unmet for ever.

### How the session works

A signed cookie, not a server-side table: `s1.<base64url(json)>.<base64url(hmac)>`.

* The signature covers the **encoded** payload, not a joined string of fields —
  otherwise a username containing the delimiter forges a role.
* Expiry is read out of the **signed** payload. `Max-Age` is a request the
  browser may ignore; a stored cookie replayed next year arrives looking fresh.
* Every session carries the account's `session_epoch`. Changing a password or
  disabling an account bumps it, invalidating every cookie already issued for
  that account without keeping a revocation list.
* `HttpOnly`, `SameSite=Lax`, and `Secure` whenever the request arrived over
  HTTPS. State-changing requests additionally carry a CSRF token derived from
  the session's own nonce — the second lock, and the one that survives a browser
  that gets `SameSite` wrong.
* `X-Forwarded-Proto` is read **only** when `CATDASH_TRUSTED_PROXY=1` says a
  proxy you control is in front. Believing it unconditionally lets a plaintext
  client decide whether its own cookie is marked `Secure`. `CATDASH_FORCE_HTTPS=1`
  marks it `Secure` regardless, sends HSTS, and redirects plaintext.
* `/login` and `/invite/<token>` are posted by people who do not have a session
  yet, so neither can carry the session-derived CSRF token. They carry a **gate
  token** instead: a random nonce in a short-lived `HttpOnly` cookie, its HMAC in
  a hidden field. A page on another site can make the browser post the form, but
  it can neither read the cookie nor compute the MAC. An `Origin` that is present
  and wrong — including `Origin: null` — is refused on top of that.

The signing key is `data/auth/session.key`, 32 random bytes at 0600, generated on
first use rather than shipped. `CATDASH_SECRET` overrides it;
`CATDASH_SESSION_HOURS` sets the session length (a week by default).

Accounts live in `data/auth/accounts.sqlite`, **not** in `labels.sqlite`:
password hashes have no business in a file that is copied to make backups and
slices and whose schema is an interface shared with the mining track. The
database and its `-wal`/`-shm` siblings are re-asserted to 0600 on every connect,
because this box's umask is 002 and sqlite recreates those files on each write.

Passwords are scrypt at 32 MiB with a per-row salt. A failed sign-in costs a full
derivation whether or not the username exists, so "does this account exist" is
not a stopwatch question, and repeated failures back off to a lock — counted
against the **address and the account as separate rows**. An address-only
counter is both too strict and too loose behind a reverse proxy, where
`remote_addr` is the proxy for every visitor: one stranger's six wrong passwords
locks out the class, and a spray across many accounts is attributed to none of
them.

### The password policy

Length first, character classes never — a rule demanding a capital and a digit
produces `Password1!` and a sticky note.

* **12 characters minimum**, 1024 maximum.
* The candidate is **reduced before any list is consulted**: trailing digits and
  punctuation come off, two leet tables are applied (`1` is both `l` and `i`, so
  `Adm1n1strator!` reduces to a dictionary word), and a word typed twice reduces
  to the word. `P@ssw0rd2026` is refused by way of `password`.
* Refused: a curated breach-list head; `/usr/share/dict/cracklib-small` where it
  exists; anything in `$CATDASH_PASSWORD_WORDLIST`, which is where a downloaded
  breach corpus goes; keyboard walks; character runs; all-digit passwords; fewer
  than six distinct characters; the username (compared with punctuation stripped
  from both, so `MonicaLasky2026` is caught for `monica.lasky`); and this site's
  own name.

Enforced in `accounts.check_password`, which is on **all three** paths that set a
password — `create_user`, `set_password` (the account page and `passwd`) and
`redeem_invite`. Posting straight at the endpoint meets the same rules the form
does. `static/pwmeter.js` mirrors them for live feedback and decides nothing; the
password is read from the field and never sent anywhere, because a "check this
password" endpoint puts every half-typed password into a request log.

There is **no self-service password reset**. An administrator resets one with
`run_dashboard.py passwd <name>`, which also signs that account out everywhere.
`run_dashboard.py audit-passwords` reports which accounts use a password the
policy now refuses, and whether any hash is behind current parameters.

`seed-admin --hash` bypasses the policy by design: it imports an existing hash,
and there is no password to check. Whatever that hash protects is whatever the
other dashboard's policy allowed.

### Serving it in public

It is served at its public host name (`<public-host>` below), through a
Cloudflare tunnel:

    <public-host>                       TLS terminates at Cloudflare's edge
      -> cloudflared                    street-cats-dashboard_tunnel.service
           ~/.cloudflared/street-cats-dashboard_config.yml
      -> http://127.0.0.1:8611          street-cats-dashboard.service

Two units, and both have to be enabled for the site to survive a reboot:

| unit | what it is |
|---|---|
| `street-cats-dashboard.service` | the app. Template: `deploy/street-cats-dashboard.service` in this repo, with this host's account and paths filled in on install |
| `street-cats-dashboard_tunnel.service` | cloudflared |

The app binds **127.0.0.1 only**. The tunnel is the way in; binding the
Tailscale address as well would leave it directly reachable by every device on
the tailnet, around whatever Access policy fronts the tunnel.

`app.run()` in `run_dashboard.py` is Werkzeug's **development** server: one
process, no request or slow-client limits, and its own documentation says not to
serve with it. Binding a non-loopback address is refused for that reason
(`CATDASH_DEV_SERVER_PUBLIC=1` overrides it). Loopback behind cloudflared is
within what it can do; the upgrade when it stops being is

    waitress-serve --listen 127.0.0.1:8611 --call catreview.app:create_app

The unit sets both flags:

    CATDASH_FORCE_HTTPS=1     Secure cookies, HSTS, http redirected with 308
    CATDASH_TRUSTED_PROXY=1   believe X-Forwarded-Proto/For from that proxy

`CATDASH_FORCE_HTTPS` is only safe because cloudflared does forward
`X-Forwarded-Proto: https` — verified on the live host, where `/login` sets its
gate cookie with `Secure`, which it can only do by reading that header. Without
that, the 308 would bounce every tunnelled request back through the tunnel in a
loop. Check it again after any change to the tunnel:

    curl -sI https://<public-host>/login | grep -i -E '^HTTP|set-cookie'

Cloudflare already 301s `http://` to `https://` at the edge. The app-level
redirect is the second lock — it covers anything reaching the origin without
going through the edge — and HSTS is what stops the first plaintext request
being made at all.

With `CATDASH_FORCE_HTTPS` set, `curl http://127.0.0.1:8611/healthz` from the
box gets a 308. That is the rule working. Add `-H 'X-Forwarded-Proto: https'`
to talk to the origin directly.

Every response carries `Content-Security-Policy` (`script-src 'self'`, no
`unsafe-inline` — which is why the four `onclick=""` handlers live in
`static/behaviors.js`), `X-Content-Type-Options`, `X-Frame-Options: DENY`,
`Referrer-Policy`, `Permissions-Policy` and the two `Cross-Origin-*` headers.
Nothing is loaded from a CDN, and there is no webfont; the policy has nothing to
allowlist.

`requirements.txt` pins what the app imports. `pip list --outdated -r` against it
is how you learn one of them has had a security release.

### The map

`/map` plots where the candidates were photographed, using echarts over
echarts' own `world.json`. Both are **vendored** into
`catreview/static/vendor/` and served from this origin: the policy is
`script-src 'self'` and this application loads nothing from a CDN. `world.json`
is fetched and handed to `registerMap` already parsed — given a *string*,
echarts' geoJSON reader falls back to `new Function` when `JSON.parse` is
missing, which would need `unsafe-eval` in the policy. An object never reaches
that branch.

Counts are **binned server-side**, never one mark per candidate: 22,000 marks
overlap into a smear at world zoom, and the question the page asks is where
cats are being found, not which doorway any one of them was in. The bin sizes
are a published set (5° down to 0.1°) and a request is clamped to the nearest,
so nothing can ask for a bin so small that every candidate becomes its own row.
No annotator name appears in the reply; the counts belong to the corpus, not to
a person, unless the caller asks for their own with `mine=1`.

Positions come from `tasks.lon` / `tasks.lat`, added in **schema 1.2** and
filled by:

    run_dashboard.py backfill-coords [--meta ga_meta.parquet]

`queue_<name>.parquet` is a work list and carries no coordinates, so the loader
cannot fill these and they are **not** part of the frozen queue contract. The
backfill joins on `image_id` — several candidates are cut from one frame and
share its position — and is idempotent, so re-run it after a new queue lands.
On the live corpus it placed 22,127 of 22,374 in about a second; the remaining
247 are simply left off the map and the page says so.

A database that has never been backfilled still works: every consumer treats a
NULL position as "not known", and `/map` draws an empty world.

#### The detector's cats

The candidates are what people review. The sweep answers a different question:
where did a detector find cats across every photo it swept. `/map` shows that
as a **layer** of its own, one per detector generation, and opens on the newest.

A store is a layer once this has run for it:

    CATSWEEP_STORE=<abs path>/data/sweep_v2 \
        <dashboard python> tools/catsweep/catmap.py build

It takes the cats (detector hits the cat gate passed, `gate-*.parquet` label
`cat`), joins them to `data/meta/ga_meta.parquet` on `image_id` for the
position and to `pts_country.parquet` for the country, and writes
`gate/map_cats.parquet` and `gate/map_cats.json` into the store.
`catreview/catmap.py` lists every store that has both and bins one on request:
`/api/map?layer=<store key>&bin=&bbox=`, the same reply shape as the candidates'
map plus a `layer` block, so the page draws both with one function. `catmap.py
remove` deletes the two files and the layer is gone: there is no other switch.
A 300,000-frame sample store is never offered.

On the page a layer is drawn in violet, not the green of a confirmed cat: the
two are different claims and nobody has checked the detector's. The queue and
"only mine" controls are disabled while a layer is shown, since neither applies,
and the by-country table has one column. Cats in a photo with no recorded
position (491 of gen 2's 76,012) stay in the file and are left off the map; the
panel counts them. A position on a coastline cell the country lookup leaves
empty takes the nearest named cell within 0.05°.

The page's script is served without a restart and the template is not, so
`map.js` keeps working against the old page: it reads the layer from the
`show` selector's own options and never requires the new table-head id.

### Datasets

`/datasets` has two parts: the label export, and the training sets of the two
models (next section).

The first is the page in front of `export.export_all`, the label export. It
answers the two questions you have before pressing the button and then presses
it for you:

* **What an export now would contain**, computed from the database rather than
  by dry-running one — the labels, the class mix, how the sequences split.
* **What the previous ones contained**, read from each export's own
  `export_report_<date>.json`. That file *is* the registry: it carries every
  count, path and parameter of the run that produced it, so nothing has to
  infer a dataset from the shape of a directory. A report outlives its
  products, so an export whose `crops_<date>/` was deleted to reclaim disk is
  still a row, marked `report only` — the report is then the only record that
  the export happened.

Two things are reported **before** the build that the report can only state
afterwards, as a number, once the artefact already exists and looks fine:

* **The detection layout will be empty** whenever no `frame_boxes` task has
  been reviewed. `yolo_<date>/` is built only from those labels, so it comes
  out as four empty directories beside a `dataset.yaml` that looks valid, and a
  trainer pointed at it reports a dataset error rather than the reason.
* **A drive holding source frames is missing.** A reviewer-corrected crop has
  to be re-cut from its frame, and the frames live on four external drives.
  With one unmounted, those re-cuts silently degrade to a link of the
  detector's original rectangle and are counted only as `n_recut_failed`.
  Reachability is rolled up per mount, because drives disappear, not grid
  cells.

The build runs as a **detached job**, not inside the request. `POST
/api/export` still exists and still runs inline — the CLI and the overview
button use it — but a real export here is roughly 15,400 symlinks and a hundred
crop re-cuts off four drives, and this site is served through a Cloudflare
tunnel whose origin timeout cuts that request off long before it finishes: the
browser gets an error for work that is still running and still writing.

### The training sets: detector and cat gate

The second panel of `/datasets` shows what the cat detector and the cat gate
were trained on, one column per model, newest first. It is read off the record
each build leaves (`catreview/datasets.py`, `model_sets`); the dashboard keeps
no list of its own, and **nothing on the page builds a set**. A set has had
four shapes so far, and each is found by its record:

| model | shape | record the page reads | built by |
|---|---|---|---|
| detector | tiles and whole frames, classes cat and dog | `data/detect/<name>/tiles_manifest.json` | `tools/catdet/build_catdet_tiles.py` (`facts`, `tests`, `plan`, `cut`, `pack-tests`) |
| detector | other-animals add-on to a tile set | `data/detect/<name>_animals/<name>/animals_manifest.json` | `tools/catdet/build_catdet_animals.py` |
| detector | whole frames at 1280, one class | `data/detect/catdet_vN/build_report.json` | `tools/catdet/build_catdet.py` |
| gate | pack of crops, kept outside the repository | `data/gate/<name>.pack.json` | `tools/catgate/build_gate2.py` (`facts`, `tests`, `rows`, `cut`, `pack`, `local`) |
| gate | crops of the first dog detector's boxes | `data/gate/catbin_vN/build_report.json` | `tools/catgate/build_catgate.py` |

The newest sets are the ones the last training used: `catdet_tiles_v2` with its
other-animals add-on for the detector (`catdet_v2_20261212`), and the pack
`catgate2_20261214` for the second cat gate. Each card gives the set's counts,
its frozen tests, the runs trained on it, and the stages that built it.

* **A gate pack is large and lives wherever `pack --out` pointed**, so the
  repository holds only its record. Write one with the builder's own last step:

      tools/catgate/build_gate2.py local --stage STAGE --pack PACK_DIR \
          --out data/gate/<name>.pack.json

  The page reads `pack` and `tests` from it. Two keys may be added by hand:
  `pack.created` (the day the pack was built; `built` is the day the record was
  written) and `trained` (`what`, `in_use`, `note`): a sentence on what was
  trained on the pack, shown as it is, for a run that is not under
  `models/runs/`.
* **Which run was trained on a set** is read from the runs: a run's
  `SOURCE.json` (`trained_on` opens with the set's name), a
  `<run>.catdet_build_report.json` or `<run>.catbin_build_report.json` filed
  beside a run (its `build_id`), and a cross-validation's `folds.json`
  (`pool.dataset_build_id`). **Which sweep a run served** is read from each
  full sweep store's `catsweep.json`.
* A frozen-test file is megabytes of items, so its counts are kept against the
  file's modification time; the page polls and does not parse it again.
* A directory whose name starts with a dot is a build in progress and is not
  listed.

The **Training tab is gone** (2026-12-27). Models are trained on rented
machines with the kits in `tools/catdet/cloud/` and `tools/catgate/cloud/`,
not started from this dashboard, so `/training`, every `/api/train/...` route
and the `train` job lane were removed, and with them the **Build vN** button
(`/api/datasets/build-version`): it built `catdet_vN` + `catbin_vN`, the first
generation's shape, which the last training did not use. That builder,
`tools/catdet/build_version.py`, and the two local trainers
(`train_catdet.py --run`, `train_catgate_dino.py`) are still command-line
programs. The models a sweep ran with, their scores and a demo of each are on
the Models page.

The older reviewed-crop tile set (`run_dashboard.py build-detect`,
`catreview/detect_build.py`, `data/detect/human_<date>/`) is still a CLI and
is not on the page.

#### How the export job is launched

The export is a separate program started under this dashboard's own
interpreter. It is handed to the **systemd user manager** as a transient
service rather than started as a child of this process. Two reasons:

* It does not inherit this unit's mount namespace. The service runs with
  `ProtectHome=read-only` and `PrivateTmp=yes`. `systemd-run --scope` would
  **not** have helped — a scope registers a process this one forked, so the
  sandbox follows it. A transient service escapes it, because the user manager
  is the one that forks it.
* It lands in `/user.slice/…/app.slice/`, while this dashboard is in
  `/system.slice/street-cats-dashboard.service`. Different branches, so the
  unit's `KillMode=control-group` cannot reach it and `systemctl restart
  street-cats-dashboard` does not kill an export half-way.

`XDG_RUNTIME_DIR` is not set for a System service with `User=`, so the job
runner supplies it from the uid; without one, `systemd-run --user` cannot find
the user bus. If the user manager cannot be reached the job still starts, as a
plain orphaned process group, and both the record and the page say
`not detached` — that is a real difference an operator needs before restarting
the service, so it is reported rather than papered over.

There is **one job per lane**, and one lane, `export`. A second job is refused
rather than queued: there is one export directory, and a queue implies
something will come along later to run the next item. The lane is claimed
under an exclusive `flock`, not a check-then-act, so two admins — or one
double-click that beats the button's disabled flag — cannot both start one.

Liveness is **three facts, never a pid**: the boot id, the pid, and that pid's
own start time out of `/proc/<pid>/stat`. A pid alone is a lie after a reboot
or after the number is reused. When the job is a systemd unit the user manager
is asked as well, and it is authoritative.

A job may print `PROGRESS <done> <total> <what>` on a line of its own and the
page draws a bar from it. Deliberately a convention, not an interface: a tool
that never prints one simply cannot be drawn as a bar, and nothing else
changes.

Everything about a job is on disk under `data/jobs/<id>/` — the record, the
log, the exit status — so the dashboard learns what is happening by reading
rather than by remembering, and restarting it costs nothing. The same records
are readable from the command line, which matters when the dashboard is the
thing that is wrong:

    run_dashboard.py jobs                 # what has run, and who holds the lane
    run_dashboard.py jobs --log  <id>     # the whole log
    run_dashboard.py jobs --cancel <id>   # signal the process group, then the unit
    run_dashboard.py jobs --forget <id>   # drop a finished job's record

### Sweep

`/sweep` monitors the gen-1 cat detector sweep (`tools/catsweep/`, see its
README). It is the cats copy of the dog dashboard's "Model sweeps" panel. It
only reads: the sweep is started from a terminal with `catsweep.py run` and
stopped with Ctrl+C. The page shows the three commands with copy buttons.

* **Before any run** the page draws from the frozen worklist in
  `data/sweep/worklist/gen=0001/_dirs.json`. That gives the total, the folders
  and shards, and the frame counts per drive and per region, which are the
  same denominators the sweep publishes once it starts. A repo where
  `catsweep.py init` has not run shows "not set up" and the init command.
* **While it runs** the page reads `data/sweep/status.json`, rewritten every
  5 s. It shows Complete, Processed, ETA, frames with a cat, img/s now (with a
  sparkline) and img/s sustained. Below those are a bar per drive and per
  region, errors, GPU, and a strip of the newest detector hits.
  * A status younger than 120 s that says `running` counts as live only if a
    `catsweep.py run` process exists. If none does, the pill reads "status says
    running, no process".
  * A stopped sweep keeps its totals and drops its rates, ETA and GPU.
* **Detector hits are counted at the detector's count threshold**
  (`catsweep.json`, 0.4727), never at the 0.05 floor every box is stored at.
  A hit is not a cat yet: on the open stream the detector also fires on dogs
  and livestock. In the 2,000-frame trial, the cat gate kept 13 of 87 hit
  boxes. The page says "detector hits" everywhere for that reason.
  * The frames count comes from each img part's `max_conf` column, and the
    boxes count from each det part's `conf`.
  * Both are read incrementally and cached by file mtime, with at most 1.5 s of
    reading per request. A cold cache therefore fills over a few polls, and
    the card says "counting (k of n files)" until it has.
* **The live strip** shows a random 24 of the threshold-passing boxes in the
  40 newest det parts. A tile asks for its crop by a key the server issued
  (`/api/sweep/crop?key=`). The frame path is the server's own and must still
  pass `path_allowed`. No store path or drive root is ever sent to the
  browser.
* **Cat gate stage:** the second tab, written by
  `tools/catsweep/catgate_sweep.py`. It reads `data/sweep/gate/plan.json`, the
  `gate-*.parquet` shards and `progress.json`.
  * The counts come from the shards, cached by mtime: boxes judged, cat frames
    (distinct image IDs), cat boxes and errors.
  * "Running" means the progress file says `running` and was written in the
    last 30 s.
  * Until the gate is planned the tab says so. A plan made with `--partial`
    while the sweep was still going is flagged as such.

A second detector generation sweeps into a store of its own, `data/sweep_<name>/`
(`tools/catsweep/catsweep_trial.py`). The tab lists every such store that has a
`catsweep.json` as a button (Gen 1, Gen 2, ...), opens on the one a sweep is
writing, and takes `?store=<name>` on the page and on both API routes; a name
the server does not know falls back to that default.

The counts come from reading every shard of a store once and remembering each
by its modification time. They are also kept across a restart, one file per
store under `sweep_counts/` in the asset cache, written once a scan has caught
up (and at most every five minutes while a sweep is still writing). After a
restart a finished store answers on the first request instead of over several
polls. An entry is used only while its shard is still there, unchanged, and the
count threshold is the same; deleting the folder costs one slow first load and
nothing else.

`/sweep`, `/api/sweep/overview`, `/api/sweep/recent` and `/api/sweep/crop` are
staff-only, and the nav link appears only for staff. A new route needs a
service restart to go live (see Deploying a change); the static files do not.

#### Sweep sample

`/sweep/sample` draws a random handful of a store's boxes to check by eye.
The sweep keeps its boxes in thousands of shard parts and the gate keeps its
verdicts apart from them, so the page reads an index instead. A store is
offered once this has run for it (about a minute):

    CATSWEEP_STORE=<abs path>/data/sweep_v2 \
        <dashboard python> tools/catsweep/catsample.py build

It writes `sample/boxes.arrow` (one row per distinct box: the box, the
detector's score, the gate's score and verdict, the country) and
`sample/boxes.json` into the store. `catreview/sweepsample.py` maps the
`.arrow` file into memory rather than loading it. `catsample.py remove`
deletes both; a 300,000-frame sample store is never offered. Rebuild after the
sweep or the gate has written more: the page says when the store was written to
after its index.

The filters, all in the address bar so a link shows the same handful:

* **detector generation** (`store`), one button per indexed store;
* **results from** (`kind`): the cat gate's cats, its not-cats, both, every box
  the detector stored, or the boxes the gate never saw (those under its floor);
* **detector score** and **gate score** ranges (`det_lo`, `det_hi`, `gate_lo`,
  `gate_hi`); a gate range leaves out boxes the gate never judged;
* **country** (`country`, an ISO3 code or `none`), listed with counts under the
  other filters;
* **sort** (`sort`): random, or by either score in either direction. Sorting
  orders the boxes drawn. It does not pick the top of the whole store: for the
  extremes, narrow the score range;
* **show** (`n`): 24, 48, 96 or 192; and `seed`, which "New sample" changes.

`/api/sweep/sample` answers all of it in one reply. A picture is asked for by
store, row of the index and the index's stamp (`/api/sweep/sample/crop`,
`view=context` for the frame with the box outlined); the row is looked up on
the server, the path must pass `path_allowed`, and a row from an index that has
since been rebuilt is refused (410). No path, drive or cell is sent to the
browser. The page and both routes are staff-only.

#### Models

`/models` (staff-only) shows the two models each sweep ran with: the detector
and the cat gate. Nothing is chosen on this page. A generation is a sweep
store, and its models are the ones its `catsweep.json` names, so the page
follows whatever the sweeps actually used. The newest generation opens first;
`?gen=` opens another.

Each model has a card with its file, size, checksum, the settings the sweep ran
it at and what the sweep found. Test scores are shown when a report for exactly
those weights is on disk: for a detector, `models/runs/*/frozen_tests/*.json`
matched by the weights' SHA-256; for the gate, its arm in the cross-validation
`summary.json`.

**Download.** `/api/models/download?gen=&slot=detector|gate`. The detector is
its `.pt` file as it is. The gate is a `.tar`, built as it is sent, of
`trainable.pt`, `config.json`, `summary.json`, `parity.json` and a short
README; it does not include the DINOv3 backbone, which the README names. A
model is asked for by generation and slot, never by path, and the file a store
names must resolve inside `models/` (a symlink that leaves it is refused).

**Demo.** Drop a picture on a card (JPEG, PNG or WebP, up to 25 MB). The
detector's demo draws its boxes, with a control for the lowest score to show.
The gate's demo runs that generation's detector first, sends the boxes at or
above the store's `count_conf` to the gate (at most 24), and shows the crop the
gate saw of each with its score. When the detector finds nothing to send, the
gate scores the whole picture and the page says so.

A demo is `tools/catdemo/catdemo.py`, started under the model's own interpreter
(`sweep_python` from the store's `catsweep_local.json`, `dino_python` from
`data/gate/catgate_cv_local.json`) for one picture and gone when it has
answered. Nothing stays loaded. The rules it runs under:

* one demo at a time; a second is refused (409) until the first has finished;
* it uses the GPU only when the card has the stage's allowance plus 4,000 MiB
  free at that moment (allowance: detector 2,400 MiB, gate 3,800 MiB; measured
  peaks 1,018 and 3,068), and the process is capped at that allowance, so a
  demo that needs more fails by itself rather than crowding another job;
* otherwise, and whenever a GPU run fails, it runs on the CPU. Set
  `CATDASH_DEMO_DEVICE=cpu` in the service's environment to keep every demo
  off the GPU;
* a stage is stopped after 240 s;
* the uploaded picture lives in a temporary folder for the length of the run;
  the last six results are kept in memory, pictures included, and are gone on
  restart.

Measured on an 8,000 x 4,000 panorama: detector about 13 s on the GPU and 23 s
on the CPU; gate demo (detector, then gate) about 33 s on the GPU and about a
minute on the CPU. Most of that is starting Python and loading the model.

The demo runs the `.pt` weights where the sweep ran a TensorRT engine built
from them, and on the CPU the gate runs in full precision, so a score can
differ from the sweep's in the second decimal.

### Backups

    run_dashboard.py backup [--out DIR]

sqlite3's backup API, not `cp`: copying a WAL-mode file while the server writes
gives you a file whose `-wal` you did not take. Each copy is opened afterwards
and asked for `PRAGMA integrity_check` and a row count, and the command exits
non-zero if either is wrong — a copy nobody has read back is a belief, not a
backup. The directory is 0700, `accounts.sqlite` inside it 0600.

It writes to the same disk as the original, which protects against a mistake and
not against the machine. Schedule it and get a copy off this host.

### What a role may not do

The tiers above are boundaries, and each is enforced on the server rather than
by leaving the control off the page.

* **An administrator cannot become the owner, or make anybody else one.**
  Promotion is refused unless the actor is already the owner, and the same rule
  covers minting an invitation: an admin who could issue an owner invite and
  redeem it themselves is an owner with extra steps.
* **The last administrator cannot be demoted, disabled or deleted**, and the
  count that guards it is taken inside the same `BEGIN IMMEDIATE` transaction as
  the write. Read it first and write after and two simultaneous demotions each
  see a second admin that the other is removing.
* **An annotation belongs to whoever made it** — to write as well as to
  withdraw. Withdrawal was reachable by candidate id alone; so, for longer, was
  the *write*, because `put_label` is an `ON CONFLICT DO UPDATE` whose SET list
  includes `annotator`. Overwrite first and the row was yours to delete, which
  walked straight past the withdrawal guard. Both now refuse unless the caller
  is its author or an administrator.
* **A reviewer is not told who else judged a candidate.** `/api/labels?annotator=all`,
  the `existing_label` on `/api/task/<id>`, the per-annotator throughput in
  `/api/analytics`, and the wording of every ownership refusal are staff views:
  showing one reviewer another's verdict is a roster disclosure and a way to
  contaminate the agreement the paper reports.
* **Operations are staff-only.** `/api/export` writes the whole corpus to disk;
  `/api/reload` prunes task rows and takes labels out of every view that joins
  them; `/api/config` and `/api/image_roots` are the server's filesystem layout.
  All four were reachable by any member.
* **A lease and an undo belong to the reviewer holding them.** `skip()` dropped
  whoever's lease was on a candidate, which puts two reviewers on one picture;
  `undo_last` deleted whatever row now sits there, including an administrator's
  adjudication.
* **One account cannot write without limit.** A token bucket per account, 600
  rows a minute sustained (`CATDASH_WRITE_PER_MIN`), far above a reviewer
  sweeping 48 crops at a keystroke and far below what a script wants.
* **The reviewer's identity comes from the session, never the request body.**
  Every write took `annotator` from the JSON it was handed, so a member could
  file work under somebody else's name — including a name reserved for the
  automated screen. Signed in, the body's value is ignored.
* **Signing out revokes the token, not just the cookie.** It bumps
  `session_epoch`, so a cookie copied before the sign-out is dead too.
* **Sign-in itself carries a CSRF token**, so another site cannot silently sign
  a visitor into an account it controls and then watch what they label.
* Free-text that people type — a delegation note, a username — is escaped
  before it reaches the page. It was being written through `innerHTML`.

A 67-agent security review of the gate produced 10 confirmed findings, all of
them the list above; each was reproduced as an attack, fixed, and re-run to
confirm the refusal, and each now has a check in the selftest.

## The overview page

<http://127.0.0.1:8611/> reads one `/api/analytics` call and plots it. The hot
review path is untouched by this: it keeps its own two cheap counters and never
runs these aggregates.

* **Labels recorded** — the headline figure, a progress meter against the whole
  task pool, and a per-annotator breakdown.
* **Still to judge** and the crop/frame task split; sequences touched, which is
  the key the train/val split partitions on.
* **Decision pace** — median and 90th percentile time from the crop appearing
  to a key being pressed, with a sparkline of the last 60 crop decisions.
* **Class mix** — a stacked share bar over the whole label vocabulary. A class
  nobody has assigned still appears in the legend, at zero.
* **Throughput** — labels per hour while the whole campaign fits inside three
  days, per calendar day after that; the server picks the bucket.
* **Queues** — a table with a progress meter per row and direct links into
  crop or frame review for that queue.
* **Human vs automated** — the agreement contingency table as a heatmap, with
  the agreement diagonal outlined. Counts only, and marked ADVISORY.

Every chart is hand-built SVG with a hover tooltip, a keyboard-focusable mark
per value and a **table** toggle that shows the same numbers as text — nothing
is reachable only by hovering, and nothing is encoded by colour alone. The
queue selector at the top scopes the whole page.

The five class colours are a fixed taxonomy, assigned once and never reused for
anything else; amber is the instrument's own colour (focus, active state, the
ADVISORY channel, progress, throughput, the heatmap ramp) and is never a class.
The set was validated as a categorical palette against the panel surface:
worst adjacent CVD ΔE 10.8, worst adjacent normal-vision ΔE 19.1, every slot
above 3:1 contrast.

### The surfaces

The theme is a measured elevation ladder rather than a set of dark greys. Each
plane is a fixed step in OKLab lightness, which is the space where a plane
change is actually visible on a dark screen — WCAG ratios compress to nothing
down here and will happily call two distinguishable planes identical.

| token | hex | okL | what sits on it |
|---|---|---|---|
| `--well` | `#05070a` | .127 | image wells only — the photograph stays the darkest thing on screen |
| `--ground` | `#151a20` | .215 | the page |
| `--panel` | `#20252c` | .263 | cards, chart surfaces |
| `--raised` | `#2d323a` | .316 | controls sitting on a panel |
| `--raised-2` | `#373d46` | .358 | a control under the pointer |

Edges are three tokens with three jobs, because one hairline cannot both stay
out of the way inside a panel and draw the outline of one: `--line-soft`
(1.5:1, rules inside a panel and the chart grid), `--line` (2.3:1, the outline
of a card, a well, a tile) and `--line-2` (3.3:1, control edges, emphasis,
chart axes). Every raised plane also carries a 1px inner top highlight, which
is what makes a dark surface read as lit rather than merely lighter.

Ink is `--ink` / `--ink-2` / `--ink-3` at 10.5 / 6.7 / 4.8:1 against the
lightest surface any of them lands on, so the smallest label on the busiest
control still clears AA. A class hue is a **mark**, not type: it wears the
swatch, the border and the keycap edge-light, while the words beside it are
set in ink. The one exception is the session count inside a decision keycap,
which is 19px/700 — large text, where 3:1 applies and every hue clears it.

## Reviewing

**Crop tasks** (`crop_label`) are entirely keyboard-driven:

| key | action |
|---|---|
| `c` / `1` | cat |
| `d` / `2` | dog |
| `o` / `3` | other_animal |
| `n` / `4` | not_animal |
| `u` / `5` | unsure |
| `f` | cycle crop → context → full frame |
| `a` | adjust the crop rectangle (so does clicking the picture) |
| `s` | skip (writes nothing) |
| `z` | undo the last label |
| `?` | key help |

The five verdict keys are drawn as a fixed row of keycaps under the image.
Each cap is edge-lit in its class colour and its fill is that class's share of
the decisions made **in this session**, so the running distribution is visible
without looking away from the picture. Nothing is ever pre-selected.

The *context* view is a native-resolution window around the detection with the
box outlined — an 88 px crop is usually unjudgeable on its own. *native res ↗*
opens the untouched source frame in a new tab. The crop view scales the image
to fill the pane; the corner readout states the true served size and the
magnification, so a 6× view is never mistaken for detail that is there.

### Adjusting the crop

**Clicking the picture** opens an editor over the image for correcting the
detector's rectangle — the case where the box clips the animal, or frames the
wrong thing, and the choice would otherwise be between `unsure` and a bad
training crop. `a` and the *adjust from* buttons do the same thing.

A click opens on **whichever view is on screen**: looking at the crop when you
decide the crop is wrong puts you on the crop, and the same click on the full
frame starts you on the full frame. That is the same rule `a` follows, and the
lit *adjust from* button always names the surface being edited. The image
carries a crosshair cursor to say it is a control rather than a picture.

| | |
|---|---|
| `f` | switch what you are adjusting on — crop / context / full frame |
| drag | move the rectangle, or pull one of the eight handles to resize |
| drag outside | draw a replacement rectangle |
| arrows | nudge one source pixel; `Shift` resizes instead, `Alt` moves ten |
| `[` `]` | tighten or widen the field of view when the animal is off-window |
| `r` | back to the detector's rectangle |
| `Enter` | use this crop |
| `Esc` | discard the change |

#### What you adjust on

Three surfaces, because the two jobs are different. `f` cycles them, and the
**adjust from** control in the editor's toolbar selects one directly.

| surface | what it shows | when |
|---|---|---|
| **crop** | the crop exactly as you were judging it, with its own 8% padding | trimming an edge off a rectangle that is nearly right — one screen pixel is one source pixel |
| **context** | a native-resolution window around the detection (±3× the box) | the default: enough surroundings to see what the crop cut off |
| **full frame** | the entire image, downscaled for browsing | the animal is somewhere else entirely, or the detector fired on the wrong thing |

The rectangle carries across unchanged when you switch — it is always held in
**source-frame pixels**, so the surface only changes what you are looking at,
never what is stored. The corner readout names the surface and states its
precision (`1 screen px ≈ 4.6 source px` on a downscaled panorama, `native
resolution` on the crop), because an editor that looks more exact than it is
invites a correction finer than the pixels underneath it can carry. Whichever
surface you last used is remembered.

Where each surface sits in the frame comes from `/api/crop_window`, which is
the same arithmetic `imaging.Renderer` cuts with, so the picture and the
handles cannot drift apart. The detector's original rectangle stays on screen
as a dashed outline throughout.

A correction is only recorded if the rectangle actually changed; accepting it
unmodified writes nothing. The rectangle is saved **with the label** as
`labels.crop_box` — JSON `{x1,y1,x2,y2}` in source-frame pixels, the same
coordinate space as `frame_boxes` — and the crop view immediately re-renders
from it. It is a human annotation and is never derived from, or influenced by,
the advisory panel.

**Frame tasks** (`frame_boxes`) are the exhaustive-annotation mode for the
recall calibration set. Drag to draw a box, then `1` cat / `2` dog /
`3` other_animal / `4` unsure; `Del` removes the selected box, `z` undoes the
last, `Tab` cycles, `Enter` submits, mouse-wheel and `+`/`-`/arrows zoom and
pan. Pressing **`x`** records the explicit *"no animals in this frame"*
confirmation — a real and informative observation here, stored as `not_animal`
with an empty `boxes` array.

Agreement is computed over candidates the model actually scored. A candidate
with no `llm_verdict` is not a disagreement — there is no second opinion to
disagree with — so those are excluded from the percentage and reported
separately as **not scored**, which keeps the model's coverage of the queue
visible instead of quietly deflating the headline figure.

The sidebar shows `siglip_cat`, `siglip_top1`, `llm_verdict` and the rest of
the machine evidence under an **ADVISORY** heading. It is never used to
pre-select a control or pre-fill a label: the study reports human-versus-
automated agreement, so the human verdict has to be produced independently.
`annotator` and `labeled_at` are recorded on every row.

Panoramic frames (up to 11000×5500 equirectangular) are always browsed
downscaled — 2400 px longest side for panos, 1600 px otherwise, cached as JPEG
under `dashboard/cache/`. Full resolution is served only for an
explicit `?full=1` request.

## Grid triage

<http://127.0.0.1:8611/grid> is the bulk mode for `crop_label`. Single-candidate
review is the right tool for a judgement call and the wrong one for sixteen
thousand candidates, most of which are obviously not animals. The page puts a
contact sheet of sixty crops on screen; a selection is swept out with the mouse
or the arrow keys and written with one key.

| | |
|---|---|
| click | select just that tile (click it again to deselect) |
| drag | a marquee across the sheet; the drag may start on a tile |
| `Shift`-click | select the run from the last tile to this one |
| `Ctrl`-click | add or remove one tile |
| arrows | move the cursor; hold `Shift` to extend the selection |
| `Space` | add or remove the tile under the cursor |
| `a` | select the whole sheet · `Esc` clears |
| `c` `d` `o` `n` `u` | label the selection (`1`&ndash;`5` do the same) |
| `s` | defer the selection — writes no label |
| `z` | withdraw every label the last sweep wrote |
| `Enter` | open the tile under the cursor |
| `[` `]` | smaller or larger tiles |

With nothing selected, a label key applies to the tile under the cursor, so the
sheet can also be worked one tile at a time from the keyboard.

Three properties of this mode are deliberate and are enforced on the server,
not in the browser:

* **No automated evidence appears anywhere on the page.** A confidence number
  beside every tile turns "select the low ones, press `n`" into the machine's
  verdict with a human signature on it, and the study's headline result is how
  far the human and the machine agree. The evidence is one keystroke away in
  the tile view.
* **Every label in a sweep is its own transaction and its own fsynced journal
  line**, exactly as a single decision is. A forty-tile sweep is forty durable
  writes; one that fails part way through keeps everything already accepted and
  names the rows that did not land. Nothing is batched in memory.
* **Every swept label is stamped `view_used='grid'`** with the batch size in
  its note, and carries no `duration_ms` — the time a sweep took is not the
  time any one of its candidates was considered for. The overview page reports
  the split, and the analysis can hold swept labels apart from considered ones.

`Enter` opens a tile at full review size, cycling crop → context → full frame.
A decision made there goes through the ordinary single-label path with the view
used and how long it took, and does not join the sweep.

Grid triage leases the whole page rather than just its first row, so two
reviewers on the same queue do not collide. Closing the tab hands those leases
straight back; otherwise they expire after four minutes.

The lease is taken **inside the same transaction as the select**. Selecting and
then leasing in two statements is a race: reviewers who ask at the same moment
all read the same unleased rows and are all handed them. Measured with six
concurrent reviewers over 810 candidates, that was 272 of 280 candidates going
to more than one person; with the claim atomic it is zero.

### Deploying a change

Editing the source of a running dashboard does **not** update it. A long-lived
CPython process holds its modules and its Jinja templates from start-up, while
`/static/*` is read from disk on every request — so an edit leaves the browser
running new CSS and new JavaScript against old markup and old routes. That is
not a half-measure to work around; it is why the deployment step is a restart.

`debug=False, use_reloader=False` is deliberate: Werkzeug's reloader restarts
the process on every file save, and this one holds live human annotation.

To make the intermediate state legible rather than mysterious, every page
script begins by naming the elements it needs (`CR.requires([...])` in
`static/common.js`). When they are missing it renders a red panel saying the
server is probably running an older build than the static files it is serving,
instead of dying on the first null and leaving a page with no data and no
images — which is exactly what happened once, and took a browser console to
diagnose.

## When it cannot reach the server

A dashboard showing nothing has to say **why** it is showing nothing. It used
to have no way to: a failed load raised a toast that faded after five seconds
and left an em dash in every field — and an em dash is how this app writes
"nothing recorded", so a dropped request was indistinguishable from an empty
project, and stayed that way until somebody reloaded the page by hand. That is
what "the dashboard cannot get any data" looked like from the outside while
the server log showed nothing but `200`.

Three things were wrong, and all three are fixed:

* **Answers about the review were cacheable.** Nothing set a cache policy on
  `/api/*`, so browsers applied their own heuristic and kept the JSON. Measured
  here: a browser answered `/api/analytics` with **`200` from its own cache
  while the server was stopped**. Every response except `/static/` and `/img/`
  is now `no-store`; pictures stay cacheable, because a picture is keyed by
  candidate and box and cannot go stale.
* **A `200` that was not JSON was read as no data.** `CR.api` parsed the body
  in a `try` and swallowed the failure, returning `null` — so a truncated reply
  from a dropped connection rendered as an empty project rather than an error.
  An unreadable body is now a failure, and a retried one.
* **A failure was not visible and did not recover.** Reads (`GET`/`HEAD`) are
  retried three times at 250/700/1600 ms, so a redeploy or a moment of bad
  network is ridden out invisibly. Writes are **never** retried — a repeated
  `POST /api/label` is a second opinion nobody gave. Past that, every data page
  raises a banner that **stays** until a load succeeds, saying what failed and
  offering *Try again now*, and the page retries itself on a 3/8/20/45 s
  backoff, when the network comes back (`online`) and when the tab is looked at
  again (`visibilitychange`). A load asked for while one is already running is
  **queued, not dropped** — the caller is usually a person who has already
  moved the state, so dropping it leaves the previous answer on screen under
  the new label. And a *top-up* that fails raises the same banner: without
  that, the buffer drained into an empty well whose copy reads "every task in
  this queue has a human label", which is a claim about the data made because
  the server could not be reached. Topping up never reloads the queue while
  there is still work in the buffer, so it cannot throw a reviewer onto a
  different candidate mid-decision.

So a page left open through a server restart heals on its own, and a page that
genuinely cannot reach the server says so instead of looking empty.

## Persistence and durability

`data/labels/labels.sqlite`, schema version **1.1** recorded in the
`schema_meta` table. A 1.0 file is upgraded **in place** on first start —
`db.MIGRATIONS` adds `crop_box` to `labels` and `label_events` and nothing
else moves; existing annotation is untouched and re-opening is a no-op. A
version this build has no upgrade path to is still a hard stop.

WAL journal with `synchronous=FULL`, one transaction per label, so every
accepted label is fsynced before the browser is told it was saved. Every write
is *also* appended to `data/labels/label_journal.jsonl`
and fsynced, so annotation survives even a damaged database file:

```bash
run_dashboard.py recover-journal
```

replays the journal into `labels`. `label_events` keeps an append-only trail of
every submit, relabel and undo.

`replay_journal` treats a journal line as authoritative unless the row already
in the database is *strictly* newer. `labeled_at` has one-second resolution, so
a relabel made in the same second as the label it replaced compared equal and
used to be discarded on replay, silently reinstating the superseded verdict.
The journal is append-ordered, so on a tie the later line wins.

A **withdrawal** is a journal entry too, and replaying it as an insert used to
abort the whole recovery on the first one in the file — which is precisely the
moment the recovery path is needed. It now deletes, as it should; treating it
as anything else would resurrect labels a human had deliberately taken back.
Truncated or partial lines are counted and stepped over rather than fatal.

After the journal has been applied, replay makes one **reconciliation pass over
`label_events`**. A row can also be removed by something that writes only to
the audit trail — the duplicate-encounter cleanup in this project does exactly
that — and a journal-only replay would restore it. Where the last recorded
event for a candidate is a withdrawal, the candidate ends the replay without a
label. Ordering comes from the autoincrementing `event_id`, not `labeled_at`,
because that cleanup stamped its events with the timestamp of the label it was
removing. The pass is skipped when there is no usable audit trail, so recovery
from a journal alone still works.

`recover-journal` reports `applied`, `skipped`, `deleted`, `unknown_action` and
`reconciled_deletes`.

Human labels live in `labels`; the automated evidence lives in `tasks` and is
copied straight from the queue. They are never merged.

## Export

```bash
python dashboard/run_dashboard.py export --val-frac 0.2
```

(or the **run export** button on the overview page). Optional:
`--date YYYYMMDD` (default today UTC), `--queue NAME`, `--out-dir`,
`--copy-images` (default is to symlink frames and crops rather than duplicate
gigabytes on the data drive).

Products:

1. `data/labels/verified_<YYYYMMDD>.parquet` — the interface-contract
   table: `cand_id, image_id, det_idx, seq, label, annotator, labeled_at,
   label_source, boxes` plus `split`, `split_key`, `task_type`, `queue_name`
   and `crop_box`. **Human labels only**; `label_source` is always `human`.
   `crop_box` rides alongside the frozen contract columns the way
   `split`/`task_type` already do — it is null wherever the reviewer accepted
   the detector's rectangle, which is the normal case, and a consumer that
   predates it can ignore the column.
2. `data/labels/automated_<YYYYMMDD>.parquet` — the machine evidence
   (`siglip_*`, `llm_*`, `priority`, `source_pool`), a separate file joinable
   on `cand_id`. Kept apart on purpose so the agreement analysis has two
   independent sources.
3. `.../exports/yolo_<YYYYMMDD>/` — `images/{train,val}`, `labels/{train,val}`,
   `dataset.yaml` (`nc: 3`, names `cat, dog, other_animal`). Frames confirmed
   empty become zero-byte label files, i.e. explicit negatives. `unsure` boxes
   are excluded from the label files and counted in the report.

   A frame whose whole-frame verdict is **`unsure` is left out of this layout
   entirely** (`n_unsure_frames_excluded`). In a detection layout a zero-byte
   label file is a positive assertion that the image contains no animals, so
   writing an `unsure` frame at all would fabricate a negative — in the very
   set the recall calibration is measured against. `unsure` crops are parked
   outside train/val for the same reason.
4. `.../exports/crops_<YYYYMMDD>/` — `train/<class>/`, `val/<class>/` plus
   `manifest.parquet`. `unsure` crops are parked in `unsure/` with
   `split='excluded'` so they cannot leak into training. A crop the reviewer
   re-framed is **re-cut from the source frame** rather than linked, with the
   same 8% padding the review UI framed it with, because the pre-cut crop file
   holds the rectangle that was rejected. The manifest gains `crop_box` (what
   the reviewer decided) and `crop_adjusted` (whether *this file* is that
   rectangle); they differ only when the source frame could not be read, and
   `export_report_*.json` reports `n_crop_adjusted_recut` and
   `n_recut_failed`.
5. `.../exports/split_assignment_<YYYYMMDD>.parquet` — `seq → split`.
6. `.../exports/export_report_<YYYYMMDD>.json` — counts and integrity checks.

### The split

The emitted column is **`split`** and it partitions on **`seq`**, never on
`image_id`. It is a deterministic function of the sequence id alone
(`blake2b("street_cats_mp/seq-split/v1|" + seq)`), so a sequence can never
straddle train and val, and re-exporting after more labelling keeps every
sequence on the side it already had. `split_key` is emitted as a literal
column holding the string `seq`, and `dataset.yaml` says so in a comment, so
the training track cannot re-split the data wrongly. `export_report_*.json`
reports `seq_straddles_split`, which must be 0.

## Selftest

```bash
python dashboard/run_dashboard.py --root /tmp/catdash_selftest \
    selftest --bind-port 8611
```

Builds a synthetic queue that matches the contract (including an 11000×5500
pano), then exercises import, priority ordering, all three image views, label
writes, vocabulary enforcement, resume, undo, journal crash-recovery, export
and split integrity. It writes only under the `--root` you give it.

## Dev roots (not real data)

Two throwaway roots live under `dashboard/` and hold only fixtures:

* `devdata/` — the synthetic queue built by `selftest` (its own
  `labels.sqlite`, unrelated to the real one).
* `realcheck/` — a 30-row slice materialised from Track 1's
  `cand_pool.parquet` / `oa_frame_tasks.parquet` for the real-data check
  below, written here deliberately so nothing lands in
  `data/candidates/`.

Both are safe to delete. Neither is ever read by `serve` unless you point
`--root` at them.

## Verification status (2026-09-06)

Run on the host in `mp14` (python 3.14.4, flask 3.1.3, pillow 12.2.0,
pyarrow 25.0.0).

**Verified against real data** — 18/18 checks, from a 30-row slice of Track 1's
`cand_pool.parquet` (405,331 rows) and `oa_frame_tasks.parquet` (682 rows),
with the real frame JPGs on the image drives:

* the queue loader accepts Track 1's real column set and dtypes
  (`det_idx` uint8, float32 box coords, int64 width/height);
* real frame JPGs resolve on the spinning drives (12 panoramic + 12
  perspective located; `frame_path_alt` used as fallback where present);
* crop, context and full-frame views render from a real 7680×3840 pano
  (0.3 s / 0.2 s / 0.3 s warm) and are served downscaled to 437×316,
  1400×1335 and 2400×1200 respectively;
* priority ordering, label writes, `frame_boxes` writes and the
  "no animals" confirmation on real frames;
* export over real Mapillary sequence ids — 8 sequences, 0 straddling
  the train/val split.

Two contract columns Track 1 has not emitted yet were filled in locally for
that check and are **not** real: `priority` (derived from their `seed_prio` /
`triage_cat_p` / `det_conf`) and `crop_path` (left null, which exercises the
cut-from-frame path). `siglip_*` and `llm_*` were null, which exercises the
advisory panel's null handling but not its populated rendering.

**Verified against synthetic data only** — 197/197 checks
(`run_dashboard.py selftest --bind-port 8611`): the 11000×5500 pano ceiling,
`?full=1` native-resolution serving, label-vocabulary and box-vocabulary
rejection, resume-without-re-serving, undo, journal crash-recovery, the YOLO
and crop export layouts and their negatives/`unsure` handling, populated
`siglip_*`/`llm_*` advisory rendering, and the live port bind on 8611 while
the dogs dashboard was listening on 8050.

The 20 checks added for schema 1.1 cover: `/api/crop_window` returning a window
inside the frame; a label carrying a corrected rectangle and storing it in
source pixels; rejection of an out-of-frame, degenerate or hand-typed-URL
rectangle; the corrected crop rendering and differing from the detector's cut;
the clean context view the editor draws on; the analytics feed the overview
plots; journal replay restoring a corrected crop; a 1.0 database migrating in
place with its existing labels intact and re-opening as a no-op; `crop_box` in
the verified parquet; and corrected crops leaving the export as real re-cut
files rather than links to the rectangle the reviewer rejected.

The 21 checks added for grid triage cover: the page serving and its thumbnail
urls; the whole page being leased rather than only its first row, and those
leases being handed back on close without touching another reviewer's; a sweep
writing every row it can and naming the ones it could not; a sweep costing one
journal line per row rather than one per sweep; the `view_used='grid'` stamp,
the batch size in the note and the absent per-candidate duration; a sweep being
withdrawn exactly by id; a selection being deferred in one call and then
withheld from the next page; the batch ceiling; and replay surviving a
withdrawal, never resurrecting one, and honouring a removal that only the audit
trail recorded.

A multi-angle defect hunt (seven independent finders, each finding verified by
three adversarial lenses) surfaced seven further defects, all reproduced by
hand before being fixed and now covered by the selftest:

* **SQLite connections leaked two file descriptors per request.** `conn()`
  caches per thread and the dev server is a thread per request, with nothing
  closing them; the live server sat at 439 open handles and climbed. Flask now
  closes the request's connection on teardown — flat at 10 across 150 requests.
* **A second export on the same date merged into the first**, putting the same
  frame in `images/train` *and* `images/val`. Each layout is now rebuilt from
  empty, and the report says whether it replaced anything.
* **`crop_adjusted` was recorded for crops that were never re-cut**, because
  `_cut_crop` returned early when the file existed and the caller ignored the
  result — so the manifest advertised the reviewer's rectangle while the file
  was a symlink to the one they rejected, and moving the rectangle changed
  nothing on re-export.
* **`undo` withdrew the wrong candidate after a relabel.** It ordered by a
  one-second timestamp with a rowid tiebreak, and a relabel is an ON CONFLICT
  UPDATE that keeps its original low rowid. It now follows `label_events`.
* **Image cache keys omitted the detection box**, so a queue reload that
  corrected a box served the old picture forever and the crop editor's handles
  drifted from the pixels under them.
* **Withdrawing a label left its lease**, hiding the candidate from other
  reviewers for four minutes; and the deferral count ignored the queue filter
  every count beside it applied.
* **Six request shapes returned a traceback** instead of a 400, and
  `busy_timeout` was set after the WAL conversion it needed to protect.
* **`z` in crop review could withdraw a frame annotation** made earlier in the
  session: `/api/undo` ignored the queue and task type it was given. Undo is
  now scoped to the page the reviewer is on.
* **The progress denominator jumped on the first keypress**, because the page's
  first request asked for stats across every task type and every request after
  it asked for one. `stats()` now takes the same scope as `counts()`.
* **"Still to judge" was broken down by labels written**, not tasks left, so
  the split under it never summed to the figure above it.
* **A blank annotator name meant "everybody"** on *my annotations*: with the
  name box empty, "only mine" listed every reviewer's labels and offered to
  withdraw them. An empty name now matches nobody; `all` still means all.
* **Frame boxes fell back to view pixels** when a queue omitted `width`/
  `height` — the annotation would have been wrong by the downscale factor and
  invisible until the YOLO export. The server now probes the header for frame
  tasks, and the client refuses to submit rather than guess. (Latent: all
  22,374 current tasks carry their dimensions.)
* **The agreement panel ignored the queue selector**, and its heatmap printed
  long class names on top of each other and outlined empty diagonal cells.
* Toasts all shared one fixed position, so a failure landed underneath the
  success it contradicted; an exhausted queue showed a broken-image icon; the
  keyboard help was clipped at 1024x768; and undo left the keycap counter
  standing.
* **The keyboard-reference modal did not swallow keys**, so reading the help
  screen wrote a label for every key it mentioned.
* **"Un-defer" cleared the deferrals server-side and nothing came back**: the
  client's own never-show-me-again set still filtered them out of every batch.
* **A frame marked `unsure` was exported as a confirmed negative** (above), and
  the agreement figure counted never-scored candidates as disagreements.
* **The throughput chart cut its window to `len(buckets) x 4`**, silently
  dropping most of the history whenever the work was bunched into a few busy
  hours; the window it covers is now stated by the server and printed under the
  chart.
* Both review pages claimed "every task has a human label" when the queue was
  merely leased or deferred; the chart **table** toggles stacked up a dead
  button on every re-render; and a relabel from *my annotations* wrote NULL
  over `view_used` instead of recording where the correction was made.

The hunt ran 118 agents and produced 37 candidate findings, of which 18
survived three-lens adversarial verification. Nineteen were refuted — several
of them because the fix had already landed while the verifiers were running.

The 15 checks added for accounts and delegation cover: the gate closing every
page and the API while leaving `/login`, `/healthz` and `/static` open; an
invitation redeeming once and then answering 410; a member being refused the
members page; one open target per person per surface, and a cancelled one
freeing it; progress counting only work done after the target was set; a
password change and a disabled account ending sessions already issued;
throttled sign-ins; 0600 on the accounts database and the signing key; and a
forged session cookie being rejected. The ten role-boundary checks are the
list under [What a role may not do](#what-a-role-may-not-do).

The 1.0 → 1.1 migration was additionally rehearsed on a **copy of the live
database** (22,374 tasks, 191 labels, 5 queues): version bumped, both columns
added, every existing label intact.

`recover-journal` was rehearsed on a **copy of the live journal and database**,
which already contains six withdrawals. Before this change it aborted on the
first of them with `NOT NULL constraint failed: labels.image_id`, so the
documented disaster-recovery path did not work on the real data at all. It now
replays to 191 labels — byte-for-byte the live state, including the one
candidate the duplicate-encounter cleanup removed without journalling it.

Grid triage was driven end to end in a headless browser: marquee drag,
select-all and clear, `Shift`-arrow range, a six-tile sweep landing six rows
all stamped `view_used='grid'`, a tile opened and judged singly (recorded with
`view_used='context'` and a real duration), and the sweep withdrawn.

Recovery was driven end to end in a headless browser against a **copy of the
live database**, by killing the server underneath an open page (7 checks, all
passing): the page loads clean with no banner; the server is killed and a
banner appears and is still there ten seconds later; the server is restarted
and the page heals itself **with nobody touching the browser**; and a restart
that lands under a live request is ridden out with no banner at all. The first
run of that test failed in a way worth recording — the browser answered the
request from its own cache with the server dead, which is what exposed the
missing `no-store`.

The theme was re-stepped after measuring the old one: page-to-card separation
was 1.07:1 and a hairline sat at 1.23:1 against its own surface, which is why
the screen read as one black plane. Every page is now audited in a headless
browser by walking the DOM, resolving each text node's real foreground against
its real (alpha-composited) background and failing anything under 4.5:1, or
3:1 for large text: **0 failures across all six pages**. The audit also
reports each object's separation from what it sits on — panel 2.6:1 at the
edge, control 3.3:1, tile 2.6:1, keycap 3.8:1, where all of them were under
1.6:1 before. Two defects it caught: the decision keycap's count was a class
hue at 15px (below AA for its size — it is now large text), and the charts
carried private copies of the token hexes, so they went on painting their
2px gaps in the *old* panel colour after the theme moved. Charts, the frame canvas and the
crop editor now read the tokens through `CR.tok()` — the editor memoises them,
since it redraws on every drag frame. A selftest check now walks every script
and fails on any literal colour the stylesheet no longer contains, which is
how the last three were found: the crop editor's dashed *detector* rectangle,
the sparkline baseline, and the frame canvas's "no animals" plate, which was
still painted in the old **cat** green — a taxonomy hue asserting the opposite
of the message it carried.

Click-to-adjust was driven end to end in a headless browser (13 checks, all
passing): the crosshair cursor and the title on the image; a click opening the
editor on the crop view and on the full-frame view; `Esc` closing it; a click
on the canvas *not* re-entering or closing; a double click opening exactly one
editor; and applying from a click-opened editor. Two defects it exposed are
fixed: opening on the context or full-frame surface lit the **crop** button in
the *adjust from* row, because the highlight was hard-coded to that button and
the sync ran while the editor still counted as shut; and the corner readouts
took the pointer, so a click on them did nothing and a drag that ended under
them was lost. The favicon was removed at the same time — `/favicon.ico` now
answers 204 and is public, so a signed-out browser is not redirected for it.

The crop editor was driven end to end in a headless browser: open, drag a
resize handle, nudge with the arrow keys, widen the field of view, apply, and
confirm the crop view re-renders from the corrected rectangle and the label
lands in SQLite with the right `crop_box`. All four pages were rendered at
1600, 1280 and 900 px wide with no console errors and no horizontal overflow.

Not yet exercised by anything: a genuine `queue_<name>.parquet` from Track 1
(none existed at the time of writing), multi-reviewer lease contention, and
sustained throughput with a human at the keyboard.

The dogs repo was unchanged across the whole deployment: a before/after
manifest of the dog project's checkout (depth 3, plus all of `tools/dashboard`) diffed clean
(`DOGS_REPO_UNCHANGED`).
