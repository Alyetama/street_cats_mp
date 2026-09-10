# catreview — standalone cat review dashboard

Human review UI for the street cats study. Full operating instructions are in
`<path-to-repo>/docs/dashboard.md`.

Deliberately independent of `<path-to-dog-project>/tools/dashboard`: own package, own SQLite
database, own port (**8611** vs the dogs dashboard's 8050), own asset cache.
No code is imported from that repo and nothing is written into it.

```
run_dashboard.py            CLI: serve | import-queue | export | stats
                                 recover-journal | selftest
catreview/
  contract.py               frozen interface contract (columns, vocabulary,
                            split column/key) shared with the mining track
  config.py                 paths, port, allowed image roots
  db.py                     SQLite schema v1.1, in-place migrations, durable
                            label writes, journal, overview aggregates
  queues.py                 queue_<name>.parquet loader + validation
  imaging.py                cached downscales, native-res context windows,
                            crops cut to a reviewer-corrected rectangle
  export.py                 verified parquet, YOLO layout, crop layout
                            (corrected crops re-cut), seq-partitioned split
  app.py                    Flask routes, incl. the durable bulk-write path
                            used by grid triage
  accounts.py               users, invites, delegated targets, scrypt hashing,
                            login throttling -- its own 0600 SQLite file
  auth.py                   signed-cookie sessions, CSRF, the request gate,
                            sign-in / account / members pages
  templates/                pages
  static/catreview.css      the visual system: tokens, the fixed-geometry
                            review layout, the decision strip
  static/charts.js          hand-built SVG plots (no library, no CDN)
  static/common.js          shared helpers + the label taxonomy
  static/grid.js            contact-sheet triage: sweep-select, bulk label
  static/*.js               per-page behaviour
tools/
  make_synthetic_queue.py   contract-shaped fixtures for development
  selftest.py               end-to-end check
```

Runtime requirements, all present in `<path-to-envs>/mp14`:
python >= 3.9, flask, pillow, pyarrow.
