# visualize

Compare metrics across runs logged by `utils/csv_logger.py`, at a glance.

```bash
python visualize/compare.py            # reads ./runs, writes runs/compare.html, opens it
```

Options:

```bash
python visualize/compare.py --runs-dir runs   # where the <run>.csv/.json live
python visualize/compare.py --out report.html # output path
python visualize/compare.py --no-open         # don't launch a browser
```

No dependencies — Python stdlib only. The output is a single self-contained HTML
file (data embedded inline), so it works offline and can be shared as one file.

## What you get

- One loss-curve panel per metric column (any numeric column other than `epoch`),
  with one line per run in a fixed, colorblind-safe color.
- Shared legend — click a run to toggle it in/out of every panel.
- **Log scale (y)** and **Show markers** toggles.
- Hover for a crosshair + tooltip listing each run's value at that epoch.
- A **config** table (from the `<run>.json` sidecars) that highlights the rows
  whose values differ across runs, so you can see what actually changed.

## Handles the messy cases

- **Different epoch counts** — the x-axis spans the union; short runs just stop early.
- **Changed / missing configs** — differing keys are highlighted; a run with no
  `.json` sidecar shows `—`; runs with no overlapping metric are skipped per panel.
- **Custom fieldnames** — panels are derived from the CSV columns, not hardcoded.

Adapts to light/dark automatically.
