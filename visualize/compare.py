"""Compare metrics across runs logged by utils.csv_logger.

Reads every ``<run>.csv`` (and optional ``<run>.json`` config sidecar) under a
runs directory and renders a single self-contained, interactive HTML report:
one loss-curve panel per metric, a shared toggleable legend, and a config diff
table. Stdlib only -- no pip installs, works offline.

Only the most recent runs are included by default -- see ``--num-runs``.

Usage:
    python visualize/compare.py                 # last 5 runs in ./runs, opens the report
    python visualize/compare.py --num-runs 10   # last 10 runs (0 for all)
    python visualize/compare.py --runs-dir runs --out report.html --no-open
"""
import argparse
import csv
import glob
import json
import os
import webbrowser
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
X_FIELD = "epoch"  # column used for the x-axis when present
DEFAULT_NUM_RUNS = 5  # a full runs/ dir gets unreadable fast; show the recent ones


def load_runs(runs_dir, num_runs=None):
    """Return a list of run dicts sorted by name.

    Each run: {name, x (list|None), metrics {name: [float|None]}, config {}}.
    A metric is any numeric column other than the x-axis column; this keeps the
    loader working even if a run uses custom fieldnames.

    ``num_runs`` keeps only the most recent N runs. Run names are timestamps
    (see ``utils.csv_logger``), so sorting by name is chronological and "most
    recent" is just the tail of the sorted list. ``None`` or 0 loads all runs.
    """
    csv_paths = sorted(glob.glob(os.path.join(runs_dir, "*.csv")))
    if num_runs:
        csv_paths = csv_paths[-num_runs:]

    runs = []
    for csv_path in csv_paths:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            rows = list(reader)

        cols = {fld: [] for fld in fields}
        for r in rows:
            for fld in fields:
                v = r.get(fld)
                try:
                    cols[fld].append(float(v))
                except (TypeError, ValueError):
                    cols[fld].append(None)

        x = cols.get(X_FIELD)
        metrics = {
            fld: vals
            for fld, vals in cols.items()
            if fld != X_FIELD and any(v is not None for v in vals)
        }

        config = {}
        json_path = os.path.splitext(csv_path)[0] + ".json"
        if os.path.exists(json_path):
            try:
                with open(json_path) as f:
                    config = json.load(f)
            except (json.JSONDecodeError, OSError):
                config = {}

        runs.append(
            {
                "name": Path(csv_path).stem,
                "x": x,
                "metrics": metrics,
                "config": config,
            }
        )
    return runs


def render_report(runs):
    """Return the self-contained HTML report as a string."""
    # Metric panels in first-seen order across all runs.
    metric_order = []
    for run in runs:
        for m in run["metrics"]:
            if m not in metric_order:
                metric_order.append(m)

    payload = {"runs": runs, "metrics": metric_order, "xField": X_FIELD}
    template = (HERE / "template.html").read_text()
    return template.replace(
        "/*__DATA__*/null", json.dumps(payload, ensure_ascii=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default="runs", help="directory of <run>.csv/.json files (default: runs)")
    parser.add_argument("--out", default=None, help="output HTML path (default: <runs-dir>/compare.html)")
    parser.add_argument("--no-open", action="store_true", help="do not open the report in a browser")
    parser.add_argument("-n", "--num-runs", type=int, default=DEFAULT_NUM_RUNS,
                        help=f"compare only the N most recent runs, 0 for all (default: {DEFAULT_NUM_RUNS})")
    args = parser.parse_args()

    if args.num_runs < 0:
        raise SystemExit("--num-runs must be 0 (all runs) or a positive number.")

    runs = load_runs(args.runs_dir, num_runs=args.num_runs)
    if not runs:
        raise SystemExit(f"No runs found in {args.runs_dir!r} (looked for *.csv).")

    # Always save a copy into runs/reports; also write --out if it points elsewhere.
    reports_dir = os.path.join(args.runs_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    runs_copy = os.path.join(reports_dir, f"report-{stamp}.html")
    out_paths = [runs_copy]
    if args.out and os.path.abspath(args.out) != os.path.abspath(runs_copy):
        out_paths.insert(0, args.out)

    html = render_report(runs)
    for p in out_paths:
        Path(p).write_text(html)

    n_metrics = len({m for r in runs for m in r["metrics"]})
    print(f"Loaded {len(runs)} run(s), {n_metrics} metric(s) -> {', '.join(out_paths)}")
    if not args.no_open:
        webbrowser.open(Path(out_paths[0]).resolve().as_uri())


if __name__ == "__main__":
    main()
