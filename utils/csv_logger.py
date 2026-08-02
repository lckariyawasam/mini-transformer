import csv
import json
import os
from datetime import datetime

DEFAULT_FIELDS = ["epoch", "train_loss", "val_loss", "train_perplexity", "val_perplexity"]


class CSVLogger:
    """Append per-epoch metrics to a CSV, one file per run.

    Each run gets its own timestamped file under ``log_dir`` so runs can be
    loaded and compared later (e.g. ``pandas.read_csv``). The file is opened,
    appended to, and closed on every ``log`` call so a crashed run still keeps
    all epochs written so far.

    If a ``config`` dict is passed, it is written once to a sidecar JSON file
    with the same run name (``<run_name>.json``). This keeps the metrics CSV
    tidy for plotting while recording the hyperparameters needed to compare
    runs against each other.
    """

    def __init__(self, log_dir="runs", fieldnames=None, run_name=None, config=None):
        os.makedirs(log_dir, exist_ok=True)
        run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_name = run_name
        self.path = os.path.join(log_dir, f"{run_name}.csv")
        self.config_path = os.path.join(log_dir, f"{run_name}.json")
        self.fieldnames = fieldnames or DEFAULT_FIELDS
        self._wrote_header = False

        if config is not None:
            with open(self.config_path, "w") as f:
                json.dump(
                    {"run_name": run_name, "created_at": datetime.now().isoformat(), **config},
                    f,
                    indent=2,
                    default=str,
                )

    def log(self, **row):
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            if not self._wrote_header:
                writer.writeheader()
                self._wrote_header = True
            writer.writerow(row)
