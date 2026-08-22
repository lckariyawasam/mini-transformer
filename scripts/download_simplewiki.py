"""Download Simple English Wikipedia as a plain-text corpus.

Simple English Wikipedia is a good fit for a model this size: the articles are
written to a restricted core vocabulary with short sentences, so a 4096-token
BPE covers the text well and most of what matters fits inside a 256-token
context. Full English Wikipedia asks the model to store facts it has nowhere to
put; the simple edition at least asks it in easy words.

The source is the Wikimedia parquet export on HuggingFace, which is already
stripped of wiki markup -- the alternative is the raw XML dump, which would mean
writing (and forever maintaining) a wikitext parser. The whole simple-wiki split
is one ~150 MB parquet file, small enough to just fetch rather than range-read
the way `download_tinystories.py` has to.

Articles are written out separated by the literal `<|endoftext|>` marker, the
same convention the TinyStories corpus uses: BPE learns the marker as a few
ordinary tokens and it gives the model a consistent "this article is over"
signal, so generation starts a fresh article instead of running two together.

Usage:
    python3 scripts/download_simplewiki.py
    python3 scripts/download_simplewiki.py --size-mb 60   # a smaller slice
"""

import argparse
import logging
import os

import pyarrow.parquet as pq

from hf_download import MB, download_to_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# The Wikimedia export, resolved through the datasets-server parquet endpoint so
# the snapshot date lives in one place.
SNAPSHOT = "20231101.simple"
PARQUET_URL = (
    f"https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/{SNAPSHOT}/train/0.parquet"
)

# Matches the TinyStories corpus so both datasets look the same to the tokenizer.
ARTICLE_SEPARATOR = "<|endoftext|>"

DEFAULT_OUTPUT = "data/simplewiki.txt"
DEFAULT_PARQUET = "data/simplewiki.parquet"

# Simple Wikipedia is full of one-line stubs ("X is a town in Y.") that are
# mostly title and infobox residue. They teach the model a sentence pattern it
# already knows and dilute the articles with real prose, so they are dropped.
DEFAULT_MIN_CHARS = 500


def download_parquet(url, path):
    """Fetch the parquet export to `path`, reusing an existing download."""
    if os.path.exists(path):
        logger.info("Reusing the parquet already at %s (%.1f MB)", path, os.path.getsize(path) / MB)
        return path

    logger.info("Downloading the %s parquet export from %s", SNAPSHOT, url)
    return download_to_file(url, path)


def write_corpus(parquet_path, output_path, size_mb=None, min_chars=DEFAULT_MIN_CHARS):
    """Write the articles out as one separator-delimited text file.

    Streams a row group at a time: the decompressed text is a few hundred
    megabytes and there is no reason to hold all of it plus the output in memory
    at once.
    """
    byte_budget = size_mb * MB if size_mb else None

    parquet_file = pq.ParquetFile(parquet_path)
    logger.info(
        "Reading %d articles from %s", parquet_file.metadata.num_rows, parquet_path
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    num_written = num_skipped = num_bytes = 0
    with open(output_path, "w", encoding="utf-8") as file:
        for batch in parquet_file.iter_batches(batch_size=1000, columns=["text"]):
            for text in batch.column("text").to_pylist():
                text = (text or "").strip()
                if len(text) < min_chars:
                    num_skipped += 1
                    continue

                block = f"{text}\n{ARTICLE_SEPARATOR}\n"
                file.write(block)
                num_written += 1
                num_bytes += len(block.encode("utf-8"))

                # Checked after writing, so the corpus always ends on a complete
                # article rather than being cut mid-sentence.
                if byte_budget and num_bytes >= byte_budget:
                    logger.info("Reached the %d MB budget; stopping.", size_mb)
                    return _report(output_path, num_written, num_skipped, num_bytes)

    return _report(output_path, num_written, num_skipped, num_bytes)


def _report(output_path, num_written, num_skipped, num_bytes):
    logger.info(
        "Wrote %.1f MB (%d articles, %d stubs skipped) to %s",
        num_bytes / MB, num_written, num_skipped, output_path,
    )
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Simple English Wikipedia as a plain-text corpus."
    )
    parser.add_argument("--size-mb", type=int, default=None,
                        help="Cap the corpus at this many megabytes (default: no cap, ~230 MB).")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS,
                        help=f"Skip articles shorter than this (default: {DEFAULT_MIN_CHARS}).")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help="Where to write the corpus.")
    parser.add_argument("--parquet", type=str, default=DEFAULT_PARQUET,
                        help="Where to keep the downloaded parquet export.")
    parser.add_argument("--keep-parquet", action="store_true",
                        help="Keep the parquet after writing the corpus (default: delete it).")
    args = parser.parse_args()

    parquet_path = download_parquet(PARQUET_URL, args.parquet)
    write_corpus(parquet_path, args.output, size_mb=args.size_mb, min_chars=args.min_chars)

    if not args.keep_parquet:
        os.remove(parquet_path)
        logger.info("Removed %s; pass --keep-parquet to keep it.", parquet_path)
