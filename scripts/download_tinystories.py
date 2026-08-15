"""Download a slice of the TinyStories corpus.

The full TinyStories V2 (GPT-4 generated) training file is ~2.2 GB of text --
far more than this model can work through on a laptop -- so this fetches only
the first `--size-mb` megabytes with an HTTP range request rather than pulling
the whole thing down and throwing most of it away. The stories are independent
and in no meaningful order, so a prefix is as good a sample as any.

The download is truncated at the last complete story boundary so the corpus
never ends mid-sentence. Stories stay separated by the literal `<|endoftext|>`
marker: the tokenizer has no special-token machinery, but BPE happily learns
the marker as a few ordinary tokens and it gives the model a consistent signal
for "a story ends here", which is what makes generation start a fresh story
instead of drifting.

Usage:
    python3 scripts/download_tinystories.py --size-mb 200
"""

import argparse
import logging
import os
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
SPLIT_FILES = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "valid": "TinyStoriesV2-GPT4-valid.txt",
}

# What separates two stories in the source file.
STORY_SEPARATOR = "<|endoftext|>"

DEFAULT_OUTPUT = "data/tinystories.txt"
MB = 1024 * 1024


def download_prefix(url, num_bytes):
    """Fetch the first `num_bytes` bytes of `url`, or the whole file if it is smaller."""
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{num_bytes - 1}"})
    with urllib.request.urlopen(request) as response:
        # 206 means the range was honoured; a 200 means the server ignored it and
        # is sending everything, which urlopen will happily stream in full.
        if response.status not in (200, 206):
            raise RuntimeError(f"Unexpected status {response.status} from {url}")
        return response.read()


def trim_to_last_story(text):
    """Drop the trailing partial story left by cutting the file at a byte offset."""
    end = text.rfind(STORY_SEPARATOR)
    if end == -1:
        # Smaller than a single story: nothing to trim against.
        return text
    return text[:end + len(STORY_SEPARATOR)] + "\n"


def download_tinystories(output_path, size_mb, split="train"):
    url = f"{BASE_URL}/{SPLIT_FILES[split]}"
    logger.info("Downloading up to %d MB of the TinyStories %s split from %s", size_mb, split, url)

    raw = download_prefix(url, size_mb * MB)
    # errors="ignore" only ever drops the few bytes of a character straddling the
    # cut point; the story trim below removes that tail anyway.
    text = trim_to_last_story(raw.decode("utf-8", errors="ignore"))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(text)

    num_stories = text.count(STORY_SEPARATOR)
    logger.info(
        "Wrote %.1f MB (%d characters, %d stories) to %s",
        len(text.encode("utf-8")) / MB, len(text), num_stories, output_path,
    )
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a slice of the TinyStories corpus.")
    parser.add_argument("--size-mb", type=int, default=200,
                        help="How many megabytes to download (default: 200, ~55M tokens).")
    parser.add_argument("--split", choices=sorted(SPLIT_FILES), default="train",
                        help="Which TinyStories split to pull from.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help="Where to write the corpus.")
    args = parser.parse_args()

    download_tinystories(args.output, size_mb=args.size_mb, split=args.split)
