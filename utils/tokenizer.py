"""Builds the tokenizer for a training run.

By default the tokenizer is trained from scratch on the run's own corpus and
saved to `<output_dir>/<dataset_name>-<vocab_size>.json`. Setting `path` in the
tokenizer config loads that file instead, so a previously trained tokenizer can
be reused across runs.
"""

import logging
import os

from .bpe import BPETokenizer

logger = logging.getLogger(__name__)

DEFAULT_TOKENIZER_CONFIG = {
    "vocab_size": 1024,
    # Where freshly trained tokenizers are written. The filename is derived from
    # the dataset name and the vocab size actually produced.
    "output_dir": "data/tokenizers",
    # Unset by default: train from scratch. Point this at a saved tokenizer to
    # reuse it instead of retraining.
    "path": None,
    # Cap on how much text the merges are learned from. None means the whole
    # training split. The merge counts are dominated by common words, so the
    # learned vocabulary stops changing long before a large corpus is exhausted
    # while training time keeps growing with it -- capping trades nothing real
    # for a large speedup on corpora like TinyStories.
    "train_sample_chars": None,
}


def tokenizer_filename(dataset_name, vocab_size):
    """Canonical name for a trained tokenizer: '<dataset_name>-<vocab_size>.json'."""
    return f"{dataset_name}-{vocab_size}.json"


def build_tokenizer(config, text, dataset_name="dataset"):
    """Return the tokenizer for this run.

    Loads from `tokenizer.path` when set, otherwise trains on `text` and saves
    the result under a name derived from `dataset_name` and the vocab size.
    """
    tokenizer_config = {**DEFAULT_TOKENIZER_CONFIG, **(config.get("tokenizer") or {})}
    path = tokenizer_config.get("path")
    vocab_size = tokenizer_config["vocab_size"]

    if path:
        tokenizer = BPETokenizer.load(path)
        if tokenizer.get_vocab_size() != vocab_size:
            # The embedding table is sized from the tokenizer, so a mismatch here
            # would silently train a model that disagrees with the config.
            logger.warning(
                "Tokenizer at %s has vocab size %d but config asks for %d; using %d.",
                path, tokenizer.get_vocab_size(), vocab_size, tokenizer.get_vocab_size(),
            )
        return tokenizer

    sample_chars = tokenizer_config.get("train_sample_chars")
    if sample_chars and len(text) > sample_chars:
        logger.info(
            "Learning merges from the first %d of %d characters.", sample_chars, len(text)
        )
        text = text[:sample_chars]

    tokenizer = BPETokenizer().train(text, vocab_size=vocab_size)

    # Name it after the vocab size actually produced, which can be smaller than
    # requested if training stopped early.
    output_dir = tokenizer_config["output_dir"]
    output_path = os.path.join(
        output_dir, tokenizer_filename(dataset_name, tokenizer.get_vocab_size())
    )
    os.makedirs(output_dir or ".", exist_ok=True)
    tokenizer.save(output_path)
    return tokenizer
