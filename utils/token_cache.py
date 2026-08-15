"""Disk cache for encoded corpora.

Encoding is pure Python, so a large corpus costs minutes -- once per run, every
run, for a result that never changes. This memoises the token ids to disk.

The cache key covers both the text and the tokenizer's merges, so a different
corpus, a different split, or a retrained tokenizer can never silently reuse
someone else's ids.
"""

import hashlib
import logging
import os

import torch

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.join("data", "token_cache")

# Corpora below this many characters encode fast enough that a cache file would
# be pure overhead.
MIN_CACHE_CHARS = 4 * 1024 * 1024


def _cache_key(text, tokenizer):
    digest = hashlib.sha256()
    digest.update(text.encode("utf-8"))
    # Merges are ordered by rank, and rank is the token id, so this pins down the
    # exact id assignment rather than just the merge set.
    for (first, second) in tokenizer.merges:
        digest.update(f"{first},{second};".encode("ascii"))
    return digest.hexdigest()[:16]


def encode_cached(text, tokenizer, name="corpus", cache_dir=DEFAULT_CACHE_DIR):
    """Return the token ids of `text` as an int32 tensor, caching them on disk.

    Small corpora are encoded directly without touching the cache.
    """
    if len(text) < MIN_CACHE_CHARS:
        return torch.tensor(tokenizer.encode(text), dtype=torch.int32)

    path = os.path.join(cache_dir, f"{name}-{_cache_key(text, tokenizer)}.pt")
    if os.path.exists(path):
        tokens = torch.load(path, weights_only=True)
        logger.info("Loaded %d cached tokens from %s", len(tokens), path)
        return tokens

    logger.info("Encoding %d characters (%s); this is cached afterwards.", len(text), name)
    ids = tokenizer.encode_to_array(text)
    # `array('i')` is 4 bytes on every platform CPython supports, but read the
    # itemsize rather than assuming it -- reinterpreting the buffer at the wrong
    # width would produce garbage ids instead of an error.
    buffer_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[ids.itemsize]
    tokens = torch.frombuffer(ids, dtype=buffer_dtype).to(torch.int32)

    os.makedirs(cache_dir or ".", exist_ok=True)
    torch.save(tokens, path)
    logger.info(
        "Encoded %d tokens (%.2f characters per token); cached to %s",
        len(tokens), len(text) / max(len(tokens), 1), path,
    )
    return tokens
