"""Byte-level byte-pair-encoding tokenizer.

Follows the GPT-2 recipe (regex pre-tokenization + greedy rank-ordered merges)
but works directly on integer byte values instead of routing them through the
`bytes_to_unicode` table. That indirection only exists in the original because
merges are serialised to a plain-text file where raw control bytes would break
the format; we serialise to JSON, so ints are fine and there is one less layer
to reason about.
"""

import array
import codecs
import json
import logging
from collections import Counter

import regex as re

logger = logging.getLogger(__name__)


# The GPT-2 pre-tokenization pattern. Text is split on this first and merges are
# never allowed to cross the resulting chunk boundaries, so no token can span
# two words. The leading " ?" on the letter/number branches is what makes " the"
# a single unit rather than a separate space token.
GPT2_SPLIT_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# The 256 raw byte values occupy the bottom of the vocabulary; merges are
# numbered from here upwards.
BYTE_VOCAB_SIZE = 256

# How much text `encode_to_array` processes at a time.
DEFAULT_BLOCK_CHARS = 1 << 20


def iter_text_blocks(text, block_chars=DEFAULT_BLOCK_CHARS):
    """Yield `text` in blocks, cut so that no pre-token can straddle a boundary.

    Each cut is pushed forward to the start of the next whitespace run, so every
    block ends on a non-space character and the whitespace goes with the block
    that follows. That side matters: the split pattern's letter and number
    branches begin with an optional space (this is what makes " the" one token),
    so cutting after the whitespace instead would strand that space as a token
    of its own and change the ids at every boundary.

    With the cut on this side, no branch of the pattern can match across the
    join, and tokenizing block-by-block gives exactly the same ids as
    tokenizing the whole string at once.
    """
    start = 0
    length = len(text)
    while start < length:
        end = min(start + block_chars, length)
        while end < length and not text[end].isspace():
            end += 1
        yield text[start:end]
        start = end


def count_pairs(symbols, counts=None, weight=1):
    """Tally adjacent symbol pairs, optionally accumulating into an existing counter."""
    counts = Counter() if counts is None else counts
    for pair in zip(symbols, symbols[1:]):
        counts[pair] += weight
    return counts


def merge_pair(symbols, pair, new_id):
    """Replace every non-overlapping occurrence of `pair` in `symbols` with `new_id`."""
    merged = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return merged


class BPETokenizer:
    # Trainable byte-level BPE tokenizer.

    def __init__(self, merges=None, pattern=GPT2_SPLIT_PATTERN):
        # Insertion order is merge rank, which is also the priority order used
        # when encoding -- so no separate ranks table is needed.
        self.merges = dict(merges or {})
        self.pattern = pattern
        self.compiled_pattern = re.compile(pattern)
        self.vocab = self._build_vocab()
        # Encoding the same chunk repeatedly is the common case by far (text is
        # Zipfian), so memoising per chunk is what makes this usable at all.
        self.cache = {}

    def _build_vocab(self):
        """Derive token id -> bytes from the merge list. Not stored on disk; it's redundant."""
        vocab = {idx: bytes([idx]) for idx in range(BYTE_VOCAB_SIZE)}
        for (first, second), new_id in self.merges.items():
            vocab[new_id] = vocab[first] + vocab[second]
        return vocab

    def get_vocab_size(self):
        return BYTE_VOCAB_SIZE + len(self.merges)
    

    def train(self, text, vocab_size, log_every=100):
        """Learn merges from `text` until the vocabulary reaches `vocab_size`.

        Merges are learned over a frequency-weighted dictionary of unique
        pre-token chunks rather than the flat corpus. The counts come out
        identical, but each pass scans ~30k chunks instead of ~1M characters.
        """
        if vocab_size < BYTE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BYTE_VOCAB_SIZE}, got {vocab_size}")

        num_merges = vocab_size - BYTE_VOCAB_SIZE
        # finditer rather than findall: on a large corpus the intermediate list
        # of every pre-token in the text costs far more memory than the counter
        # it collapses into.
        chunk_counts = Counter()
        for block in iter_text_blocks(text):
            chunk_counts.update(match.group() for match in self.compiled_pattern.finditer(block))
        # Each unique chunk becomes a mutable list of byte ids, paired with how
        # often it occurs in the corpus.
        chunks = [(list(chunk.encode("utf-8")), count) for chunk, count in chunk_counts.items()]
        logger.info(
            "Training BPE on %d characters (%d unique chunks) for %d merges",
            len(text), len(chunks), num_merges,
        )

        self.merges = {}
        # Reset alongside the merges (so retraining drops the previous run's
        # tokens), then grown below as each merge is learned, which lets new
        # tokens be logged as readable text.
        self.vocab = self._build_vocab()
        for i in range(num_merges):
            pair_counts = Counter()
            for symbols, count in chunks:
                count_pairs(symbols, pair_counts, weight=count)

            if not pair_counts:
                logger.info("Stopping early at %d merges: no pairs left.", i)
                break

            pair, count = pair_counts.most_common(1)[0]
            if count < 2:
                # Nothing repeats any more; further merges would just memorise
                # single occurrences and waste vocabulary slots.
                logger.info("Stopping early at %d merges: best pair occurs only once.", i)
                break

            new_id = BYTE_VOCAB_SIZE + i
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            chunks = [(merge_pair(symbols, pair, new_id), n) for symbols, n in chunks]

            if log_every and (i < 10 or (i + 1) % log_every == 0):
                logger.info(
                    "merge %4d: %s + %s -> %r (count %d)",
                    i, pair[0], pair[1],
                    self.vocab[new_id].decode("utf-8", errors="replace"), count,
                )

        self.cache = {}
        logger.info("Trained BPE tokenizer with vocab size %d", self.get_vocab_size())
        return self


    def _encode_chunk(self, chunk):
        """Apply merges to a single pre-token, highest-rank pair first."""
        symbols = list(chunk.encode("utf-8"))
        while len(symbols) >= 2:
            pairs = count_pairs(symbols)
            # Lowest merge id == learned earliest == highest priority. Pairs that
            # were never merged during training score inf and are skipped.
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            symbols = merge_pair(symbols, pair, self.merges[pair])
        return symbols


    def encode(self, text):
        tokens = []
        for chunk in self.compiled_pattern.findall(text):
            cached = self.cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk)
                self.cache[chunk] = cached
            tokens.extend(cached)
        return tokens


    def encode_to_array(self, text, block_chars=DEFAULT_BLOCK_CHARS, log_every_mb=64):
        """Encode a whole corpus into an `array('i')` of token ids.
        """
        tokens = array.array("i")
        chars_done = 0
        next_log = log_every_mb * (1 << 20)
        for block in iter_text_blocks(text, block_chars):
            tokens.extend(self.encode(block))
            chars_done += len(block)
            if log_every_mb and chars_done >= next_log:
                logger.info(
                    "Encoded %d / %d MB (%d tokens so far)",
                    chars_done >> 20, len(text) >> 20, len(tokens),
                )
                next_log += log_every_mb * (1 << 20)
        return tokens


    def decode(self, token_ids):
        raw = b"".join(self.vocab[token_id] for token_id in token_ids)
        # errors="replace" matters for generated text: the model can emit a
        # token sequence that ends mid multi-byte character.
        return raw.decode("utf-8", errors="replace")


    def save(self, path):
        payload = {
            "version": 1,
            "pattern": self.pattern,
            "vocab_size": self.get_vocab_size(),
            # Ordered by rank; the id of each merge is implied by its position.
            "merges": [[first, second] for first, second in self.merges],
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file)
        logger.info("Saved tokenizer (vocab size %d) to %s", self.get_vocab_size(), path)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
        merges = {
            (first, second): BYTE_VOCAB_SIZE + rank
            for rank, (first, second) in enumerate(payload["merges"])
        }
        tokenizer = cls(merges=merges, pattern=payload.get("pattern", GPT2_SPLIT_PATTERN))
        logger.info("Loaded tokenizer (vocab size %d) from %s", tokenizer.get_vocab_size(), path)
        return tokenizer


class StreamingDecoder:
    """Decodes tokens one at a time, buffering incomplete UTF-8 sequences.

    A single BPE token is an arbitrary byte string that can end part-way through
    a multi-byte character, so decoding token-by-token in isolation would emit
    replacement characters at those boundaries.

    An incremental codec is used rather than a plain buffer + try/except: it
    tells apart a *truncated* character (hold the bytes back and wait) from a
    *malformed* one (emit a replacement and move on). A model -- especially an
    undertrained one -- readily emits a lone continuation byte, and treating
    that as "waiting for more" would stall the stream for the rest of the run.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, token_id):
        """Return the text completed by this token, or "" if more bytes are needed."""
        return self._decoder.decode(self.tokenizer.vocab[token_id])

    def flush(self):
        """Emit whatever is left, substituting for any truncated character."""
        return self._decoder.decode(b"", final=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from .load import load_text_file

    text = load_text_file("data/tinyshakes.txt")
    tokenizer = BPETokenizer().train(text, vocab_size=1024)

    encoded = tokenizer.encode(text)
    logger.info("Compression: %.2f characters per token", len(text) / len(encoded))
    assert tokenizer.decode(encoded) == text, "Round-trip failed on the corpus"
    logger.info("Round-trip OK")
