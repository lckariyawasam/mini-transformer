import math


def perplexity(loss):
    """Perplexity for a mean token-level cross-entropy ``loss`` (in nats).

    Returns ``inf`` when the loss is large enough to overflow ``exp``, which
    happens with an untrained model on a large vocabulary.
    """
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")
