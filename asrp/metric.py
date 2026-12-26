"""Compute corpus error rates over aligned utterances."""
from itertools import islice, zip_longest
from numbers import Integral


def _lines(value):
    if isinstance(value, str):
        return iter((value,))
    return iter(value)


def _score(references, predictions, *, words, lower, chunk_size=None):
    import editdistance

    if chunk_size is not None and (isinstance(chunk_size, bool) or
                                   not isinstance(chunk_size, Integral) or chunk_size < 1):
        raise ValueError("chunk_size must be a positive integer or None")
    missing = object()
    pairs = zip_longest(_lines(references), _lines(predictions), fillvalue=missing)
    errors = units = 0
    # Keep both iterators bounded even when chunk_size is omitted. Pool counts
    # before dividing so chunks of different lengths get the correct weight.
    while True:
        batch = list(islice(pairs, chunk_size or 64))
        if not batch:
            break
        for ref, pred in batch:
            if ref is missing or pred is missing:
                raise ValueError("references and predictions must contain the same number of utterances")
            if not isinstance(ref, str) or not isinstance(pred, str):
                raise TypeError("each utterance must be a string")
            if lower:
                ref, pred = ref.lower(), pred.lower()
            if words:
                ref, pred = ref.split(), pred.split()
            errors += editdistance.eval(ref, pred)
            units += len(ref)
    # With silence throughout, every predicted unit is an insertion.
    return errors / units if units else float(errors)


def cer(groundtruth, hypothesis):
    """Case-insensitive character error rate. Spaces count as characters."""
    return _score(groundtruth, hypothesis, words=False, lower=True)


def wer(groundtruth, hypothesis):
    """Case-insensitive word error rate over whitespace-separated words."""
    return _score(groundtruth, hypothesis, words=True, lower=True)


def chunked_cer(targets, predictions, chunk_size=None):
    """Case-sensitive character error rate, batching complete utterances."""
    return _score(targets, predictions, words=False, lower=False, chunk_size=chunk_size)


def chunked_wer(targets, predictions, chunk_size=None):
    """Case-sensitive word error rate, batching complete utterances."""
    return _score(targets, predictions, words=True, lower=False, chunk_size=chunk_size)
