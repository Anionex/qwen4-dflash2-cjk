"""Matched context strata for cached continuations and online generation."""

BUCKETS = ("le4096", "4097-16384", "16385-32768")


def bucket(length):
    """Use all unpadded tokens, including the actual assistant continuation."""
    if not 1 <= length <= 32768:
        raise ValueError(f"total sequence length outside 1..32768: {length}")
    return BUCKETS[0 if length <= 4096 else 1 if length <= 16384 else 2]


def strata(lang, scenario, length):
    context = bucket(length)
    yield lang
    yield "scenario:" + scenario
    yield lang + "/" + scenario
    yield "context:" + context
    yield lang + "/context:" + context
    if length > 4096:
        yield "context:long"
        yield lang + "/context:long"
