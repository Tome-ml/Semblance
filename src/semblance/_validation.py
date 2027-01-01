"""Input constraints shared by the Python runtime and the native adapters."""

from collections.abc import Mapping, MappingView, Set
from math import isfinite
from sys import float_info, maxsize

_MAX_COUNT = 2**53 - 1


def _finite(value):
    # Committed values must fit the binary64 snapshot format
    if type(value) is float:
        return isfinite(value)
    return type(value) is int and (
        -(2**53) <= value <= 2**53 or (abs(value) <= float_info.max and float(value) == value)
    )


def valid(x, lo, hi):
    return (type(x) is float or _finite(x)) and lo <= x <= hi


def _number(value):
    if not _finite(value):
        raise ValueError("Expected a finite value representable as a double")
    return float(value)


def _memory_limit(limit):
    if type(limit) is not int or not 1 <= limit <= maxsize:
        raise ValueError("Expected a positive memory limit that fits sys.maxsize")
    return limit


def _text(value):
    if not isinstance(value, str):
        return False
    if not value.isascii():
        value.encode("utf8")
    return True


def _valid_context(key):
    return _text(key) and 1 <= len(key) <= 64


def _ordered(values):
    # Dictionary keys and items preserve insertion order despite their set operations
    if type(values) in (list, tuple) or isinstance(values, MappingView):
        return
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping, Set)):
        raise TypeError("Supply an ordered iterable of entries")


def _name(value, *, shared=False, legacy=False):
    if type(value) is not str or (not value and not shared) or not _text(value):
        raise ValueError("Expected a UTF-8 name")
    if not legacy and (value.isspace() or "\0" in value):
        raise ValueError("Names cannot be blank or contain null characters")


def _identifier(name, owner=None):
    if (
        type(name) is not str
        or not 1 <= len(name) <= 64
        or not name.isascii()
        or not name.isprintable()
        or not name.strip()
        or name == owner
    ):
        raise ValueError("Expected a distinct nonblank ID of up to 64 printable ASCII characters")


def _choices(choices, *, legacy=False):
    _ordered(choices)
    choices = tuple(choices)
    for name in choices:
        _name(name, legacy=legacy)
    if len(choices) < 2 or len(set(choices)) != len(choices):
        raise ValueError("Provide at least two distinct choices")
    return choices
