"""Portable binary snapshots in the field order used by native/src/state.cpp."""

from collections.abc import Mapping, MappingView, Set
from math import isfinite
from struct import Struct
from sys import float_info, maxsize

_MAX_COUNT = 2**53 - 1
_UINT = Struct("<Q")
_REALS = tuple(Struct(f"<{n}d") for n in range(8))
_REAL = _REALS[1]
_REVISIONS = (b"SC01", b"SC02", b"SC03", b"SC04", b"SC05", b"SC06", b"SC07")


def _finite(value):
    # Committed values must fit the binary64 snapshot format
    if type(value) is float:
        return isfinite(value)
    return type(value) is int and (
        -(2**53) <= value <= 2**53 or (abs(value) <= float_info.max and float(value) == value)
    )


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


def _checksum(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return _UINT.pack(value)


def _check(ok):
    if not ok:
        raise ValueError("Invalid snapshot data")


class _Reader:
    def __init__(self, data, magic):
        _check(len(data) >= 12 and data[:4] == magic)
        if _checksum(memoryview(data)[:-8]) != data[-8:]:
            raise ValueError("Snapshot checksum mismatch")
        self.data = data
        self.pos = 4
        self.end = len(data) - 8

    def number(self, maximum=2**64 - 1):
        _check(self.pos + 8 <= self.end)
        value = _UINT.unpack_from(self.data, self.pos)[0]
        self.pos += 8
        _check(value <= maximum)
        return value

    def rows(self, maximum=maxsize):
        # Even the smallest record needs eight bytes
        return range(self.number(min(maximum, (self.end - self.pos) // 8)))

    def text(self):
        size = self.number()
        start = self.pos
        self.pos += size
        _check(self.pos <= self.end)
        return self.data[start : self.pos].decode("utf8")

    def flag(self):
        _check(self.pos < self.end and self.data[self.pos] <= 1)
        self.pos += 1
        return bool(self.data[self.pos - 1])

    def real(self):
        _check(self.pos + 8 <= self.end)
        x = _REAL.unpack_from(self.data, self.pos)[0]
        self.pos += 8
        _check(isfinite(x))
        return x

    def reals(self, n):
        layout = _REALS[n]
        _check(self.pos + layout.size <= self.end)
        values = layout.unpack_from(self.data, self.pos)
        self.pos += layout.size
        _check(all(map(isfinite, values)))
        return values

    def optional(self):
        return self.real() if self.flag() else None


class _Writer(bytearray):
    def number(self, value):
        self.extend(_UINT.pack(value))

    def text(self, value):
        raw = value.encode("utf8")
        self.number(len(raw))
        self.extend(raw)

    def reals(self, *values):
        for value in values:
            if not _finite(value):
                raise ValueError("Snapshot numbers must be representable as finite doubles")
        self.extend(_REALS[len(values)].pack(*values))

    def optional(self, value):
        self.append(value is not None)
        if value is not None:
            self.reals(value)

    def sample(self, s):
        self.reals(s.time)
        self.text(s.context)
        self.reals(s.excess)
        self.extend((s.independent, s.contaminated, s.followup))

    def source(self, event):
        signal, prior = event.signal, event.external_prior
        self.append(signal is not None)
        if signal:
            self.reals(signal.time_seconds)
            for key in (signal.event_id, signal.source, signal.recipient, signal.expression):
                self.text(key)
            self.reals(signal.intensity)
            self.append(signal.use_trust)
        self.append(prior is not None)
        if prior:
            self.reals(prior.adverse)
            self.number(prior.observations)
            self.optional(prior.evidence)


def save(c):
    from .social import _RELATIONSHIP_LIMIT

    h, social, a = c._history, c._social, c._adaptation
    origin = a.origin if a else None
    separate = c._separate_measurements()
    extended = separate or origin is not None or any(e.signal or e.external_prior for e in h.events)
    adaptive = extended or (a and (a.enabled or a.last_id))
    relationships = adaptive or social._last is not None or social.capacity != _RELATIONSHIP_LIMIT
    revision = b"SC05" if adaptive else b"SC04" if relationships else b"SC03"
    out = _Writer(b"SC07" if separate else b"SC06" if extended else revision)
    if (
        not isinstance(c.character_id, str)
        or not c.character_id.strip(" \t\n\r\v\f")
        or "\0" in c.character_id
    ):
        raise ValueError("A snapshot requires a nonblank character ID")
    if type(c.learning) is not bool or type(c.recall_outcomes) is not bool:
        raise ValueError("Snapshot learning and recall_outcomes flags must be boolean")
    out.text(c.character_id)
    out.extend((c.learning, c.recall_outcomes))
    out.number(h.events.maxlen or 0)
    out.number(h.experience_count)
    p = c.personality
    out.reals(
        p.valence_sensitivity,
        p.arousal_sensitivity,
        p.recovery_half_life_seconds,
        p.agency,
        p.affiliation,
        p.caution,
        p.social_susceptibility,
    )
    out.optional(c._state._emotion_time)
    mood = c._state._emotion
    out.reals(mood.valence, mood.arousal, mood.fear, mood.anger, mood.distress)
    out.optional(social._social_time)
    out.reals(social._social_load)
    body = c.physiology
    out.text((body.context or "") if body else "")
    out.optional(body.last_sample if body else None)
    out.append(body is not None)
    if body:
        profile = body.profile
        out.reals(
            profile.resting,
            profile.sensitivity,
            profile.onset,
            profile.recovery,
            profile.strain,
            profile.physical,
            profile.coupling,
        )
        out.reals(body.acute, body.strain, body.peak, body.demand)
        out.optional(body.time)
        out.optional(body.exertion)
    out.append(bool(body and body.pending))
    if body and body.pending:
        out.sample(body.pending)
    out.number(len(body.previous) if body else 0)
    if body:
        for sample in body.previous.values():
            out.sample(sample)

    if extended:
        out.append(origin is not None)
        if origin:
            out.number(origin[0])
            out.number(origin[1])
    out.number(len(h.events))
    for e in h.events:
        out.reals(e.time_seconds)
        out.text(e.label)
        out.reals(e.valence_delta, e.arousal_delta)
        out.append(e.adverse_outcome is not None)
        if e.adverse_outcome is not None:
            out.append(e.adverse_outcome)
        out.reals(e.control, e.uncertainty, e.danger, e.weight)
        out.optional(e.stimulus)
        out.optional(e.consequence)
        out.text(e.location)
        out.text(e.other_id)
        if adaptive:
            out.number(e.adaptation_id)
        if extended:
            out.source(e)
    out.number(len(social._received))
    for key in social._received:
        out.text(key)
    out.number(len(h._traces))
    for (key, location, other), values in h._traces.items():
        out.text(key)
        out.reals(*values)
        out.text(location)
        out.text(other)
    for rows in (h._contexts, social._cues):
        out.number(len(rows))
        for key, values in rows.items():
            out.text(key)
            out.reals(*values)
    for witnessed in (False, True):
        keys = sorted(k for k, channel in c._expectations if channel == witnessed)
        out.number(len(keys))
        for key in keys:
            value = c._expectations[key, witnessed]
            out.text(key)
            out.reals(value.adverse, value.support)
            out.number(value.observations)
    if separate:
        out.number(len(c._measurements))
        for key, value in sorted(c._measurements.items()):
            out.text(key)
            out.reals(value.adverse, value.support)
            out.number(value.observations)
    out.number(len(c._goals))
    for g in c.goals:
        out.text(g.name)
        out.reals(g.priority, g.motivation, g.progress)
        out.append(g.active)
    if relationships:
        out.number(social.capacity)
        out.optional(social._last)
        out.number(len(social._events))
        for key in social._events:
            out.text(key)
        out.number(len(social.people))
        for r in social.people.values():
            out.text(r.other_id)
            out.reals(r.last_time)
            out.append(r.last_witnessed_recipient is not None)
            if r.last_witnessed_recipient:
                out.text(r.last_witnessed_recipient)
            for evidence in (r.direct, r.witnessed):
                out.number(evidence.count)
                out.reals(*evidence[1:])
    if adaptive:
        from .adaptation import _Adaptation

        a = a or _Adaptation(False)
        out.append(a.enabled)
        out.reals(a.time)
        out.number(a.last_id)
        out.number(len(a.traces))
        for label, t in a.traces.items():
            out.text(label)
            out.reals(t.time, t.tendency, t.pending)
            out.number(t.event_id)
            out.number(t.observations)
        for t in a.traces.values():
            if t.pending and t.observations:
                out.reals(t.time if t.learned_at is None else t.learned_at)
    out.extend(_checksum(out))
    return bytes(out)


def _check_revision(data):
    if not isinstance(data, bytes):
        raise TypeError("Character.restore expects snapshot bytes")
    if data[:4] not in _REVISIONS:
        raise ValueError("Unsupported character snapshot revision (expected SC01 through SC07)")
