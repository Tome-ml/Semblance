"""Write portable character snapshots in the field order used by native/src/state.cpp."""

from struct import Struct

from .adaptation import _Adaptation
from .emotion import _finite

_UINT = Struct("<Q")
_REALS = tuple(Struct(f"<{n}d") for n in range(8))
_REAL = _REALS[1]
_REVISIONS = (b"SC01", b"SC02", b"SC03", b"SC04", b"SC05", b"SC06")


def _checksum(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return _UINT.pack(value)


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
    h, social, a = c._history, c._social, c._adaptation
    origin = a.origin if a else None
    extended = origin is not None or any(e.signal or e.external_prior for e in h.events)
    adaptive = extended or (a and (a.enabled or a.last_id))
    relationships = adaptive or social._last is not None or social.capacity != 64
    out = _Writer(
        b"SC06" if extended else b"SC05" if adaptive else b"SC04" if relationships else b"SC03"
    )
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
        raise ValueError("Unsupported character snapshot revision (expected SC01–SC06)")
