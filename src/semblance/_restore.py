from math import isfinite
from sys import maxsize

from ._snapshot import _REAL, _REALS, _UINT, _check_revision, _checksum
from .actions import Goal
from .adaptation import _MAX_ID, _Adaptation, _Trace
from .emotion import Emotion
from .learning.expectations import Expectation
from .memory import Experience, SocialSignal
from .personality import Personality
from .physiology import Measurement, Physiology, Profile
from .social import _identifier


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent character snapshot")


class _Reader:
    def __init__(self, data):
        _check_revision(data)
        if len(data) < 12 or _checksum(memoryview(data)[:-8]) != data[-8:]:
            raise ValueError("Truncated character snapshot or checksum mismatch")
        self.revision = data[3] - ord("0")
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

    def sample(self, body):
        s = Measurement(
            self.real(), self.text(), self.real(), self.flag(), self.flag(), self.flag()
        )
        _check(
            body
            and body.last_sample is not None
            and s.time <= body.last_sample
            and s.independent
            and not s.contaminated
            and not s.followup
            and s.excess >= 0.05
        )
        return s

    def event(self):
        now, key = self.real(), self.text()
        valence, arousal = self.reals(2)
        outcome = self.flag() if self.flag() else None
        control, uncertainty, danger, weight = self.reals(4)
        stimulus = self.optional()
        consequence, location, other = (
            (self.optional(), self.text(), self.text()) if self.revision >= 2 else (None, "", "")
        )
        tag = self.number(_MAX_ID) if self.revision >= 5 else 0
        signal = prior = None
        if self.revision == 6:
            if self.flag():
                signal = SocialSignal(
                    self.real(),
                    self.text(),
                    self.text(),
                    self.text(),
                    self.text(),
                    self.real(),
                    self.flag(),
                )
                _check(not tag)
            if self.flag():
                prior = Expectation(self.real(), self.number(), self.optional())
        if tag:
            _identifier(key)
            _check(now >= 0 and consequence is None)
        return Experience(
            now,
            key,
            valence,
            arousal,
            outcome,
            control,
            uncertainty,
            danger,
            weight,
            signal,
            prior,
            stimulus,
            consequence,
            location,
            other,
            tag,
        )

    def physiology(self):
        context, last = self.text(), self.optional()
        body = None
        if self.flag():
            body = Physiology(Profile(*self.reals(7)))
            body.acute, body.strain, body.peak, body.demand = self.reals(4)
            body.time, body.exertion = self.optional(), self.optional()
            body.context, body.last_sample = context or None, last
            _check(
                0 <= body.acute <= body.peak <= 1
                and 0 <= body.strain <= 1
                and 0 <= body.demand <= 1
                and 0 <= (body.exertion or 0) <= 1
            )
            if body.time is None:
                _check(
                    not (context or body.peak or body.strain or body.demand)
                    and body.exertion is None
                )
            if self.flag():
                body.pending = self.sample(body)
                _check(body.pending.time == last)
            for _ in self.rows(64):
                s = self.sample(body)
                _check(
                    s.context not in body.previous and body.time is not None and s.time <= body.time
                )
                body.previous[s.context] = s
            if body.pending:
                _check(body.previous.get(body.pending.context) == body.pending)
        else:
            _check(not context and last is None and not self.flag() and not self.number())
        return body

    def relationships(self, c):
        capacity, last = self.number(64), self.optional()
        ids = [self.text() for _ in self.rows(64)]
        rows = []
        for _ in self.rows(capacity):
            other, when = self.text(), self.real()
            recipient = self.text() if self.flag() else None
            direct, witnessed = ([self.number(), *self.reals(7)] for _ in range(2))
            rows.append([other, when, direct, witnessed, recipient])
        c._social.restore_rows(["SR01", c.character_id, capacity, last, ids, rows], c.character_id)

    def adaptation(self, c, origin):
        enabled, clock, last = self.flag(), self.real(), self.number(_MAX_ID)
        rows = []
        for _ in self.rows(32):
            label = self.text()
            now, value, weight = self.reals(3)
            rows.append((label, _Trace(self.number(last), now, value, self.number(last), weight)))
        # Early SC05 saves folded decay into the pending cue and omitted the evidence time
        if self.pos < self.end or self.revision == 6:
            for i, (label, t) in enumerate(rows):
                if t.pending and t.observations:
                    rows[i] = label, t._replace(learned_at=self.real())
        state = _Adaptation.from_rows(enabled, last, clock, rows)
        state.origin = origin
        _check(last or enabled or self.revision == 6)
        _check_history(c, state)
        if last or enabled or origin:
            c._adaptation = state


def restore(cls, data):
    r = _Reader(data)
    owner, learning = r.text(), r.flag()
    _check(owner.strip(" \t\n\r\v\f") and "\0" not in owner)
    outcomes = r.revision == 1 or r.flag()
    limit, count = r.number(maxsize), r.number()
    c = cls(
        owner,
        Personality(*r.reals(7)),
        learning=learning,
        memory_limit=limit or None,
        recall_outcomes=outcomes,
    )
    h, social = c._history, c._social
    h.experience_count = count
    now = c._state._emotion_time = r.optional()
    emotion = r.reals(5)
    _check(
        abs(emotion[0]) <= 1
        and all(0 <= x <= 1 for x in emotion[1:])
        and (now is not None or not any(emotion))
    )
    c._state._emotion = Emotion(*emotion)
    social._social_time, social._social_load = r.optional(), r.real()
    c.physiology = r.physiology()
    origin = (r.number(count), r.number(_MAX_ID)) if r.revision == 6 and r.flag() else None
    _check(origin != (0, 0))
    bound = limit or maxsize
    retained = min(count, bound)
    events = r.rows(retained)
    _check(len(events) == retained)
    recent = {}
    for _ in events:
        e = r.event()
        _check(
            now is not None
            and e.time_seconds <= now
            and (not h.events or h.events[-1].time_seconds <= e.time_seconds)
        )
        h.events.append(e)
        key = e.memory_key
        previous = recent.pop(key, None)
        recent[key] = e, (previous[1] + 1 if previous else 1)
    for _ in r.rows(bound):
        key = r.text()
        _check(key and key not in social._received)
        social._received[key] = None
    if social._social_time is not None:
        _check(
            now is not None
            and social._social_time <= now
            and count
            and social._received
            and 0.01 <= social._social_load <= 1
        )
    else:
        _check(not social._social_load)
    for _ in r.rows(retained):
        label = r.text()
        t, mass, impact = r.reals(3)
        if r.revision == 1:
            evidence, feeling, impact, location, other = 0.0, impact, 0.0, "", ""
        else:
            evidence, feeling = r.reals(2)
            location, other = r.text(), r.text()
        key = label, location, other
        _check(
            label
            and key not in h._traces
            and now is not None
            and t <= now
            and 0 < mass <= count
            and abs(impact) <= evidence <= mass
            and abs(feeling) <= mass
        )
        if key in recent:
            event, seen = recent[key]
            # Prior evidence can only come from evicted events or earlier visits to this key
            earlier = count - retained + seen - 1
            _check(t == event.time_seconds and event.weight <= mass <= earlier + event.weight)
            if event.consequence is not None:
                _check(evidence >= event.weight)
                if not earlier:
                    _check(impact == -event.weight * event.consequence)
            elif event.adverse_outcome is None or event.adaptation_id:
                _check(evidence <= earlier)
            elif not earlier:
                _check(evidence in (0, event.weight) and impact == evidence * event.adverse_outcome)
        else:
            _check(t <= h.events[0].time_seconds)
        if h._traces:
            _check(t >= next(reversed(h._traces.values()))[0])
        h._traces[key] = t, mass, impact, evidence, feeling
    # Retained keys must end the trace table in last-use order
    extra = len(h._traces) - len(recent)
    _check(0 <= extra <= count - retained and list(h._traces)[extra:] == list(recent))
    for table, maximum in ((h._contexts, 32), (social._cues, 64)):
        for _ in r.rows(min(bound, maximum)):
            key = r.text()
            t, mass, impact = r.reals(3)
            _check(
                key and key not in table and (not table or t >= next(reversed(table.values()))[0])
            )
            if table is h._contexts:
                _check(len(key) <= 64 and 0 <= mass <= 1 and 0 <= impact <= 1)
            else:
                _check(
                    key != owner
                    and social._social_time is not None
                    and t <= social._social_time
                    and 0 < mass <= count
                    and abs(impact) <= mass
                )
            table[key] = t, mass, impact
    for witnessed in (False, True):
        for _ in r.rows():
            label, adverse, support, n = r.text(), r.real(), r.real(), r.number()
            _check(label and n and support > 0 and (label, witnessed) not in c._expectations)
            c._expectations[label, witnessed] = Expectation(adverse, n, support)
    if r.revision >= 3:
        for _ in r.rows(64):
            c.set_goal(Goal(r.text(), *r.reals(3), r.flag()))
    if r.revision >= 4:
        r.relationships(c)
    if r.revision >= 5:
        r.adaptation(c, origin)
    if r.revision == 6:
        _check(origin or any(e.signal or e.external_prior for e in h.events))
    if r.pos != r.end:
        raise ValueError("Trailing bytes in character snapshot")
    return c


def _check_history(c, a):
    # An SA01 import starts a separate ID sequence within the same history
    start, imported = a.origin or (0, 0)
    count = c.experience_count - start
    events = c._history.events
    missing = max(0, count - len(events))
    latest = imported
    tags = {}
    for i, event in enumerate(events, c.experience_count - len(events)):
        if i >= start and (tag := event.adaptation_id):
            _check(tag > latest and event.time_seconds <= a.time)
            latest = tag
            tags[tag] = event
    _check(latest <= a.last_id and (latest == a.last_id or (not tags and missing)))
    total = 0
    for label, trace in a.traces.items():
        pending = bool(trace.pending)
        total += trace.observations + pending
        if pending and trace.event_id > imported:
            _check(c._state._emotion_time is not None and trace.time <= c._state._emotion_time)
        matches = 0
        evidence = None
        learned = trace.time if trace.learned_at is None else trace.learned_at
        for tag, event in tags.items():
            if event.label != label:
                continue
            _check(tag <= trace.event_id)
            matches += 1
            if pending and trace.observations and tag < trace.event_id:
                _check(event.adverse_outcome is None or event.time_seconds <= learned)
                if event.time_seconds <= learned:
                    evidence = event if event.adverse_outcome is not None else None
        event = tags.get(trace.event_id)
        if event:
            _check(event.label == label and event.time_seconds <= trace.time)
            if pending:
                _check(
                    event.adverse_outcome is None
                    and event.time_seconds == trace.time
                    and event.weight == trace.pending
                )
            else:
                _check(event.adverse_outcome is None or event.time_seconds == trace.time)
                evidence = event
        elif trace.event_id > imported:
            _check(not tags or trace.event_id < next(iter(tags)))
            _check(not pending or (events and trace.time <= events[0].time_seconds))
        missing -= max(0, trace.observations + pending - matches)
        if evidence:
            retained = 1.0
            if pending and evidence.time_seconds != learned:
                _check(learned == trace.time)
                retained = 0.5 ** ((trace.time - evidence.time_seconds) / 3600)
            step = 0.25 * evidence.weight
            prior = 1 - 0.75 ** (trace.observations - 1)
            value = trace.tendency if evidence.adverse_outcome else -trace.tendency
            if evidence.adverse_outcome is None:
                value = abs(value)
            margin = 1e-15 if prior or retained < 1 else 0
            _check(abs(value - step * retained) <= (1 - step) * prior * retained + margin)
    _check(missing + imported >= 0 and total <= count + imported)
    if not imported and total and total == count:
        _check(
            next(reversed(a.traces.values())).time == a.time
            and max(t.event_id for t in a.traces.values()) == a.last_id
        )
