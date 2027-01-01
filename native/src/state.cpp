#include "serialization.hpp"
#include <algorithm>
#include <bit>
#include <limits>

namespace semblance {
using namespace serialization;
namespace {
struct Writer {
    std::string data;
    bool character = data.starts_with("SC");
    void number(uint64_t n) {
        if constexpr (std::endian::native == std::endian::little)
            data.append(reinterpret_cast<const char *>(&n), sizeof(n));
        else
            for (int i = 0; i < 8; ++i)
                data.push_back(char(n >> (8 * i)));
    }
    void put(double v) { number(std::bit_cast<uint64_t>(v)); }
    void put(std::string_view s) {
        check(!character || utf8(s));
        number(s.size());
        data += s;
    }
    void put(bool b) { data.push_back(b); }
    template <class T> void put(const std::optional<T> &x) {
        put(x.has_value());
        if (x)
            put(*x);
    }
    template <class... Args> void operator()(const Args &...args) { (put(args), ...); }
    std::string finish() {
        number(checksum(data));
        return std::move(data);
    }
};

void write_source(Writer &out, const Experience &e) {
    const auto &source = e.source;
    if (!source) {
        out(false, false);
        return;
    }
    out(source->signal.has_value());
    if (source->signal) {
        const auto &s = *source->signal;
        out(s.time, s.event, s.source, s.recipient,
            std::string_view(expressions.at(size_t(s.expression))), s.intensity, s.use_trust);
    }
    out(source->prior.has_value());
    if (source->prior) {
        const auto &p = *source->prior;
        out(p.adverse);
        out.number(p.observations);
        out(!source->implicit_support);
        if (!source->implicit_support)
            out(p.support);
    }
}

} // namespace
std::string Preferences::save() const {
    Writer out{"SP01"};
    out(retention);
    out.number(observations);
    for (double n : weights)
        out(n);
    return out.finish();
}

std::string_view OutcomeLearner::snapshot_revision() const {
    // SO01 requires the latest token and a complete history until capacity is reached
    uint64_t latest = 0, observations = 0;
    for (const auto &[_, state] : contexts) {
        latest = std::max(latest, state.token);
        observations += state.n;
    }
    return latest != token || (contexts.size() < limit && observations != token) ? "SO02" : "SO01";
}

std::string OutcomeLearner::save() const {
    Writer out{std::string(snapshot_revision())};
    out.number(limit);
    out(decay);
    out.number(token);
    out.number(choices.size());
    for (auto &key : choices)
        out(key);
    out.number(contexts.size());
    for (auto &[name, s] : contexts) {
        out(name, s.previous, s.feedback);
        for (auto n : {s.n, s.repeats, s.run, s.token})
            out.number(n);
        out.number(s.traces.size());
        for (auto &[key, t] : s.traces) {
            out(key, t.support, t.gain, t.losses, t.harm, t.latest);
            out.number(t.count);
            out.number(t.when);
            out.number(t.transitions.size());
            for (auto &[next, n] : t.transitions) {
                out(next);
                out.number(n);
            }
        }
    }
    out.number(pending.size());
    for (auto &[id, item] : pending) {
        out.number(id);
        out(item.first, item.second);
    }
    return out.finish();
}

void OutcomeLearner::validate_portable() const {
    // Standalone SDK learners also accept byte strings and unsigned memory limits
    check(limit <= size_t(std::numeric_limits<std::ptrdiff_t>::max()));
    for (const auto &choice : choices)
        check(utf8(choice));
    for (const auto &[context, _] : contexts)
        check(utf8(context));
}

std::string Agent::save() const {
    if (model)
        model->validate_portable();
    const bool history = limit != 1 || (!last && cursor);
    Writer out{history ? "AG02" : "AG01"};
    out.number(state.size());
    for (const auto &[name, value] : state) {
        auto it = bounds.find(name);
        out(name, value, it != bounds.end());
        if (it != bounds.end())
            out(it->second.first, it->second.second);
    }
    auto write = [&](const Observation &event) {
        if (history)
            out(event.label, event.position);
        else
            out(event.label, cursor, event.position.has_value());
        out.number(event.values.size());
        for (const auto &[key, value] : event.values)
            out(key, value);
    };
    if (history) {
        out.number(limit);
        out(cursor);
        out.number(earlier.size() + last.has_value());
        for (const auto &event : earlier)
            write(event);
    } else
        out(last.has_value());
    if (last)
        write(*last);
    out(model.has_value());
    if (model)
        out.data += model->save();
    return out.finish();
}

std::string Character::save() const {
    check(identity.find_first_not_of(" \t\n\r\v\f") != identity.npos &&
          identity.find('\0') == identity.npos);
    const bool imported = import_count || import_id;
    const bool separate = separate_measurements();
    const bool extended = separate || imported || std::ranges::any_of(history, [](const auto &e) {
                              return bool(e.source);
                          });
    const bool adaptive = extended || adapting || last_id;
    const bool social = adaptive || last_interaction || capacity != relationship_capacity;
    Writer out{separate   ? "SC07"
               : extended ? "SC06"
               : adaptive ? "SC05"
               : social   ? "SC04"
                          : "SC03"};
    out(identity, learning, recall_outcomes);
    out.number(limit);
    out.number(count);
    traits_io(out, personality);
    out(time, emotion.valence, emotion.arousal, emotion.fear, emotion.anger, emotion.distress,
        social_time, social_load, body_context, last_sample, physiology.has_value());
    if (physiology)
        body_io(out, *physiology);
    out(pending.has_value());
    if (pending)
        sample_io(out, *pending);
    out.number(samples.size());
    for (auto &s : samples)
        sample_io(out, s);
    if (extended) {
        out(imported);
        if (imported) {
            out.number(import_count);
            out.number(import_id);
        }
    }
    out.number(history.size());
    for (auto &e : history) {
        event_io(out, e);
        out(e.consequence, e.location, e.other_id);
        if (adaptive)
            out.number(e.adaptation_id);
        if (extended)
            write_source(out, e);
    }
    out.number(received.size());
    for (auto &key : received)
        out(key);
    out.number(traces.size());
    for (auto slot : trace_order) {
        const auto &t = traces[slot];
        out(t.key, t.time, t.amount, t.impact, t.evidence, t.feeling, t.location, t.other_id);
    }
    for (auto list : {&places, &signals}) {
        out.number(list->size());
        for (auto &t : *list)
            out(t.key, t.time, t.amount, t.impact);
    }
    auto write_channel = [&](const auto &channel) {
        out.number(channel.size());
        for (auto &[key, e] : channel) {
            out(key, e.adverse, e.support);
            out.number(e.observations);
        }
    };
    for (const auto &channel : beliefs)
        write_channel(channel);
    if (separate)
        write_channel(measurements);
    out.number(objectives.size());
    for (const auto &g : objectives)
        out(g.name, g.priority, g.motivation, g.progress, g.active);
    if (social) {
        out.number(capacity);
        out(last_interaction);
        out.number(interactions.size());
        for (auto &key : interactions)
            out(key);
        out.number(people.size());
        for (auto &r : people) {
            out(r.other_id, *r.last_time, r.last_witnessed_recipient);
            for (auto e : {&r.direct, &r.witnessed}) {
                out.number(e->count);
                evidence_io(out, *e);
            }
        }
    }
    if (adaptive) {
        out(adapting, adaptation_time);
        out.number(last_id);
        out.number(responses.size());
        for (auto &t : responses) {
            out(t.label, t.time, t.tendency, t.pending);
            out.number(t.event_id);
            out.number(t.observations);
        }
        // A pending cue can be newer than the last confirmed outcome
        for (const auto &t : responses)
            if (t.pending && t.observations)
                out.put(t.learned_at);
    }
    return out.finish();
}

} // namespace semblance
