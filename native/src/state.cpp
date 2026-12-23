#include <semblance/semblance.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace semblance {
namespace {
void check(bool ok) {
    if (!ok)
        throw std::invalid_argument("Invalid Semblance snapshot");
}

uint64_t checksum(std::string_view bytes) {
    uint64_t n = 14695981039346656037ULL;
    for (uint8_t c : bytes)
        n = (n ^ c) * 1099511628211ULL;
    return n;
}

struct Writer {
    std::string data;
    void number(uint64_t n) {
        for (int i = 0; i < 8; ++i)
            data.push_back(char(n >> (8 * i)));
    }
    void put(double v) { number(std::bit_cast<uint64_t>(v)); }
    void put(const std::string &s) {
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

struct Reader {
    std::string_view data;
    Reader(std::string_view s, std::string_view magic) {
        check(s.size() >= magic.size() + 8 && s.starts_with(magic));
        data = s.substr(s.size() - 8);
        check(number() == checksum(s.substr(0, s.size() - 8)));
        data = s.substr(magic.size(), s.size() - magic.size() - 8);
    }
    uint64_t number(uint64_t maximum = UINT64_MAX) {
        check(data.size() >= 8);
        uint64_t n = 0;
        for (int i = 0; i < 8; ++i)
            n |= uint64_t(uint8_t(data[i])) << (8 * i);
        check(n <= maximum);
        data.remove_prefix(8);
        return n;
    }
    void get(double &v) {
        v = std::bit_cast<double>(number());
        check(std::isfinite(v));
    }
    void get(bool &b) {
        check(!data.empty() && uint8_t(data[0]) <= 1);
        b = data.front() != 0;
        data.remove_prefix(1);
    }
    void get(std::string &s) {
        const auto n = number();
        check(n <= data.size());
        s = data.substr(0, n);
        data.remove_prefix(n);
    }
    template <class T> void get(std::optional<T> &x) {
        bool present;
        get(present);
        if (present)
            get(x.emplace());
    }
    template <class... Args> void operator()(Args &...args) { (get(args), ...); }
};

template <class IO, class P> void traits_io(IO &io, P &p) {
    io(p.valence_sensitivity, p.arousal_sensitivity, p.half_life, p.agency, p.affiliation,
       p.caution, p.social_susceptibility);
}
template <class IO, class B> void body_io(IO &io, B &b) {
    auto &p = b.profile;
    io(p.resting, p.sensitivity, p.onset, p.recovery, p.strain, p.physical, p.coupling, b.acute,
       b.strain, b.peak, b.demand, b.time, b.exertion);
}
template <class IO, class T> void sample_io(IO &io, T &s) {
    io(s.time, s.context, s.excess, s.independent, s.contaminated, s.followup);
}
template <class IO, class T> void event_io(IO &io, T &e) {
    io(e.time, e.label, e.valence, e.arousal, e.outcome, e.control, e.uncertainty, e.danger,
       e.weight, e.stimulus);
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

Preferences Preferences::restore(std::string_view bytes) {
    Reader in(bytes, "SP01");
    double rate;
    in(rate);
    const auto count = in.number((1ULL << 53) - 1);
    check(in.data.size() % 8 == 0);
    Preferences p(in.data.size() / 8, rate);
    p.observations = count;
    double mass = 0;
    bool observed = false;
    for (double &n : p.weights) {
        in(n);
        check(n >= 0 && n <= count);
        mass += n;
        observed |= n >= 1;
    }
    check(mass <= count && (!count || observed));
    return p;
}

std::string Character::save() const {
    Writer out{"SC02"};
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
    out.number(history.size());
    for (auto &e : history) {
        event_io(out, e);
        out(e.consequence, e.location, e.other_id);
    }
    out.number(received.size());
    for (auto &key : received)
        out(key);
    out.number(traces.size());
    for (auto &t : traces)
        out(t.key, t.time, t.amount, t.impact, t.evidence, t.feeling, t.location, t.other_id);
    for (auto list : {&places, &relationships}) {
        out.number(list->size());
        for (auto &t : *list)
            out(t.key, t.time, t.amount, t.impact);
    }
    for (auto &channel : beliefs) {
        out.number(channel.size());
        for (auto &[key, e] : channel) {
            out(key, e.adverse, e.support);
            out.number(e.observations);
        }
    }
    return out.finish();
}

Character Character::restore(std::string_view bytes) {
    const bool legacy = bytes.starts_with("SC01");
    Reader in(bytes, legacy ? "SC01" : "SC02");
    std::string id;
    Personality traits;
    bool enabled, has_body, has_pending;
    in(id, enabled);
    bool outcomes = true;
    if (!legacy)
        in(outcomes);
    auto cap = in.number(), count = in.number();
    traits_io(in, traits);
    Character c(std::move(id), traits, enabled, cap, {}, outcomes);
    c.count = count;
    auto &e = c.emotion;
    in(c.time, e.valence, e.arousal, e.fear, e.anger, e.distress, c.social_time, c.social_load,
       c.body_context, c.last_sample, has_body);
    check(std::abs(e.valence) <= 1);
    for (double x : {e.arousal, e.fear, e.anger, e.distress, c.social_load})
        check(x >= 0 && x <= 1);
    if (has_body) {
        auto &b = c.physiology.emplace();
        body_io(in, b);
        validate(b.profile);
        for (double x : {b.acute, b.strain, b.peak, b.demand, b.exertion.value_or(0)})
            check(x >= 0 && x <= 1);
    }
    in(has_pending);
    auto read_sample = [&](Measurement &s) {
        sample_io(in, s);
        check(has_body && c.last_sample && s.time <= *c.last_sample && s.independent &&
              !s.contaminated && !s.followup && valid_context(s.context) && s.excess >= .05 &&
              s.excess <= 1);
    };
    if (has_pending) {
        read_sample(c.pending.emplace());
        check(c.pending->time == *c.last_sample);
    }
    for (auto n = in.number(has_body ? 64 : 0); n; --n)
        read_sample(c.samples.emplace_back());
    const auto bound = cap ? cap : UINT64_MAX;
    const auto retained = std::min(count, bound);
    check(in.number() == retained);
    for (auto n = retained; n; --n) {
        auto &event = c.history.emplace_back();
        event_io(in, event);
        if (!legacy)
            in(event.consequence, event.location, event.other_id);
        check(c.time && event.time <= *c.time);
        validate(event);
    }
    for (auto n = in.number(bound); n; --n)
        in(c.received.emplace_back());
    for (auto n = in.number(retained); n; --n) {
        auto &t = c.traces.emplace_back();
        in(t.key, t.time, t.amount, t.impact);
        if (legacy) {
            t.feeling = t.impact; // SC01 only recorded emotional valence.
            t.impact = 0;
        } else
            in(t.evidence, t.feeling, t.location, t.other_id);
        check(!t.key.empty() && c.time && t.time <= *c.time && std::abs(t.impact) <= t.evidence &&
              t.evidence <= t.amount && std::abs(t.feeling) <= t.amount);
    }
    for (auto list : {&c.places, &c.relationships}) {
        uint64_t maximum = list == &c.places ? 32 : 64;
        for (auto n = in.number(std::min(bound, maximum)); n; --n) {
            auto &t = list->emplace_back();
            in(t.key, t.time, t.amount, t.impact);
            check((list == &c.places ? valid_context(t.key) : !t.key.empty()) && t.amount >= 0);
        }
    }
    for (auto &channel : c.beliefs) {
        for (auto n = in.number(); n; --n) {
            std::string key;
            Expectation value;
            in(key, value.adverse, value.support);
            value.observations = in.number();
            check(!key.empty() && value.consistent() &&
                  channel.emplace(std::move(key), value).second);
        }
    }
    check(in.data.empty());
    return c;
}
} // namespace semblance
