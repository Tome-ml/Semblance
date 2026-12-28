#include <semblance/semblance.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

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
        if constexpr (std::endian::native == std::endian::little)
            data.append(reinterpret_cast<const char *>(&n), sizeof(n));
        else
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
        if constexpr (std::endian::native == std::endian::little)
            std::memcpy(&n, data.data(), sizeof(n));
        else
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
template <class IO, class E> void evidence_io(IO &io, E &e) {
    io(e.exposure, e.reliability, e.reliability_weight, e.benefit, e.benefit_weight, e.harm,
       e.harm_weight);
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

std::string OutcomeLearner::save() const {
    Writer out{"SO01"};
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

OutcomeLearner OutcomeLearner::restore(std::string_view data) {
    Reader in(data, "SO01");
    auto limit = in.number(SIZE_MAX);
    bool decay;
    in(decay);
    auto token = in.number((1ULL << 53) - 1);
    std::vector<std::string> choices;
    for (auto n = in.number(in.data.size() / 8); n; --n)
        in(choices.emplace_back());
    OutcomeLearner model(std::move(choices), limit, decay);
    model.token = token;
    std::map<uint64_t, uint64_t> clocks;
    std::vector<uint64_t> visits;
    using Entry = std::pair<std::string_view, uint64_t>;
    std::vector<Entry> incoming;
    for (auto n = in.number(limit); n; --n) {
        std::string name;
        in(name);
        auto [context, inserted] = model.contexts.try_emplace(std::move(name));
        check(inserted);
        auto &s = context->second;
        in(s.previous, s.feedback);
        s.n = in.number(token);
        check(s.n > 0 && std::abs(s.feedback.value_or(0)) <= 1);
        s.repeats = in.number(s.n - 1);
        s.run = in.number(s.repeats + 1);
        s.token = in.number(token);
        check(s.run && s.token >= s.n && clocks.emplace(s.token, s.n).second);
        uint64_t remaining = s.n, repeated = s.repeats;
        visits.clear();
        incoming.clear();
        for (auto count = in.number(model.choices.size()); count; --count) {
            std::string key;
            in(key);
            check(std::ranges::find(model.choices, key) != model.choices.end());
            auto [trace, fresh] = s.traces.try_emplace(key);
            check(fresh);
            auto &t = trace->second;
            in(t.support, t.gain, t.losses, t.harm, t.latest);
            t.count = in.number(remaining);
            t.when = in.number(s.n);
            check(t.count && t.count <= t.when);
            visits.push_back(t.when);
            remaining -= t.count;
            auto outgoing = t.count - (key == s.previous);
            check(t.harm >= 0 && t.harm <= t.losses && t.losses <= t.support &&
                  t.support <= model.max_support(outgoing) && t.gain >= 0 && t.gain <= t.support &&
                  (t.latest ? t.support >= 1 && std::abs(*t.latest) <= 1 && -t.harm <= *t.latest &&
                                  *t.latest <= t.gain
                            : t.support == 0) &&
                  (decay || (std::trunc(t.support) == t.support &&
                             std::trunc(t.losses) == t.losses && t.gain <= t.support - t.losses)));
            for (auto m = in.number(model.choices.size()); m; --m) {
                std::string next;
                in(next);
                auto weight = in.number(outgoing);
                check(weight && t.transitions.emplace(next, weight).second);
                outgoing -= weight;
                if (next == key) {
                    check(weight <= repeated);
                    repeated -= weight;
                }
            }
            check(!outgoing);
        }
        std::ranges::sort(visits);
        check(std::ranges::adjacent_find(visits) == visits.end());
        auto previous = s.traces.find(s.previous);
        check(!remaining && !repeated && previous != s.traces.end() &&
              previous->second.when == s.n);
        const auto &row = previous->second.transitions;
        check(s.run == 1 || (row.contains(s.previous) && row.at(s.previous) >= s.run - 1));
        for (const auto &[key, t] : s.traces)
            incoming.emplace_back(key, t.count);
        for (const auto &[key, t] : s.traces)
            for (const auto &[next, weight] : t.transitions) {
                auto it = std::ranges::lower_bound(incoming, next, {}, &Entry::first);
                check(it != incoming.end() && it->first == next && weight <= it->second);
                it->second -= weight;
            }
    }
    check(!token || clocks.contains(token));
    uint64_t observations = 0;
    for (const auto &[id, count] : clocks) {
        check(count <= id - observations);
        observations += count;
    }
    std::map<const Trace *, uint64_t> unresolved;
    for (auto n = in.number(limit); n; --n) {
        auto id = in.number(token);
        std::string name, key;
        in(name, key);
        check(id && model.contexts.contains(name) &&
              (model.pending.empty() || id > model.pending.rbegin()->first));
        const auto &s = model.contexts.at(name);
        if (id == s.token)
            check(key == s.previous && !s.feedback);
        else {
            check(id < s.token && !clocks.contains(id) && s.traces.contains(key));
            const auto &t = s.traces.at(key);
            auto outgoing = t.count - (key == s.previous);
            auto pending = ++unresolved[&t];
            check(id <= s.token - (s.n - t.when) && pending <= outgoing &&
                  t.support <= model.max_support(outgoing - pending));
        }
        model.pending.emplace_hint(model.pending.end(), id,
                                   std::pair{std::move(name), std::move(key)});
    }
    check(in.data.empty());
    return model;
}

std::string Character::save() const {
    const bool adaptive = adapting || last_id;
    const bool social = adaptive || last_interaction || capacity != social_limit;
    Writer out{adaptive ? "SC05" : social ? "SC04" : "SC03"};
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
        if (adaptive)
            out.number(e.adaptation_id);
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
    for (auto &channel : beliefs) {
        out.number(channel.size());
        for (auto &[key, e] : channel) {
            out(key, e.adverse, e.support);
            out.number(e.observations);
        }
    }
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
        // Pending cues alone can have separate exposure and evidence times
        for (const auto &t : responses)
            if (t.pending && t.observations)
                out.put(t.learned_at);
    }
    return out.finish();
}

Character Character::restore(std::string_view bytes) {
    const bool legacy = bytes.starts_with("SC01");
    const bool adaptive = bytes.starts_with("SC05");
    const bool social = adaptive || bytes.starts_with("SC04");
    const bool has_goals = social || bytes.starts_with("SC03");
    Reader in(bytes, adaptive    ? "SC05"
                     : social    ? "SC04"
                     : legacy    ? "SC01"
                     : has_goals ? "SC03"
                                 : "SC02");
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
    uint64_t first = 0, latest = 0;
    for (auto n = retained; n; --n) {
        auto &event = c.history.emplace_back();
        event_io(in, event);
        if (!legacy)
            in(event.consequence, event.location, event.other_id);
        check(c.time && event.time <= *c.time &&
              (c.history.size() == 1 || event.time >= c.history[c.history.size() - 2].time));
        validate(event);
        if (adaptive) {
            event.adaptation_id = in.number(max_id);
            if (event.adaptation_id) {
                check(event.adaptation_id > latest && identifier(event.label) && event.time >= 0 &&
                      !event.consequence);
                if (!first)
                    first = event.adaptation_id;
                latest = event.adaptation_id;
            }
        }
    }
    std::unordered_set<std::string_view> ids;
    for (auto n = in.number(bound); n; --n) {
        auto &key = c.received.emplace_back();
        in(key);
        check(!key.empty() && ids.insert(key).second);
    }
    if (c.social_time)
        check(c.time && *c.social_time <= *c.time && c.social_load >= .01 && count &&
              !c.received.empty());
    else
        check(!c.social_load);
    ids.clear();
    for (auto n = in.number(retained); n; --n) {
        c.trace_order.push_back(c.traces.size());
        auto &t = c.traces.emplace_back();
        in(t.key, t.time, t.amount, t.impact);
        if (legacy) {
            t.feeling = t.impact; // SC01 only recorded emotional valence
            t.impact = 0;
        } else
            in(t.evidence, t.feeling, t.location, t.other_id);
        check(!t.key.empty() && c.time && t.time <= *c.time && std::abs(t.impact) <= t.evidence &&
              t.evidence <= t.amount && std::abs(t.feeling) <= t.amount);
    }
    for (auto list : {&c.places, &c.signals}) {
        uint64_t maximum = list == &c.places ? 32 : 64;
        for (auto n = in.number(std::min(bound, maximum)); n; --n) {
            auto &t = list->emplace_back();
            in(t.key, t.time, t.amount, t.impact);
            if (list == &c.places)
                check(valid_context(t.key) && t.amount >= 0);
            else
                check(!t.key.empty() && t.key != c.identity && ids.insert(t.key).second &&
                      c.social_time && t.time <= *c.social_time && t.amount > 0 &&
                      std::abs(t.impact) <= t.amount &&
                      (list->size() == 1 || t.time >= (*list)[list->size() - 2].time));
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
    if (has_goals) {
        const auto size = in.number(goal_limit);
        c.objectives.reserve(size);
        for (auto n = size; n; --n) {
            Goal goal;
            in(goal.name, goal.priority, goal.motivation, goal.progress, goal.active);
            c.set_goal(std::move(goal));
        }
    }
    if (social) {
        c.capacity = in.number(social_limit);
        in(c.last_interaction);
        auto recent = in.number(social_limit);
        check(c.capacity && (!recent || identifier(c.identity)) &&
              c.last_interaction.has_value() == bool(recent) &&
              c.last_interaction.value_or(0) >= 0);
        c.interactions.reserve(recent);
        for (auto n = recent; n; --n) {
            std::string key;
            in(key);
            check(identifier(key) &&
                  std::ranges::find(c.interactions, key) == c.interactions.end());
            c.interactions.push_back(std::move(key));
        }
        const auto size = in.number(c.capacity);
        check(size <= recent);
        c.people.reserve(size);
        double previous = 0;
        uint64_t total = 0;
        constexpr uint64_t maximum = (1ULL << 53) - 1;
        for (auto n = size; n; --n) {
            Relationship r;
            in(r.other_id, r.last_time.emplace(), r.last_witnessed_recipient);
            check(identifier(r.other_id) && r.other_id != c.identity &&
                  !c.find_person(r.other_id) && previous <= *r.last_time &&
                  *r.last_time <= *c.last_interaction);
            previous = *r.last_time;
            for (auto channel : {&r.direct, &r.witnessed}) {
                auto &a = *channel;
                a.count = in.number(maximum);
                evidence_io(in, a);
                check(a.exposure >= 0 && a.exposure <= a.count &&
                      bool(a.exposure) == bool(a.count) && a.reliability >= 0 &&
                      a.reliability <= a.reliability_weight &&
                      std::abs(a.benefit) <= a.benefit_weight && a.harm >= 0 &&
                      a.harm <= a.harm_weight);
                double partial = 0;
                for (double w : {a.reliability_weight, a.benefit_weight, a.harm_weight}) {
                    check(w <= a.exposure);
                    if (!w || w == a.exposure)
                        continue;
                    // Each reported or omitted observation weighs at most one
                    const double upper = w + (a.count - std::ceil(w));
                    const double rounding =
                        a.count > 2 ? a.count * a.exposure * std::numeric_limits<double>::epsilon()
                                    : 0;
                    check(w <= a.count - 1 && a.exposure <= upper + rounding);
                    if (a.count == 2) {
                        check(!partial || w == partial || w + partial == a.exposure);
                        partial = w;
                    }
                }
            }
            auto observations = r.direct.count + r.witnessed.count;
            check(observations && observations <= maximum &&
                  bool(r.witnessed.count) == r.last_witnessed_recipient.has_value());
            if (auto &target = r.last_witnessed_recipient)
                check(identifier(*target) && *target != r.other_id && *target != c.identity);
            total += observations;
            c.people.push_back(std::move(r));
        }
        if (recent < social_limit)
            check(total <= recent);
        if (size == c.capacity || (total && total == recent && recent < social_limit))
            check(previous == *c.last_interaction);
    }
    if (adaptive) {
        in(c.adapting, c.adaptation_time);
        c.last_id = in.number(max_id);
        check(c.adaptation_time >= 0 && latest <= c.last_id &&
              (c.last_id ? count > 0 : c.adapting && c.adaptation_time == 0));
        if (latest || count == retained)
            check(latest == c.last_id);
        const auto size = in.number(adaptation_limit);
        c.responses.reserve(size);
        double previous = 0;
        uint64_t total = 0, greatest = 0;
        for (auto n = size; n; --n) {
            ResponseTrace t;
            in(t.label, t.time, t.tendency, t.pending);
            t.event_id = in.number(c.last_id);
            t.observations = in.number(t.event_id);
            check(identifier(t.label) && !c.response(t.label) && t.event_id &&
                  std::ranges::find(c.responses, t.event_id, &ResponseTrace::event_id) ==
                      c.responses.end());
            check(t.time >= previous && t.time <= c.adaptation_time && t.pending >= 0 &&
                  t.pending <= 1 && (t.observations || t.pending) &&
                  t.observations + bool(t.pending) <= t.event_id && std::abs(t.tendency) <= 1 &&
                  std::abs(t.tendency) <=
                      1 - std::pow(.75, double(t.observations)) + (t.observations ? 1e-15 : 0));
            if (t.pending)
                check(c.time && t.time <= *c.time && t.event_id > greatest);
            greatest = std::max(greatest, t.event_id);
            t.learned_at = t.time;
            total += t.observations + bool(t.pending);
            previous = t.time;
            c.responses.push_back(std::move(t));
        }
        check(total <= count && total <= c.last_id);
        if (size == adaptation_limit || total == c.last_id || total == count)
            check(previous == c.adaptation_time && greatest == c.last_id);
        if (!in.data.empty())
            for (auto &t : c.responses)
                if (t.pending && t.observations) {
                    in(t.learned_at);
                    check(t.learned_at >= 0 && t.learned_at <= t.time);
                }
        for (auto &event : c.history)
            check(!event.adaptation_id || event.time <= c.adaptation_time);
        uint64_t missing = 0;
        for (const auto &t : c.responses) {
            uint64_t prefix = 0, matches = 0;
            for (const auto &other : c.responses)
                if (other.event_id <= t.event_id)
                    prefix += other.observations + bool(other.pending);
            check(prefix <= t.event_id);
            bool found = false;
            const Experience *evidence = nullptr;
            for (const auto &event : c.history) {
                if (!event.adaptation_id)
                    continue;
                if (event.label == t.label) {
                    check(event.adaptation_id <= t.event_id);
                    ++matches;
                    if (t.pending && t.observations && event.adaptation_id < t.event_id) {
                        if (event.outcome)
                            check(event.time <= t.learned_at);
                        // A later unresolved exposure may have received delayed feedback
                        if (event.time <= t.learned_at)
                            evidence = event.outcome ? &event : nullptr;
                    }
                }
                if (event.adaptation_id != t.event_id)
                    continue;
                found = true;
                check(t.label == event.label && event.time <= t.time);
                if (t.pending)
                    check(!event.outcome && event.time == t.time && t.pending == event.weight);
                if (event.outcome)
                    check(event.time == t.time);
                if (!t.pending)
                    evidence = &event;
            }
            if (evidence) {
                double retained_value = 1;
                if (t.pending && evidence->time != t.learned_at) {
                    // Early SC05 writers folded decay into the pending exposure
                    check(t.learned_at == t.time);
                    retained_value = std::pow(.5, (t.time - evidence->time) / 3600);
                }
                const double step = .25 * evidence->weight;
                const double prior = 1 - std::pow(.75, double(t.observations - 1));
                const double signed_value = evidence->outcome
                                                ? (*evidence->outcome ? t.tendency : -t.tendency)
                                                : std::abs(t.tendency);
                check(std::abs(signed_value - step * retained_value) <=
                      (1 - step) * prior * retained_value +
                          (prior || retained_value < 1 ? 1e-15 : 0));
            }
            if (!found)
                check((!first || t.event_id < first) &&
                      (!t.pending || t.time <= c.history.front().time));
            const auto required = t.observations + bool(t.pending);
            if (required > matches)
                missing += required - matches;
        }
        check(missing <= count - retained);
    }
    check(in.data.empty());
    return c;
}
} // namespace semblance
