#include "internal.hpp"
#include "serialization.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_set>
namespace semblance {
using namespace serialization;
using detail::identifier;
namespace {
struct Reader {
    std::string_view data;
    bool character;
    Reader(std::string_view s, std::string_view magic) : character(magic.starts_with("SC")) {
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
    uint64_t rows(uint64_t maximum = UINT64_MAX, size_t minimum_size = 8) {
        const auto count = number(maximum);
        check(count <= data.size() / minimum_size);
        return count;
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
        const auto text = data.substr(0, n);
        check(!character || detail::utf8(text));
        s = text;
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

void read_source(Reader &in, Experience &e) {
    bool signal, prior;
    in(signal);
    ExperienceSource source;
    if (signal) {
        auto &s = source.signal.emplace();
        std::string expression;
        in(s.time, s.event, s.source, s.recipient, expression, s.intensity, s.use_trust);
        const auto it = std::ranges::find(expressions, expression);
        check(it != expressions.end() && !e.adaptation_id);
        s.expression = Expression(it - expressions.begin());
    }
    in(prior);
    if (prior) {
        auto &p = source.prior.emplace();
        std::optional<double> weight;
        in(p.adverse);
        p.observations = in.number();
        in(weight);
        source.implicit_support = !weight;
        p.support = weight.value_or(double(p.observations));
    }
    if (signal || prior)
        e.source = std::make_shared<const ExperienceSource>(std::move(source));
}
} // namespace
Preferences Preferences::restore(std::string_view bytes) {
    Reader in(bytes, "SP01");
    double rate;
    in(rate);
    const auto count = in.number(detail::max_count);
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

OutcomeLearner OutcomeLearner::restore(std::string_view data) {
    Reader in(data, data.starts_with("SO02") ? "SO02" : "SO01");
    auto limit = in.number(SIZE_MAX);
    bool decay;
    in(decay);
    auto token = in.number(detail::max_count);
    std::vector<std::string> choices;
    for (auto n = in.rows(); n; --n)
        in(choices.emplace_back());
    OutcomeLearner model(std::move(choices), limit, decay, true);
    model.token = token;
    std::map<uint64_t, uint64_t> clocks;
    std::vector<uint64_t> visits, exact_visits;
    using Entry = std::pair<std::string_view, uint64_t>;
    std::vector<Entry> incoming;
    for (auto n = in.rows(limit); n; --n) {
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
        for (auto count = in.rows(model.choices.size()); count; --count) {
            std::string key;
            in(key);
            check(std::ranges::find(model.choices, key) != model.choices.end());
            auto [trace, fresh] = s.traces.try_emplace(std::move(key));
            check(fresh);
            auto &t = trace->second;
            in(t.support, t.gain, t.losses, t.harm, t.latest);
            t.count = in.number(remaining);
            t.when = in.number(s.n);
            check(t.count && t.count <= t.when);
            visits.push_back(t.when);
            remaining -= t.count;
            auto outgoing = t.count - (trace->first == s.previous);
            check(t.harm >= 0 && t.harm <= t.losses && t.losses <= t.support &&
                  t.support <= model.max_support(outgoing) && t.gain >= 0 && t.gain <= t.support &&
                  (t.latest ? t.support >= 1 && std::abs(*t.latest) <= 1 && -t.harm <= *t.latest &&
                                  *t.latest <= t.gain
                            : t.support == 0) &&
                  (decay || (std::trunc(t.support) == t.support &&
                             std::trunc(t.losses) == t.losses && t.gain <= t.support - t.losses)));
            if (t.latest) {
                // The latest outcome keeps unit weight even with decay
                const double slack = decay ? 1e-12 : 0;
                const double loss = *t.latest < 0 ? 1 : 0;
                check(t.losses >= loss &&
                      t.harm <= (t.losses - loss) + std::max(-*t.latest, 0.) + slack &&
                      t.gain <=
                          (t.support - 1) - (t.losses - loss) + std::max(*t.latest, 0.) + slack);
            }
            for (auto m = in.rows(model.choices.size()); m; --m) {
                std::string next;
                in(next);
                auto weight = in.number(outgoing);
                const auto [target, added] = t.transitions.try_emplace(std::move(next), weight);
                check(weight && added);
                outgoing -= weight;
                if (target->first == trace->first) {
                    check(weight <= repeated);
                    repeated -= weight;
                }
            }
            check(!outgoing);
        }
        std::ranges::sort(visits);
        check(std::ranges::adjacent_find(visits) == visits.end());
        const uint64_t last_other = visits.size() > 1 ? visits[visits.size() - 2] : 0;
        check(s.run == s.n - last_other);
        // Local visits match global tokens only in an uninterrupted initial context
        if (s.n == s.token)
            visits.swap(exact_visits);
        auto previous = s.traces.find(s.previous);
        check(!remaining && !repeated && previous != s.traces.end() &&
              previous->second.when == s.n);
        const auto &row = previous->second.transitions;
        check(s.run == 1 || (row.contains(s.previous) && row.at(s.previous) >= s.run - 1));
        for (const auto &[key, t] : s.traces)
            incoming.emplace_back(key, t.count);
        for (const auto &[key, t] : s.traces) {
            bool has_exit = key == s.previous;
            for (const auto &[next, weight] : t.transitions) {
                auto it = std::ranges::lower_bound(incoming, next, {}, &Entry::first);
                check(it != incoming.end() && it->first == next && weight <= it->second);
                it->second -= weight;
                if (!has_exit && s.traces.at(next).when > t.when)
                    has_exit = true;
            }
            check(has_exit);
        }
    }
    uint64_t observations = 0;
    for (const auto &[id, count] : clocks) {
        check(count <= id - observations);
        observations += count;
    }
    check(data.starts_with(model.snapshot_revision()));
    std::map<const Trace *, uint64_t> unresolved;
    for (auto n = in.rows(limit); n; --n) {
        auto id = in.number(token);
        std::string name, key;
        in(name, key);
        const auto context = model.contexts.find(name);
        check(id && context != model.contexts.end() &&
              (model.pending.empty() || id > model.pending.rbegin()->first));
        const auto &s = context->second;
        if (id == s.token)
            check(key == s.previous && !s.feedback);
        else {
            const auto trace = s.traces.find(key);
            check(id < s.token && !clocks.contains(id) && trace != s.traces.end());
            const auto &t = trace->second;
            if (s.n == s.token && id != t.when)
                check(!std::ranges::binary_search(exact_visits, id));
            auto outgoing = t.count - (key == s.previous);
            auto pending = ++unresolved[&t];
            // If every occurrence is pending, the last token must reach the last local visit
            if (pending == t.count)
                check(id >= t.when);
            check(id <= s.token - (s.n - t.when) && pending <= outgoing &&
                  t.support <= model.max_support(outgoing - pending));
        }
        model.pending.emplace_hint(model.pending.end(), id,
                                   std::pair{std::move(name), std::move(key)});
    }
    check(in.data.empty());
    return model;
}

Agent Agent::restore(std::string_view data) {
    const bool history = data.starts_with("AG02");
    Reader in(data, history ? "AG02" : "AG01");
    NamedValues initial;
    Bounds bounds;
    // A name needs a length and at least one byte, followed by a double and a bounds flag
    for (auto n = in.rows(UINT64_MAX, 18); n; --n) {
        auto &[name, value] = initial.emplace_back();
        bool bounded;
        in(name, value, bounded);
        if (bounded) {
            auto &range = bounds[name];
            in(range.first, range.second);
        }
    }
    Agent agent(initial, std::move(bounds), {}, history ? in.number(SIZE_MAX) : 1);
    std::optional<double> cursor;
    size_t count;
    if (history) {
        in(cursor);
        count = in.rows(agent.limit, 18);
        check(agent.limit > 1 || (!count && cursor));
    } else {
        bool observed;
        in(observed);
        count = observed;
    }
    for (size_t i = 0; i < count; ++i) {
        Observation event;
        in(event.label, event.position);
        if (!history) {
            cursor = event.position;
            bool positioned;
            in(positioned);
            check(!positioned || cursor);
            if (!positioned)
                event.position.reset();
        }
        for (auto n = in.rows(UINT64_MAX, 17); n; --n) {
            auto &[key, value] = event.values.emplace_back();
            in(key, value);
        }
        agent.observe(std::move(event));
    }
    check(!agent.cursor || (cursor && *cursor >= *agent.cursor));
    agent.cursor = cursor;
    bool learning;
    in(learning);
    if (learning) {
        agent.model = OutcomeLearner::restore(in.data);
        agent.model->validate_portable();
        agent.model->portable = true;
    } else
        check(in.data.empty());
    return agent;
}

Character Character::restore(std::string_view bytes) {
    const auto magic = bytes.substr(0, 4);
    if (magic.size() != 4 || !magic.starts_with("SC0") || magic[3] < '1' || magic[3] > '7')
        throw std::invalid_argument("Unsupported character snapshot revision (expected SC01-SC07)");
    const int revision = magic[3] - '0';
    Reader in(bytes, magic);
    std::string id;
    Personality traits;
    bool enabled, has_body, has_pending;
    in(id, enabled);
    bool outcomes = true;
    if (revision >= 2)
        in(outcomes);
    check(valid_owner(id));
    auto cap = in.number(std::numeric_limits<std::ptrdiff_t>::max()), count = in.number();
    traits_io(in, traits);
    Character c(std::move(id), traits, enabled, cap, {}, outcomes);
    c.count = count;
    auto &e = c.emotion;
    in(c.time, e.valence, e.arousal, e.fear, e.anger, e.distress, c.social_time, c.social_load,
       c.body_context, c.last_sample, has_body);
    check(std::abs(e.valence) <= 1);
    for (double x : {e.arousal, e.fear, e.anger, e.distress, c.social_load})
        check(x >= 0 && x <= 1);
    check(c.time || !(e.valence || e.arousal || e.fear || e.anger || e.distress));
    check(has_body || (c.body_context.empty() && !c.last_sample));
    if (has_body) {
        auto &b = c.physiology.emplace();
        body_io(in, b);
        validate(b.profile);
        check(b.acute <= b.peak && (b.time || (c.body_context.empty() && !b.peak && !b.strain &&
                                               !b.demand && !b.exertion)));
        for (double x : {b.acute, b.strain, b.peak, b.demand, b.exertion.value_or(0)})
            check(x >= 0 && x <= 1);
    }
    in(has_pending);
    auto read_sample = [&](Measurement &s) {
        sample_io(in, s);
        check(has_body && c.last_sample && s.time <= *c.last_sample && s.independent &&
              !s.contaminated && !s.followup && valid_context(s.context) &&
              s.excess >= detail::minimum_excess && s.excess <= 1);
    };
    if (has_pending) {
        read_sample(c.pending.emplace());
        check(c.pending->time == *c.last_sample);
    }
    std::unordered_set<std::string_view> ids;
    for (auto n = in.rows(has_body ? detail::sample_limit : 0); n; --n) {
        auto &s = c.samples.emplace_back();
        read_sample(s);
        check(ids.insert(s.context).second && c.physiology->time && s.time <= *c.physiology->time);
    }
    if (c.pending) {
        auto it = std::ranges::find(c.samples, c.pending->context, &Measurement::context);
        check(it != c.samples.end() && it->time == c.pending->time &&
              it->excess == c.pending->excess);
    }
    ids.clear();
    if (revision >= 6) {
        bool imported;
        in(imported);
        if (imported) {
            c.import_count = in.number(count);
            c.import_id = in.number(detail::max_count);
            check(c.import_count || c.import_id);
        }
    }
    const auto bound = cap ? cap : UINT64_MAX;
    const auto retained = std::min(count, bound);
    check(in.rows() == retained);
    const auto local = count - c.import_count;
    uint64_t first = 0, latest = c.import_id;
    using Key = std::tuple<std::string_view, std::string_view, std::string_view>;
    struct Visits {
        size_t last = 0, count = 0;
    };
    std::map<Key, Visits> recent_keys;
    for (auto n = retained; n; --n) {
        auto &event = c.history.emplace_back();
        event_io(in, event);
        if (revision >= 2)
            in(event.consequence, event.location, event.other_id);
        check(c.time && event.time <= *c.time &&
              (c.history.size() == 1 || event.time >= c.history[c.history.size() - 2].time));
        auto &visits = recent_keys[{event.label, event.location, event.other_id}];
        visits.last = c.history.size();
        ++visits.count;
        if (revision >= 5) {
            event.adaptation_id = in.number(detail::max_count);
            if (event.adaptation_id) {
                check(identifier(event.label) && event.time >= 0 && !event.consequence);
                if (n <= local) {
                    check(event.adaptation_id > latest);
                    if (!first)
                        first = event.adaptation_id;
                    latest = event.adaptation_id;
                }
            }
        }
        if (revision >= 6)
            read_source(in, event);
        validate(event);
    }
    for (auto n = in.rows(bound); n; --n) {
        auto &key = c.received.emplace_back();
        in(key);
        check(!key.empty() && ids.insert(key).second);
    }
    if (c.social_time)
        check(c.time && *c.social_time <= *c.time &&
              c.social_load >= detail::minimum_signal_weight && count && !c.received.empty());
    else
        check(!c.social_load);
    ids.clear();
    const auto trace_count = in.rows(retained);
    check(trace_count >= recent_keys.size() &&
          trace_count - recent_keys.size() <= count - retained);
    c.traces.reserve(trace_count);
    c.trace_order.reserve(trace_count);
    size_t previous_index = 0;
    for (auto n = trace_count; n; --n) {
        c.trace_order.push_back(c.traces.size());
        auto &t = c.traces.emplace_back();
        in(t.key, t.time, t.amount, t.impact);
        if (revision == 1) {
            t.feeling = t.impact; // SC01 stored valence in the impact field
            t.impact = 0;
        } else
            in(t.evidence, t.feeling, t.location, t.other_id);
        check(!t.key.empty() && c.time && t.time <= *c.time && std::abs(t.impact) <= t.evidence &&
              t.evidence <= t.amount && std::abs(t.feeling) <= t.amount && t.amount > 0 &&
              t.amount <= count &&
              (c.traces.size() == 1 || t.time >= c.traces[c.traces.size() - 2].time));
    }
    // Retained keys must end the trace table in last-use order
    for (const auto &t : c.traces) {
        auto [it, older] = recent_keys.try_emplace(Key{t.key, t.location, t.other_id});
        if (older)
            check(!previous_index && t.time <= c.history.front().time);
        else {
            check(it->second.last > previous_index);
            previous_index = it->second.last;
            const auto &event = c.history[previous_index - 1];
            const auto earlier = count - retained + it->second.count - 1;
            check(t.time == event.time && t.amount >= event.weight &&
                  t.amount <= earlier + event.weight);
            if (event.consequence) {
                check(t.evidence >= event.weight);
                if (!earlier)
                    check(t.impact == -event.weight * *event.consequence);
            } else if (!event.outcome || event.adaptation_id)
                check(t.evidence <= earlier);
            else if (!earlier)
                check((!t.evidence || t.evidence == event.weight) &&
                      t.impact == t.evidence * *event.outcome);
        }
    }
    check(recent_keys.size() == trace_count);
    for (auto list : {&c.places, &c.signals}) {
        ids.clear();
        uint64_t maximum = list == &c.places ? place_limit : cue_limit;
        for (auto n = in.rows(std::min(bound, maximum)); n; --n) {
            auto &t = list->emplace_back();
            in(t.key, t.time, t.amount, t.impact);
            check(ids.insert(t.key).second &&
                  (list->size() == 1 || t.time >= (*list)[list->size() - 2].time));
            if (list == &c.places)
                check(valid_context(t.key) && t.amount >= 0 && t.amount <= 1 && t.impact >= 0 &&
                      t.impact <= 1);
            else
                check(!t.key.empty() && t.key != c.identity && c.social_time &&
                      t.time <= *c.social_time && t.amount > 0 && t.amount <= count &&
                      std::abs(t.impact) <= t.amount);
        }
    }
    auto read_channel = [&](auto &channel) {
        for (auto n = in.rows(); n; --n) {
            std::string key;
            Expectation value;
            in(key, value.adverse, value.support);
            value.observations = in.number();
            check(!key.empty() && value.observations && value.support > 0 && value.consistent() &&
                  channel.emplace(std::move(key), value).second);
        }
    };
    for (auto &channel : c.beliefs)
        read_channel(channel);
    if (revision >= 7) {
        read_channel(c.measurements);
        check(c.separate_measurements());
        for (const auto &[key, _] : c.measurements)
            check(detail::measurement_label(key));
    } else {
        // Earlier formats used the same prior for host outcomes and measurements
        for (const auto &[key, value] : c.beliefs[false])
            if (detail::measurement_label(key))
                c.measurements.emplace(key, value);
    }
    if (revision >= 3) {
        const auto size = in.rows(goal_limit);
        c.objectives.reserve(size);
        for (auto n = size; n; --n) {
            Goal goal;
            in(goal.name, goal.priority, goal.motivation, goal.progress, goal.active);
            c.set_goal(std::move(goal));
        }
    }
    if (revision >= 4) {
        c.capacity = in.number(relationship_capacity);
        in(c.last_interaction);
        auto recent = in.rows(interaction_limit);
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
        const auto size = in.rows(std::min<uint64_t>(c.capacity, recent));
        c.people.reserve(size);
        double previous = 0;
        uint64_t total = 0;
        for (auto n = size; n; --n) {
            Relationship r;
            in(r.other_id, r.last_time.emplace(), r.last_witnessed_recipient);
            check(identifier(r.other_id) && r.other_id != c.identity &&
                  !c.find_person(r.other_id) && previous <= *r.last_time &&
                  *r.last_time <= *c.last_interaction);
            previous = *r.last_time;
            for (auto channel : {&r.direct, &r.witnessed}) {
                auto &a = *channel;
                a.count = in.number(detail::max_count);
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
                    // At least ceil(w) reports are needed when each weighs at most one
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
            check(observations && observations <= detail::max_count &&
                  bool(r.witnessed.count) == r.last_witnessed_recipient.has_value());
            if (auto &target = r.last_witnessed_recipient)
                check(identifier(*target) && *target != r.other_id && *target != c.identity);
            total += observations;
            c.people.push_back(std::move(r));
        }
        if (recent < interaction_limit)
            check(total <= recent);
        if (size == c.capacity || (total && total == recent && recent < interaction_limit))
            check(previous == *c.last_interaction);
    }
    if (revision >= 5) {
        in(c.adapting, c.adaptation_time);
        c.last_id = in.number(detail::max_count);
        check(c.adaptation_time >= 0 && latest <= c.last_id &&
              (c.last_id || ((revision >= 6 || c.adapting) && c.adaptation_time == 0)));
        if (first || local <= retained)
            check(latest == c.last_id);
        const auto size = in.rows(adaptation_limit);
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
                      1 - std::pow(1 - detail::adaptation_rate, double(t.observations)) +
                          (t.observations ? 1e-15 : 0));
            if (t.pending)
                check((t.event_id <= c.import_id || (c.time && t.time <= *c.time)) &&
                      t.event_id > greatest);
            greatest = std::max(greatest, t.event_id);
            t.learned_at = t.time;
            total += t.observations + bool(t.pending);
            previous = t.time;
            c.responses.push_back(std::move(t));
        }
        check(total <= c.last_id && (total <= local || total - local <= c.import_id));
        if (size == adaptation_limit || total == c.last_id || (!c.import_id && total == local))
            check(previous == c.adaptation_time && greatest == c.last_id);
        if (revision >= 6 || !in.data.empty())
            for (auto &t : c.responses)
                if (t.pending && t.observations) {
                    in(t.learned_at);
                    check(t.learned_at >= 0 && t.learned_at <= t.time);
                }
        const auto local_history =
            std::ranges::subrange(c.history.end() - std::min(retained, local), c.history.end());
        for (const auto &event : local_history)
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
            for (const auto &event : local_history) {
                if (!event.adaptation_id)
                    continue;
                if (event.label == t.label) {
                    check(event.adaptation_id <= t.event_id);
                    ++matches;
                    if (t.pending && t.observations && event.adaptation_id < t.event_id) {
                        if (event.outcome)
                            check(event.time <= t.learned_at);
                        // An event without a recorded outcome may have received delayed feedback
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
                    // Early SC05 saves folded decay into the pending cue
                    check(t.learned_at == t.time);
                    retained_value =
                        detail::decay(t.time - evidence->time, detail::adaptation_half_life);
                }
                const double step = detail::adaptation_rate * evidence->weight;
                const double prior =
                    1 - std::pow(1 - detail::adaptation_rate, double(t.observations - 1));
                const double signed_value = evidence->outcome
                                                ? (*evidence->outcome ? t.tendency : -t.tendency)
                                                : std::abs(t.tendency);
                check(std::abs(signed_value - step * retained_value) <=
                      (1 - step) * prior * retained_value +
                          (prior || retained_value < 1 ? 1e-15 : 0));
            }
            if (!found && t.event_id > c.import_id)
                check(!local_history.empty() && (!first || t.event_id < first) &&
                      (!t.pending || t.time <= c.history.front().time));
            const auto required = t.observations + bool(t.pending);
            if (required > matches)
                missing += required - matches;
        }
        const auto lost = local - local_history.size();
        check(missing <= lost || missing - lost <= c.import_id);
    }
    check(revision != 6 || c.import_count || c.import_id ||
          std::ranges::any_of(c.history, [](const auto &e) { return bool(e.source); }));
    check(in.data.empty());
    return c;
}
} // namespace semblance
