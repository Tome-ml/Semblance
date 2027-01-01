#include "internal.hpp"

namespace semblance {
using namespace detail;

namespace {
constexpr double load_half_life = 20, cue_half_life = 120;
constexpr double relationship_prior = 2;
constexpr double agreement_gain = .3, familiarity_discount = .12, trust_gain = .22;
constexpr double prior_effect = .25, conflict_uncertainty = .22;
constexpr double trust_reassurance = .14, trust_control = .12;

struct Cue {
    const char *name;
    double direction, valence, arousal, danger, uncertainty, stimulus;
};
static constexpr std::array<Cue, 3> cues{{{"social alarm", -1, -.16, .20, .55, .7, .55},
                                          {"social reassurance", 1, .12, -.16, 0, .1, -.25},
                                          {"social ambiguity", 0, -.04, .06, .1, 1, .1}}};
} // namespace

namespace detail {
double stimulus_for(const Experience &e) {
    if (e.source && e.source->signal)
        return cues[static_cast<size_t>(e.source->signal->expression)].stimulus * e.weight;
    return e.stimulus.value_or(e.danger);
}
void validate_signal(const SocialSignal &s) {
    require(!s.event.empty() && !s.source.empty() && !s.recipient.empty() && valid(s.intensity) &&
                std::isfinite(s.time) && static_cast<size_t>(s.expression) < cues.size(),
            "Invalid social signal identity, intensity, time or expression");
}
} // namespace detail
double Relationship::familiarity() const {
    const double mass = direct.exposure + witnessed.exposure;
    return mass / (relationship_prior + mass);
}

double Relationship::trust() const {
    const double mass = direct.reliability_weight + witnessed.reliability_weight;
    return (2 * (direct.reliability + witnessed.reliability) - mass) / (relationship_prior + mass);
}

double Relationship::affinity() const {
    return (direct.benefit + witnessed.benefit) /
           (relationship_prior + (direct.benefit_weight + witnessed.benefit_weight));
}

double Relationship::threat() const {
    const double mass = direct.harm_weight + witnessed.harm_weight;
    return (2 * (direct.harm + witnessed.harm) - mass) / (relationship_prior + mass);
}

const Relationship *Character::find_person(std::string_view key) const {
    auto it = std::ranges::find(people, key, &Relationship::other_id);
    return it == people.end() ? nullptr : &*it;
}

Relationship Character::relationship(std::string_view key) const {
    require(identifier(key) && key != identity,
            "Expected a distinct relationship ID (1-64 printable ASCII characters)");
    if (auto r = find_person(key))
        return *r;
    Relationship unknown;
    unknown.other_id = key;
    return unknown;
}

void Character::forget_relationship(std::string_view key) {
    auto it = std::ranges::find(people, key, &Relationship::other_id);
    require(it != people.end());
    people.erase(it);
}

bool Character::interact(const Interaction &e) {
    require(identifier(identity) && identifier(e.event_id) && identifier(e.other_id) &&
            e.other_id != identity &&
            (!e.recipient_id || (identifier(*e.recipient_id) && *e.recipient_id != e.other_id &&
                                 *e.recipient_id != identity)) &&
            std::isfinite(e.time) && e.time >= 0 && valid(e.weight) && e.weight > 0 &&
            std::abs(e.benefit.value_or(0)) <= 1 && valid(e.reliability.value_or(0)) &&
            valid(e.harm.value_or(0)));
    if (std::ranges::find(interactions, e.event_id) != interactions.end())
        return false;
    require(!last_interaction || e.time >= *last_interaction,
            "Interaction precedes relationship history");
    auto it = std::ranges::find(people, e.other_id, &Relationship::other_id);
    if (it == people.end()) {
        if (people.size() == capacity)
            people.erase(people.begin());
        people.emplace_back().other_id = e.other_id;
    } else {
        require(it->direct.count + it->witnessed.count < detail::max_count,
                "Observation count limit reached");
        std::rotate(it, it + 1, people.end());
    }
    auto &r = people.back();
    r.last_time = last_interaction = e.time;
    if (e.recipient_id)
        r.last_witnessed_recipient = e.recipient_id;
    auto &channel = e.recipient_id ? r.witnessed : r.direct;
    ++channel.count;
    channel.exposure += e.weight;
    auto add = [&](std::optional<double> value, double &sum, double &weight) {
        if (value) {
            sum += e.weight * *value;
            weight += e.weight;
        }
    };
    add(e.reliability, channel.reliability, channel.reliability_weight);
    add(e.benefit, channel.benefit, channel.benefit_weight);
    add(e.harm, channel.harm, channel.harm_weight);
    if (interactions.size() == interaction_limit)
        interactions.erase(interactions.begin());
    interactions.push_back(e.event_id);
    return true;
}

std::optional<Decision> Character::receive(const SocialSignal &s, bool use_memory,
                                           std::optional<Expectation> external) {
    validate_signal(s);
    require(!external || external->consistent());
    if (s.recipient != identity || s.source == identity ||
        std::ranges::find(received, s.event) != received.end())
        return {};
    require(count != UINT64_MAX, "Experience count limit reached");
    auto before = emotion_at(s.time);
    if (s.use_trust)
        require(identifier(s.source) && s.time >= last_interaction.value_or(0));
    const auto index = static_cast<size_t>(s.expression);
    const auto &c = cues[index];
    if (limit && received.size() == limit)
        received.pop_front();
    received.push_back(s.event);
    double load = social_load * decay(s.time - social_time.value_or(s.time), load_half_life);
    double susceptibility = personality.social_susceptibility;
    double trust = 0, conflict = 0, strength = 0, balance = 0;
    auto it = use_memory ? std::ranges::find(signals, s.source, &Trace::key) : signals.end();
    if (it != signals.end()) {
        const double retained = decay(s.time - it->time, cue_half_life);
        strength = it->amount * retained;
        balance = it->impact * retained;
        double familiar = strength / (2 + strength),
               agreement = c.direction * balance / (1 + strength);
        conflict = std::max(0., -agreement);
        if (c.direction > 0)
            trust = std::max(0., agreement) * familiar * personality.affiliation;
        susceptibility =
            unit(susceptibility * (1 + agreement_gain * agreement -
                                   familiarity_discount * familiar + trust_gain * trust));
    }
    if (learning && external && c.direction)
        susceptibility =
            unit(susceptibility * (1 - prior_effect * c.direction * external->influence()));
    if (const auto *source = s.use_trust ? find_person(s.source) : nullptr)
        susceptibility = unit(susceptibility * (1 + source->trust()));
    double weight = s.intensity * susceptibility * (1 - load);
    if (weight < minimum_signal_weight)
        return {};
    if (use_memory) {
        if (it != signals.end())
            signals.erase(it);
        if (signals.size() == std::min(cue_limit, limit ? limit : cue_limit))
            signals.pop_front();
        signals.push_back(
            {s.source, s.time, strength + s.intensity, balance + c.direction * s.intensity});
    }
    social_load = load + weight;
    social_time = s.time;
    const double valence =
        c.valence * (1 - std::max(0., c.valence > 0 ? before.valence : -before.valence));
    const double arousal = c.arousal > 0 ? c.arousal : c.arousal * before.arousal;
    const double control = .5 + trust_control * trust * weight;
    const double uncertainty =
        unit(.5 + weight * (c.uncertainty - .5 + conflict_uncertainty * conflict -
                            trust_reassurance * trust));
    // Copy the signal before respond can evict its history entry
    auto source = std::make_shared<const ExperienceSource>(
        ExperienceSource{s, learning ? external : std::nullopt});
    auto decision = respond({s.time,
                             c.name,
                             valence,
                             arousal,
                             {},
                             control,
                             uncertainty,
                             c.danger * weight,
                             weight,
                             c.stimulus * weight,
                             {},
                             {},
                             s.source},
                            use_memory);
    history.back().source = std::move(source);
    return decision;
}
} // namespace semblance
