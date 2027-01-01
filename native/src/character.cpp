#include "internal.hpp"
#include <limits>
namespace semblance {
using namespace detail;

void Character::validate(const Experience &e) {
    if (e.source) {
        const auto &source = *e.source;
        if (source.signal)
            validate_signal(*source.signal);
        require((source.signal || source.prior) && (!source.prior || source.prior->consistent()) &&
                    (!source.implicit_support ||
                     (source.prior && source.prior->support == source.prior->observations)),
                "Invalid retained experience source");
    }
    require(!e.label.empty() && std::isfinite(e.valence) && std::isfinite(e.arousal) &&
            valid(e.control) && valid(e.uncertainty) && valid(e.danger) && e.weight > 0 &&
            e.weight <= 1 && std::abs(e.stimulus.value_or(0)) <= 1 &&
            std::abs(e.consequence.value_or(0)) <= 1 && !(e.outcome && e.consequence));
}

Character::Character(std::string id, Personality p, bool learn, size_t n,
                     std::optional<Profile> body, bool outcomes, size_t relationship_limit,
                     bool adaptation)
    : identity(std::move(id)), personality(p), learning(learn), recall_outcomes(outcomes),
      adapting(adaptation), limit(n), capacity(relationship_limit) {
    require(capacity && capacity <= relationship_capacity);
    require(limit <= size_t(std::numeric_limits<std::ptrdiff_t>::max()),
            "Memory limit exceeds the portable snapshot range");
    require(std::isfinite(p.valence_sensitivity) && p.valence_sensitivity >= 0 &&
            std::isfinite(p.arousal_sensitivity) && p.arousal_sensitivity >= 0 &&
            std::isfinite(p.half_life) && p.half_life > 0 && valid(p.agency) &&
            valid(p.affiliation) && valid(p.caution) && valid(p.social_susceptibility));
    if (body) {
        validate(*body);
        physiology.emplace().profile = *body;
    }
}

CharacterState Character::inspect() const {
    CharacterState state;
    state.character_id = identity;
    state.personality = personality;
    state.time = time;
    state.emotion = emotion;
    state.physiology = physiology;
    state.body_context = body_context;
    state.pending = pending;
    state.last_sample = last_sample;
    state.learning = learning;
    state.recall_outcomes = recall_outcomes;
    state.experience_count = count;
    state.retained = history.size();
    state.memory_limit = limit;
    if (!history.empty())
        state.latest = history.back();
    for (const auto &t : places)
        state.contexts.push_back(t.key);
    state.goals = objectives;
    state.relationships = people;
    state.relationship_limit = capacity;
    state.last_interaction = last_interaction;
    state.last_signal = social_time;
    for (bool witnessed : {false, true})
        for (const auto &[key, value] : beliefs[witnessed])
            state.expectations.emplace(std::pair{key, witnessed}, value);
    state.adaptation_enabled = adapting;
    state.adaptation_time = adaptation_time;
    state.last_adaptation_id = last_id;
    const auto now = std::max(adaptation_time, time.value_or(0));
    state.adaptations.reserve(responses.size());
    for (const auto &t : responses)
        state.adaptations.push_back(adaptation_at(t.label, now));
    return state;
}

Emotion Character::emotion_at(double now, double rate) const {
    require(std::isfinite(now) && valid(rate) && (!time || now >= *time) &&
                ((!adapting && !last_id) || now >= adaptation_time),
            "Expected chronological simulation time and recovery rate in [0, 1]");
    if (!time || now == *time || rate == 0)
        return emotion;
    double r = decay((now - *time) * rate, personality.half_life);
    return {emotion.valence * r, emotion.arousal * r, emotion.fear * r, emotion.anger * r,
            emotion.distress * r};
}

void Character::advance(double now, double rate, double demand, std::optional<double> body_demand,
                        std::optional<double> exertion) {
    require(valid(demand));
    auto next = emotion_at(now, rate);
    advance_body(now, body_demand.value_or(demand), exertion);
    const auto &p = personality;
    constexpr double demand_half_life = 12;
    constexpr double valence_load = .45, max_valence_load = .8, arousal_load = .85;
    constexpr double fear_load = .22, fear_vulnerability = .55;
    constexpr double distress_load = .18, distress_vulnerability = .52;
    double drive = demand * p.arousal_sensitivity / demand_half_life;
    if (drive && time && now > *time) {
        double total = rate / p.half_life + drive;
        double keep = std::pow(.5, (now - *time) * total);
        double load = (1 - keep) * drive / total;
        double vulnerability = (1 + p.caution - p.agency) / 2;
        next.valence = emotion.valence * keep -
                       load * std::min(max_valence_load, valence_load * p.valence_sensitivity);
        next.arousal = emotion.arousal * keep + load * arousal_load;
        next.fear = emotion.fear * keep + load * (fear_load + fear_vulnerability * vulnerability);
        next.distress = emotion.distress * keep +
                        load * (distress_load + distress_vulnerability * vulnerability);
    }
    emotion = next;
    time = now;
}

Appraisal Character::appraise(const Experience &e, const Expectation &prior, double mass,
                              double impact, double evidence, double feeling) {
    constexpr double cue_control = .65, agency_control = .35, harm_penalty = .2;
    constexpr double cue_uncertainty = .5, prior_uncertainty = .3, novelty_uncertainty = .2;
    constexpr double caution_effect = .4, prior_danger = .5, remembered_danger = .35;
    double familiarity = mass / (1 + mass);
    double remembered = (impact + feeling / (1 + mass)) / (1 + evidence);
    double control = unit(cue_control * e.control + agency_control * personality.agency -
                          harm_penalty * (impact / (1 + evidence)));
    double uncertainty = unit(cue_uncertainty * e.uncertainty +
                              prior_uncertainty * prior.uncertainty() * std::sqrt(12.) +
                              novelty_uncertainty * (1 - familiarity));
    if (physiology) {
        const double stimulus = stimulus_for(e);
        double load = .5 * (physiology->acute + physiology->strain);
        double shift = physiology->profile.coupling * stimulus * load * (1 - control);
        control = unit(control - shift);
        uncertainty = unit(uncertainty + shift);
        if (stimulus) {
            body_context = e.label;
            cue(stimulus, familiarity, measurement_prior(response_prefix + e.label).influence());
        }
    }
    double cue_danger = e.danger;
    if (const auto *trace = adapting ? response(e.label) : nullptr)
        cue_danger = adjusted(cue_danger, trace->tendency * trace->retention(e.time));
    double danger = unit(cue_danger * (1 + caution_effect * (personality.caution - control) +
                                       prior_danger * (prior.probability() - .5)) +
                         remembered_danger * remembered);
    return {control,
            uncertainty,
            familiarity,
            remembered,
            danger,
            evidence / (1 + evidence),
            -impact / (1 + evidence)};
}

Emotion Character::record(const Experience &e, const Expectation &prior, Appraisal *a,
                          bool use_memory) {
    validate(e);
    require(count != UINT64_MAX, "Experience count limit reached");
    auto state = emotion_at(e.time);
    if (e.adaptation_id)
        require(adapting && identifier(e.label) && e.adaptation_id > last_id &&
                    e.adaptation_id <= detail::max_count && !e.consequence &&
                    !(e.source && e.source->signal),
                "Expected enabled adaptation with an increasing ID and no signed consequence or "
                "social signal");
    else if (learning && e.outcome)
        require(expectation(e.label).observations < detail::max_count,
                "Observation count limit reached");
    auto trace = std::find_if(trace_order.begin(), trace_order.end(), [&](size_t slot) {
        const auto &t = traces[slot];
        return t.key == e.label && t.location == e.location && t.other_id == e.other_id;
    });
    double mass = 0, impact = 0, evidence = 0, feeling = 0;
    if (trace != trace_order.end()) {
        const auto &t = traces[*trace];
        constexpr double trace_half_life = 120;
        const double retained = decay(e.time - t.time, trace_half_life);
        mass = t.amount * retained;
        impact = t.impact * retained;
        evidence = t.evidence * retained;
        feeling = t.feeling * retained;
    }
    if (physiology)
        advance_body(e.time);
    if (a) {
        bool outcomes = use_memory && recall_outcomes;
        *a = appraise(e, prior, use_memory ? mass : 0, outcomes ? impact : 0,
                      outcomes ? evidence : 0, outcomes ? feeling : 0);
    } else if (physiology)
        cue(stimulus_for(e), 0, 0);

    constexpr double prior_gain = .4, response_rate = .4;
    double scale = learning ? 1 + prior_gain * (prior.probability() - .5) : 1;
    scale *= e.weight;
    double gain = a ? a->gain() : 1;
    state.valence = std::clamp(
        state.valence + e.valence * personality.valence_sensitivity * (scale * gain), -1., 1.);
    if (a && e.arousal > 0)
        gain = a->gain(true);
    double impulse = e.arousal * personality.arousal_sensitivity * (scale * gain);
    if (impulse > 0)
        impulse = std::min(1., impulse) * (1 - state.arousal);
    state.arousal = unit(state.arousal + impulse);
    if (a) {
        double negative = std::max(0., -state.valence), blend = response_rate * e.weight;
        state.fear = (1 - blend) * state.fear +
                     blend * a->danger * (1 - a->control + state.arousal + a->uncertainty) / 3;
        state.anger = (1 - blend) * state.anger + blend * negative * a->control * state.arousal;
        state.distress = (1 - blend) * state.distress + blend * negative * (1 - a->control);
    }
    auto value = e.consequence;
    if (e.adaptation_id)
        adapt(e.label, e.adaptation_id, e.time, e.weight, e.outcome);
    if (e.outcome && !e.adaptation_id) {
        if (learning)
            learn(e.label, *e.outcome);
        else
            value = *e.outcome ? -1. : 0.;
    } else if (!value && e.valence)
        feeling -= e.weight * std::clamp(e.valence, -1., 1.);
    if (value) {
        impact -= e.weight * *value;
        evidence += e.weight;
    }
    // Reorder trace indices to avoid copying context strings
    if (trace == trace_order.end()) {
        if (limit && traces.size() == limit)
            trace = trace_order.begin();
        else {
            trace = trace_order.insert(trace_order.end(), traces.size());
            traces.emplace_back();
        }
        auto &entry = traces[*trace];
        entry.key = e.label;
        entry.location = e.location;
        entry.other_id = e.other_id;
    }
    auto &next = traces[*trace];
    next.time = e.time;
    next.amount = mass + e.weight;
    next.impact = impact;
    next.evidence = evidence;
    next.feeling = feeling;
    std::rotate(trace, trace + 1, trace_order.end());
    history.push_back(e); // The input may alias the event about to be evicted
    if (e.source)
        history.back().source = std::make_shared<const ExperienceSource>(*e.source);
    if (limit && history.size() > limit)
        history.pop_front();
    ++count;
    time = history.back().time;
    emotion = state;
    return emotion;
}

Emotion Character::observe(const Experience &e) {
    const auto prior =
        learning && e.source && e.source->prior ? *e.source->prior : expectation(e.label);
    return record(e, prior, nullptr, false);
}

Decision Character::respond(const Experience &e, bool use_memory,
                            std::optional<Expectation> external) {
    require(!external || external->consistent());
    const auto prior = learning && external                      ? *external
                       : learning && e.source && e.source->prior ? *e.source->prior
                                                                 : expectation(e.label);
    Appraisal appraisal;
    const auto state = record(e, prior, &appraisal, use_memory);
    if (learning && external) {
        auto &source = history.back().source;
        source = std::make_shared<const ExperienceSource>(
            ExperienceSource{source ? source->signal : std::nullopt, external});
    }
    return tendencies(appraisal, state);
}

Decision Character::respond_choice(const Experience &event, OutcomeLearner &learner,
                                   double influence) {
    require(influence >= 0 && influence <= 1);
    if (!learning) {
        require(std::ranges::find(learner.choices, event.label) != learner.choices.end());
        return respond(event);
    }
    learner.validate_context(event.location);
    learner.validate_record(event.label, event.consequence);
    const auto forecast = learner.forecast(event.location, learner.choices, false);
    const double prior = forecast.probabilities.at(event.label);
    auto decision = respond(event);
    // The response may have evicted the original event
    const auto &recorded = history.back();
    learner.commit(recorded.label, recorded.consequence, recorded.location);
    decision.initiative = (1 - influence) * decision.initiative + influence * prior;
    return decision;
}

} // namespace semblance
