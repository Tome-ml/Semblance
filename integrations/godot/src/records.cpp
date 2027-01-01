#include "bindings.hpp"

namespace godot::binding {
Dictionary fields(std::initializer_list<std::pair<const char *, Variant>> entries) {
    Dictionary result;
    for (const auto &[name, value] : entries)
        result[name] = value;
    return result;
}

String string(const std::string &s) {
    String result;
    if (s.find('\0') != s.npos || result.parse_utf8(s.data(), s.size()) != OK)
        throw std::invalid_argument("Godot requires UTF-8 text without embedded nulls");
    // Godot strips a leading byte order mark even in an identifier
    return s.starts_with("\xef\xbb\xbf") ? String::chr(0xfeff) + result : result;
}

namespace {
template <class T> Variant value(const std::optional<T> &item) {
    return item ? Variant(*item) : Variant();
}
Variant value(const std::optional<std::string> &item) {
    return item ? Variant(string(*item)) : Variant();
}
PackedStringArray names(const std::vector<std::string> &keys) {
    PackedStringArray result;
    for (const auto &key : keys)
        result.append(string(key));
    return result;
}
Dictionary evidence(const sim::Relationship::Evidence &e) {
    return fields({{"count", e.count},
                   {"exposure", e.exposure},
                   {"benefit", e.benefit},
                   {"benefit_weight", e.benefit_weight},
                   {"reliability", e.reliability},
                   {"reliability_weight", e.reliability_weight},
                   {"harm", e.harm},
                   {"harm_weight", e.harm_weight}});
}
Dictionary measurement(const sim::Measurement &m) {
    return fields({{"time", m.time},
                   {"context", string(m.context)},
                   {"excess", m.excess},
                   {"independent", m.independent},
                   {"contaminated", m.contaminated},
                   {"followup", m.followup}});
}
} // namespace

Dictionary personality(const sim::Personality &p) {
    return fields({{"valence_sensitivity", p.valence_sensitivity},
                   {"arousal_sensitivity", p.arousal_sensitivity},
                   {"half_life", p.half_life},
                   {"agency", p.agency},
                   {"affiliation", p.affiliation},
                   {"caution", p.caution},
                   {"social_susceptibility", p.social_susceptibility}});
}

Dictionary physiology(const sim::Profile &p) {
    return fields({{"resting", p.resting},
                   {"sensitivity", p.sensitivity},
                   {"onset", p.onset},
                   {"recovery", p.recovery},
                   {"strain", p.strain},
                   {"physical", p.physical},
                   {"coupling", p.coupling}});
}

Dictionary emotion(const sim::Emotion &e) {
    return fields({{"valence", e.valence},
                   {"arousal", e.arousal},
                   {"fear", e.fear},
                   {"anger", e.anger},
                   {"distress", e.distress},
                   {"composure", e.composure()}});
}

Dictionary decision(const sim::Decision &d) {
    const auto &a = d.appraisal;
    auto appraisal = fields({{"control", a.control},
                             {"uncertainty", a.uncertainty},
                             {"familiarity", a.familiarity},
                             {"remembered_adversity", a.remembered_adversity},
                             {"danger", a.danger},
                             {"outcome_support", a.outcome_support},
                             {"expected_consequence", a.expected_consequence}});
    return fields({{"appraisal", appraisal},
                   {"emotion", emotion(d.emotion)},
                   {"self_preservation", d.self_preservation},
                   {"cooperation", d.cooperation},
                   {"hesitation", d.hesitation},
                   {"avoidance", d.avoidance},
                   {"withdrawal", d.withdrawal},
                   {"initiative", d.initiative}});
}

Dictionary observation(const sim::Observation &event) {
    Dictionary values;
    for (const auto &[key, x] : event.values)
        values[string(key)] = x;
    return fields(
        {{"label", string(event.label)}, {"values", values}, {"position", value(event.position)}});
}

Dictionary forecast(const sim::Forecast &prediction) {
    Dictionary probabilities, evidence, expected;
    for (const auto &[name, p] : prediction.probabilities) {
        const String choice = string(name);
        probabilities[choice] = p;
        evidence[choice] = prediction.evidence.at(name);
        expected[choice] = value(prediction.expected.at(name));
    }
    return fields({{"probabilities", probabilities},
                   {"expected", expected},
                   {"evidence", evidence},
                   {"observations", prediction.observations},
                   {"previous", value(prediction.previous)},
                   {"feedback", value(prediction.feedback)},
                   {"entropy", prediction.entropy()}});
}

Dictionary preference(const sim::Preference &prediction) {
    PackedFloat64Array probabilities, uncertainty, lower_bound;
    for (size_t i = 0; i < prediction.probabilities.size(); ++i) {
        probabilities.append(prediction.probabilities[i]);
        uncertainty.append(prediction.uncertainty(i));
        lower_bound.append(prediction.majority_lower_bound(i));
    }
    return fields({{"probabilities", probabilities},
                   {"observations", prediction.observations},
                   {"evidence", prediction.evidence},
                   {"uncertainty", uncertainty},
                   {"majority_lower_bound", lower_bound}});
}

Dictionary expectation(const sim::Expectation &e) {
    return fields({{"adverse", e.adverse},
                   {"observations", e.observations},
                   {"support", e.support},
                   {"probability", e.probability()},
                   {"uncertainty", e.uncertainty()},
                   {"influence", e.influence()}});
}

Dictionary relationship(const sim::Relationship &r) {
    return fields({{"other_id", string(r.other_id)},
                   {"last_time", value(r.last_time)},
                   {"last_witnessed_recipient", value(r.last_witnessed_recipient)},
                   {"direct", evidence(r.direct)},
                   {"witnessed", evidence(r.witnessed)},
                   {"trust", r.trust()},
                   {"affinity", r.affinity()},
                   {"familiarity", r.familiarity()},
                   {"threat", r.threat()}});
}

Dictionary adaptation(const sim::Adaptation &a) {
    return fields({{"label", string(a.label)},
                   {"enabled", a.enabled},
                   {"observations", a.observations},
                   {"pending_id", value(a.pending_id)},
                   {"baseline", a.baseline},
                   {"effective", a.effective},
                   {"retention", a.retention},
                   {"tendency", a.tendency},
                   {"contribution", a.contribution()}});
}

Dictionary experience(const sim::Experience &e) {
    auto d = fields({{"label", string(e.label)},
                     {"time", e.time},
                     {"valence", e.valence},
                     {"arousal", e.arousal},
                     {"control", e.control},
                     {"uncertainty", e.uncertainty},
                     {"danger", e.danger},
                     {"weight", e.weight},
                     {"stimulus", value(e.stimulus)},
                     {"outcome", value(e.outcome)},
                     {"consequence", value(e.consequence)},
                     {"location", string(e.location)},
                     {"other_id", string(e.other_id)},
                     {"adaptation_id", e.adaptation_id}});
    if (e.source && e.source->prior)
        d["prior"] = expectation(*e.source->prior);
    if (e.source && e.source->signal) {
        const auto &s = *e.source->signal;
        constexpr const char *expressions[] = {"alarm", "reassurance", "ambiguity"};
        d["signal"] = fields({{"time", s.time},
                              {"event", string(s.event)},
                              {"source", string(s.source)},
                              {"recipient", string(s.recipient)},
                              {"expression", expressions[static_cast<size_t>(s.expression)]},
                              {"intensity", s.intensity},
                              {"use_trust", s.use_trust}});
    }
    return d;
}

Dictionary inspect(const sim::CharacterState &s) {
    if (s.experience_count > INT64_MAX)
        throw std::overflow_error("Experience count exceeds the Godot integer range");
    Array goals, relationships, expectations, adaptations;
    for (const auto &g : s.goals)
        goals.append(fields({{"name", string(g.name)},
                             {"priority", g.priority},
                             {"motivation", g.motivation},
                             {"progress", g.progress},
                             {"active", g.active},
                             {"effective_priority", g.effective_priority()}}));
    for (const auto &r : s.relationships)
        relationships.append(relationship(r));
    for (const auto &[key, e] : s.expectations) {
        auto row = expectation(e);
        row["label"] = string(key.first);
        row["witnessed"] = key.second;
        expectations.append(row);
    }
    for (const auto &a : s.adaptations)
        adaptations.append(adaptation(a));
    Variant body;
    if (s.physiology) {
        const auto &b = *s.physiology;
        body = fields({{"profile", physiology(b.profile)},
                       {"time", value(b.time)},
                       {"acute", b.acute},
                       {"strain", b.strain},
                       {"peak", b.peak},
                       {"demand", b.demand},
                       {"exertion", value(b.exertion)},
                       {"activation", b.activation()},
                       {"recovered", b.recovered()},
                       {"context", string(s.body_context)},
                       {"last_sample", value(s.last_sample)},
                       {"pending", s.pending ? Variant(measurement(*s.pending)) : Variant()}});
    }
    return fields({{"character_id", string(s.character_id)},
                   {"personality", personality(s.personality)},
                   {"time", value(s.time)},
                   {"emotion", emotion(s.emotion)},
                   {"physiology", body},
                   {"learning", s.learning},
                   {"recall_outcomes", s.recall_outcomes},
                   {"experience_count", s.experience_count},
                   {"retained", s.retained},
                   {"memory_limit", s.memory_limit},
                   {"latest", s.latest ? Variant(experience(*s.latest)) : Variant()},
                   {"contexts", names(s.contexts)},
                   {"goals", goals},
                   {"relationships", relationships},
                   {"relationship_limit", s.relationship_limit},
                   {"last_interaction", value(s.last_interaction)},
                   {"last_signal", value(s.last_signal)},
                   {"expectations", expectations},
                   {"adaptation_enabled", s.adaptation_enabled},
                   {"adaptation_time", s.adaptation_time},
                   {"last_adaptation_id", s.last_adaptation_id},
                   {"adaptations", adaptations}});
}

template <class Result> static Dictionary ranking(const Result &result, const Array &scores) {
    PackedStringArray ranked;
    for (const auto &s : result.ranked())
        ranked.append(string(s.name));
    return fields({{"best", value(result.best)},
                   {"scores", scores},
                   {"ranked", ranked},
                   {"excluded", names(result.excluded)}});
}

Dictionary evaluation(const sim::Ranking &result) {
    Array scores;
    for (const auto &s : result.scores)
        scores.append(fields({{"name", string(s.name)},
                              {"score", s.score},
                              {"utility", s.utility},
                              {"learned", s.learned},
                              {"probability", value(s.probability)}}));
    return ranking(result, scores);
}

Dictionary evaluation(const sim::ActionEvaluation &result) {
    Array scores;
    for (const auto &s : result.scores) {
        auto row = fields({{"name", string(s.name)},
                           {"score", s.score},
                           {"bias", s.bias},
                           {"behavioral", s.behavioral()},
                           {"self_preservation", s.self_preservation},
                           {"cooperation", s.cooperation},
                           {"hesitation", s.hesitation},
                           {"avoidance", s.avoidance},
                           {"withdrawal", s.withdrawal},
                           {"initiative", s.initiative},
                           {"learned", s.learned},
                           {"probability", value(s.probability)},
                           {"goal_utility", s.goal_utility},
                           {"social_utility", s.social_utility}});
        if (!s.goals.empty()) {
            Array goals;
            for (const auto &g : s.goals)
                goals.append(fields({{"name", string(g.name)},
                                     {"effective_priority", g.effective_priority},
                                     {"alignment", g.alignment},
                                     {"contribution", g.contribution}}));
            row["goals"] = goals;
        }
        if (s.social) {
            const auto &r = *s.social;
            row["social"] = fields({{"relationship", relationship(r.relationship)},
                                    {"trust", r.trust},
                                    {"affinity", r.affinity},
                                    {"familiarity", r.familiarity},
                                    {"threat", r.threat}});
        }
        scores.append(row);
    }
    return ranking(result, scores);
}
} // namespace godot::binding
