#include "bindings.hpp"

namespace semblance::binding {
using namespace nb::literals;

nb::object Records::mood(const Emotion &e) const {
    return emotion(e.valence, e.arousal, e.fear, e.anger, e.distress);
}
nb::object Records::respond(const Decision &d) const {
    auto &a = d.appraisal;
    return result(appraisal(a.control, a.uncertainty, a.familiarity, a.remembered_adversity,
                            a.danger, a.outcome_support, a.expected_consequence),
                  mood(d.emotion), d.self_preservation, d.cooperation, d.hesitation, d.avoidance,
                  d.withdrawal, d.initiative);
}
nb::object Records::estimate(const Expectation &e, std::optional<bool> implicit) const {
    return api.attr("Expectation")(e.adverse, e.observations,
                                   implicit.value_or(!e.observations) ? nb::none()
                                                                      : nb::cast(e.support));
}
nb::object Records::event(const Experience &e) const {
    nb::object s = nb::none(), p = nb::none();
    if (e.source) {
        if (e.source->signal) {
            auto &v = *e.source->signal;
            constexpr const char *names[] = {"alarm", "reassurance", "ambiguity"};
            s = api.attr("SocialSignal")(v.time, v.event, v.source, v.recipient,
                                         names[size_t(v.expression)], v.intensity, v.use_trust);
        }
        if (e.source->prior)
            p = estimate(*e.source->prior, e.source->implicit_support);
    }
    return api.attr("Experience")(e.time, e.label, e.valence, e.arousal, e.outcome, e.control,
                                  e.uncertainty, e.danger, e.weight, s, p, e.stimulus,
                                  e.consequence, e.location, e.other_id, e.adaptation_id);
}
nb::object Records::relation(const Relationship &r) const {
    auto row = [&](const Relationship::Evidence &e) {
        return evidence(e.count, e.exposure, e.reliability, e.reliability_weight, e.benefit,
                        e.benefit_weight, e.harm, e.harm_weight);
    };
    return api.attr("Relationship")(r.other_id, r.last_time, row(r.direct), row(r.witnessed),
                                    r.last_witnessed_recipient);
}
nb::object Records::adapt(const Adaptation &a) const {
    return api.attr("Adaptation")(a.label, a.observations, a.pending_id, a.tendency, a.retention,
                                  a.baseline, a.effective, a.enabled);
}
nb::tuple Records::goals(const std::vector<Goal> &items) const {
    return records(items, [&](auto &g) {
        return api.attr("Goal")(g.name, g.priority, g.motivation, g.progress, g.active);
    });
}
nb::object Records::measurement(const Measurement &m) const {
    return api.attr("Measurement")(m.time, m.context, m.excess, m.independent, m.contaminated,
                                   m.followup);
}
nb::object Records::body_profile(const Profile &p) const {
    return api.attr("Profile")(p.resting, p.sensitivity, p.onset, p.recovery, p.strain, p.physical,
                               p.coupling);
}
nb::object Records::personality(const Personality &t) const {
    return api.attr("Personality")(t.valence_sensitivity, t.arousal_sensitivity, t.half_life,
                                   t.agency, t.affiliation, t.caution, t.social_susceptibility);
}
nb::object Records::inspect(const Character &c) const {
    auto s = c.inspect();
    nb::object body = nb::none();
    if (s.physiology) {
        auto &b = *s.physiology;
        body =
            api.attr("BodyState")(body_profile(b.profile), b.time, b.activation(), b.acute,
                                  b.strain, b.demand, b.exertion, b.recovered(),
                                  s.body_context.empty() ? nb::none() : nb::cast(s.body_context),
                                  s.last_sample, s.pending ? measurement(*s.pending) : nb::none());
    }
    return api.attr("CharacterState")(
        s.character_id, personality(s.personality), s.time, mood(s.emotion), body, s.learning,
        s.recall_outcomes, s.experience_count, s.retained,
        s.memory_limit ? nb::cast(s.memory_limit) : nb::none(),
        s.latest ? event(*s.latest) : nb::none(), nb::tuple(nb::cast(s.contexts)), goals(s.goals),
        records(s.relationships, [&](auto &r) { return relation(r); }), s.relationship_limit,
        s.last_interaction, s.last_signal,
        records(s.expectations,
                [&](auto &v) {
                    return nb::make_tuple(v.first.first, v.first.second, estimate(v.second));
                }),
        s.adaptation_enabled, s.adaptation_time, s.last_adaptation_id,
        records(s.adaptations, [&](auto &a) { return adapt(a); }));
}
nb::object Records::scores(const ActionEvaluation &value, nb::handle d, nb::handle items) const {
    constexpr const char *keys[] = {"self_preservation", "cooperation", "hesitation",
                                    "avoidance",         "withdrawal",  "initiative"};
    // Python preserves integer products when both the tendency and weight are integers
    unsigned integers = 0;
    for (unsigned i = 0; i < 6; ++i)
        if (PyLong_CheckExact(d.attr(keys[i]).ptr()))
            integers |= 1u << i;
    size_t index = 0;
    auto rows = records(value.scores, [&](auto &s) {
        nb::object social = nb::none();
        if (s.social) {
            auto &v = *s.social;
            social = api.attr("SocialContribution")(relation(v.relationship), v.trust, v.affinity,
                                                    v.familiarity, v.threat);
        }
        auto goals = s.goals.empty() ? nb::tuple() : records(s.goals, [&](auto &g) {
            return api.attr("GoalContribution")(g.name, g.effective_priority, g.alignment,
                                                g.contribution);
        });
        auto values =
            nb::make_tuple(s.name, s.score, s.bias, s.self_preservation, s.cooperation,
                           s.hesitation, s.avoidance, s.withdrawal, s.initiative, s.learned,
                           s.probability, s.goal_utility, goals, s.social_utility, social);
        if (integers) {
            nb::object a = items[index++];
            while (!field<bool>(a, "available"))
                a = items[index++];
            for (unsigned i = 0; i < 6; ++i)
                if ((integers & (1u << i)) && PyLong_CheckExact(a.attr(keys[i]).ptr())) {
                    auto v = nb::int_(static_cast<int>(nb::cast<double>(values[i + 3])));
                    if (PyTuple_SetItem(values.ptr(), i + 3, v.release().ptr()) < 0)
                        throw nb::python_error();
                }
        }
        // Match ActionScore._values, including the two fields omitted from unpacking
        auto obj = nb::steal<nb::object>(
            PyType_GenericAlloc(reinterpret_cast<PyTypeObject *>(score.ptr()), 0));
        if (!obj.is_valid() || PyObject_GenericSetAttr(obj.ptr(), slot.ptr(), values.ptr()) < 0)
            throw nb::python_error();
        return obj;
    });
    return evaluation(value.best, rows, nb::tuple(nb::cast(value.excluded)));
}
} // namespace semblance::binding
