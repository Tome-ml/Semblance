#include "bindings.hpp"

namespace semblance {
using namespace nb::literals;
using namespace binding;

nb::tuple StateAccess::configuration(const OutcomeLearner &model) {
    return nb::make_tuple(nb::tuple(nb::cast(model.choices)), model.limit, model.decay);
}

nb::tuple StateAccess::pending_feedback(const OutcomeLearner &model) {
    return records(model.pending, [](const auto &entry) {
        const auto &[token, pair] = entry;
        return nb::make_tuple(token, pair.first, pair.second);
    });
}

nb::tuple StateAccess::outcomes(const OutcomeLearner &model) {
    nb::object dict = nb::module_::import_("builtins").attr("dict");
    nb::dict contexts;
    for (auto &[name, s] : model.contexts) {
        nb::dict traces;
        for (auto &[key, t] : s.traces)
            traces[nb::cast(key)] =
                dict("count"_a = t.count, "when"_a = t.when, "transitions"_a = t.transitions,
                     "support"_a = t.support, "gain"_a = t.gain, "losses"_a = t.losses,
                     "harm"_a = t.harm, "latest"_a = t.latest);
        contexts[nb::cast(name)] =
            dict("traces"_a = traces, "n"_a = s.n, "repeats"_a = s.repeats, "run"_a = s.run,
                 "previous"_a = s.previous, "feedback"_a = s.feedback, "token"_a = s.token);
    }
    return nb::make_tuple(model.snapshot_revision(), model.token, contexts, model.pending);
}
OutcomeLearner StateAccess::learner(nb::bytes data) {
    auto model = OutcomeLearner::restore({data.c_str(), data.size()});
    model.validate_portable();
    return model;
}
nb::tuple StateAccess::adaptation(const Character &c) {
    return nb::make_tuple(
        "SA01", c.adapting, c.last_id, c.adaptation_time, records(c.responses, [](auto &r) {
            return nb::make_tuple(
                r.label,
                nb::make_tuple(r.event_id, r.time, r.tendency, r.observations, r.pending,
                               r.pending && r.observations ? nb::cast(r.learned_at) : nb::none()));
        }));
}
void StateAccess::import_adaptation(Character &c, nb::handle a) {
    std::vector<Character::ResponseTrace> rows;
    for (auto [label, t] : field<nb::dict>(a, "traces")) {
        const double time = real(t, "time");
        rows.push_back({nb::cast<std::string>(label), field<uint64_t>(t, "event_id"),
                        field<uint64_t>(t, "observations"), time, real(t, "tendency"),
                        real(t, "pending"), optional(t, "learned_at").value_or(time)});
    }
    auto last = field<uint64_t>(a, "last_id");
    auto clock = real(a, "time");
    c.adapting = field<bool>(a, "enabled");
    c.last_id = c.import_id = last;
    c.import_count = c.count;
    c.adaptation_time = clock;
    c.responses = std::move(rows);
}
void StateAccess::import_social(Character &c, nb::handle source) {
    auto row = [](nb::handle e) -> Relationship::Evidence {
        return {field<uint64_t>(e, "count"),
                real(e, "exposure"),
                real(e, "reliability"),
                real(e, "reliability_weight"),
                real(e, "benefit"),
                real(e, "benefit_weight"),
                real(e, "harm"),
                real(e, "harm_weight")};
    };
    std::vector<Relationship> people;
    for (auto [name, r] : field<nb::dict>(source, "people"))
        people.push_back({nb::cast<std::string>(name), optional(r, "last_time"),
                          row(r.attr("direct")), row(r.attr("witnessed")),
                          field<std::optional<std::string>>(r, "last_witnessed_recipient")});
    std::vector<std::string> ids;
    for (auto key : source.attr("_events"))
        ids.push_back(nb::cast<std::string>(key));
    auto last = optional(source, "_last");
    c.capacity = field<size_t>(source, "capacity");
    c.people = std::move(people);
    c.interactions = std::move(ids);
    c.last_interaction = last;
}
void StateAccess::implicit_prior(Character &c) {
    auto &source = c.history.back().source;
    if (source && source->prior)
        source = std::make_shared<const ExperienceSource>(
            ExperienceSource{source->signal, source->prior, true});
}
void StateAccess::bind(nb::class_<Character> &cls, const Records &r) {
    cls.def("social",
            [r](const Character &c) {
                return nb::make_tuple(c.capacity, c.last_interaction, c.interactions,
                                      records(c.people, [&](auto &p) { return r.relation(p); }));
            })
        .def("import_social", &import_social)
        .def("adaptation", &adaptation)
        .def("import_adaptation", &import_adaptation)
        .def("replace_goals",
             [](Character &c, nb::handle goals) {
                 std::vector<Goal> rows;
                 for (auto g : goals)
                     rows.push_back(goal(g));
                 c.objectives = std::move(rows);
             })
        .def("measure",
             [r](Character &c, nb::handle v) -> nb::object {
                 Expectation before;
                 bool adverse;
                 auto after = c.measure_sample(sample(v), &before, &adverse);
                 if (!after)
                     return nb::none();
                 return nb::make_tuple(r.estimate(before), adverse, r.estimate(*after));
             })
        .def_prop_ro("body_time", [](const Character &c) { return c.physiology.value().time; })
        .def_prop_ro("body_acute", [](const Character &c) { return c.physiology.value().acute; })
        .def_prop_ro("body_strain", [](const Character &c) { return c.physiology.value().strain; })
        .def_prop_ro("body_peak", [](const Character &c) { return c.physiology.value().peak; })
        .def_prop_ro("body_demand", [](const Character &c) { return c.physiology.value().demand; })
        .def_prop_ro("body_exertion",
                     [](const Character &c) { return c.physiology.value().exertion; })
        .def_prop_ro("body_context",
                     [](const Character &c) {
                         return c.body_context.empty() ? nb::none() : nb::cast(c.body_context);
                     })
        .def_prop_ro("body_last_sample", [](const Character &c) { return c.last_sample; })
        .def_prop_ro(
            "body_pending",
            [r](const Character &c) { return c.pending ? r.measurement(*c.pending) : nb::none(); })
        .def_prop_ro("body_previous",
                     [r](const Character &c) {
                         nb::dict previous;
                         for (const auto &m : c.samples)
                             previous[nb::cast(m.context)] = r.measurement(m);
                         return previous;
                     })
        .def("configuration",
             [r](const Character &c) {
                 return nb::make_tuple(c.id(), r.personality(c.traits()),
                                       c.physiology ? r.body_profile(c.physiology->profile)
                                                    : nb::none());
             })
        .def("replay_options",
             [](const Character &c) {
                 return nb::make_tuple(c.limit ? nb::cast(c.limit) : nb::none(), c.capacity,
                                       c.adapting);
             })
        .def("reset_body",
             [](Character &c, std::optional<nb::object> now) {
                 auto t = now ? std::optional{number(*now)} : std::nullopt;
                 c.reset_body(t.value_or(0));
                 c.physiology.value().time = t;
             })
        .def(
            "advance_profile",
            [](Character &c, nb::handle now, double demand, std::optional<double> exertion,
               double adjustment) { c.advance_profile(number(now), demand, exertion, adjustment); })
        .def("cue",
             [](Character &c, nb::handle time, double intensity, double familiarity,
                double tendency) {
                 if (!c.physiology)
                     throw nb::value_error("Physiology is disabled");
                 auto now = number(time);
                 if (c.physiology->time != now)
                     c.advance_profile(now, 0, {}, 0.);
                 c.cue(intensity, familiarity, tendency);
             })
        .def_prop_rw(
            "learning", [](const Character &c) { return c.learning; },
            [](Character &c, bool value) { c.learning = value; })
        .def_prop_rw(
            "recall_outcomes", [](const Character &c) { return c.recall_outcomes; },
            [](Character &c, bool value) { c.recall_outcomes = value; });
}
} // namespace semblance
