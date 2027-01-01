#include "bindings.hpp"

using namespace semblance;
using namespace nb::literals;
using namespace semblance::binding;

static void bind_character();

NB_MODULE(_semblance_native, m) {
    m.attr("version") = SEMBLANCE_VERSION;
    nb::object forecast_type = nb::module_::import_("semblance").attr("Forecast");
    nb::class_<OutcomeLearner>(m, "Outcomes")
        .def(nb::init<std::vector<std::string>, size_t, bool>())
        .def("copy", [](const OutcomeLearner &model) { return model; })
        .def("record", &OutcomeLearner::record)
        .def("resolve", &OutcomeLearner::resolve)
        .def("forget", &OutcomeLearner::forget)
        .def("save_bytes",
             [](const OutcomeLearner &model) {
                 auto bytes = model.save();
                 return nb::bytes(bytes.data(), bytes.size());
             })
        .def("pending", &OutcomeLearner::pending_feedback)
        .def("configuration", &StateAccess::configuration)
        .def("predict",
             [forecast_type](const OutcomeLearner &o, const std::string &context,
                             const std::vector<std::string> &keys) {
                 auto forecast = o.predict(context, keys);
                 nb::dict probabilities, evidence, expected;
                 for (const auto &key : keys) {
                     auto name = nb::cast(key);
                     probabilities[name] = forecast.probabilities.at(key);
                     evidence[name] = forecast.evidence.at(key);
                     expected[name] = forecast.expected.at(key);
                 }
                 return forecast_type(probabilities, forecast.observations, evidence, expected,
                                      forecast.previous, forecast.feedback);
             })
        .def("state", &StateAccess::outcomes)
        .def_static("restore", &StateAccess::learner);
    m.def(
        "evaluate_actions",
        [](const Utilities &utilities, const OutcomeLearner *learner, const std::string &context,
           double influence) {
            auto result = evaluate_actions(utilities, learner, context, influence);
            auto api = nb::module_::import_("semblance.ranking");
            auto score = api.attr("UtilityScore");
            auto scores = records(result.scores, [&](const UtilityScore &s) {
                return score(s.name, s.score, s.utility, s.learned, s.probability);
            });
            return api.attr("Ranking")(result.best, scores, nb::tuple(nb::cast(result.excluded)));
        },
        "utilities"_a, "learner"_a.none(), "context"_a, "influence"_a);
    auto observation = [](const Observation &e) {
        return nb::module_::import_("semblance").attr("Observation")(e.label, e.values, e.position);
    };
    nb::class_<Agent>(m, "Agent")
        .def(nb::new_([](const NamedValues &initial, Agent::Bounds bounds,
                         const OutcomeLearner *learner, size_t limit) {
                 return Agent(initial, std::move(bounds),
                              learner ? std::optional{*learner} : std::nullopt, limit);
             }),
             "initial"_a, "bounds"_a, "learner"_a.none(), "limit"_a)
        .def("copy", [](const Agent &agent) { return agent; })
        .def("get", &Agent::get)
        .def("inspect", &Agent::inspect)
        .def("update", &Agent::update)
        .def("observe",
             [](Agent &agent, std::string label, NamedValues values, std::optional<double> pos) {
                 agent.observe({std::move(label), std::move(values), pos});
             })
        .def_prop_ro("position", &Agent::position)
        .def_prop_ro("memory_limit", &Agent::memory_limit)
        .def_prop_ro("latest",
                     [observation](const Agent &agent) -> nb::object {
                         return agent.latest() ? observation(*agent.latest()) : nb::none();
                     })
        .def(
            "recall",
            [observation](const Agent &agent, std::optional<std::string_view> label) {
                return records(agent.recall(label), observation);
            },
            "label"_a.none())
        .def("forget", &Agent::forget)
        .def_prop_ro(
            "learner", [](Agent &agent) { return agent.learner(); },
            nb::rv_policy::reference_internal)
        .def("save",
             [](const Agent &agent) {
                 auto bytes = agent.save();
                 return nb::bytes(bytes.data(), bytes.size());
             })
        .def_static("restore",
                    [](nb::bytes data) { return Agent::restore({data.c_str(), data.size()}); });
    m.def("bind_character", &bind_character);
}

static void bind_character() {
    auto m = nb::module_::import_("_semblance_native");
    if (nb::hasattr(m, "State"))
        return;
    Records r{nb::module_::import_("semblance")};
    if (!PyType_Check(r.score.ptr()))
        throw nb::import_error("Invalid Semblance score type");
    nb::class_<Action>(m, "Option").def(nb::new_(&definition));
    nb::class_<Character> cls(m, "State");
    StateAccess::bind(cls, r);
    cls.def(nb::new_([](const std::string &id, nb::handle t, bool learning, size_t limit,
                        std::optional<nb::object> body, bool recall, size_t capacity, bool adapt) {
           return Character(id, traits(t), learning, limit,
                            body ? std::optional{profile(*body)} : std::nullopt, recall, capacity,
                            adapt);
       }))
        .def("save",
             [](const Character &c) {
                 auto bytes = c.save();
                 return nb::bytes(bytes.data(), bytes.size());
             })
        .def_static(
            "restore",
            [](nb::bytes bytes) { return Character::restore({bytes.c_str(), bytes.size()}); })
        .def("inspect", [r](const Character &c) { return r.inspect(c); })
        .def("respond", [r](Character &c, nb::handle e,
                            bool recall) { return r.respond(c.respond(experience(e), recall)); })
        .def("observe",
             [r](Character &c, nb::handle e) { return r.mood(c.observe(experience(e))); })
        .def("receive",
             [r](Character &c, nb::handle s, bool recall, std::optional<nb::object> p) {
                 auto d =
                     c.receive(signal_from(s), recall, p ? std::optional{prior(*p)} : std::nullopt);
                 if (d && p && p->attr("evidence").is_none())
                     StateAccess::implicit_prior(c);
                 return d ? r.respond(*d) : nb::none();
             })
        .def("respond_choice",
             [r](Character &c, nb::handle e, OutcomeLearner &model, double weight) {
                 return r.respond(c.respond_choice(experience(e), model, weight));
             })
        .def("interact",
             [](Character &c, nb::handle e) {
                 return c.interact(
                     {real(e, "time_seconds"), text(e, "event_id"), text(e, "other_id"),
                      optional(e, "benefit"), optional(e, "reliability"), optional(e, "harm"),
                      field<std::optional<std::string>>(e, "recipient_id"), real(e, "weight")});
             })
        .def("relationship",
             [r](const Character &c, const std::string &key) {
                 return r.relation(c.relationship(key));
             })
        .def("forget_relationship", &Character::forget_relationship)
        .def("goals", [r](const Character &c) { return r.goals(c.goals()); })
        .def("set_goal", [](Character &c, nb::handle g) { c.set_goal(goal(g)); })
        .def("update_goal",
             [](Character &c, const std::string &name, std::optional<double> priority,
                std::optional<double> motivation, std::optional<double> progress,
                std::optional<bool> active) {
                 c.update_goal(name, {priority, motivation, progress, active});
             })
        .def("remove_goal", &Character::remove_goal)
        .def("emotion_at",
             [r](const Character &c, nb::handle now, nb::handle rate) {
                 return r.mood(c.emotion_at(number(now), number(rate)));
             })
        .def("advance",
             [](Character &c, nb::handle time, nb::handle rate, nb::handle demand,
                std::optional<double> body, std::optional<double> exertion) {
                 c.advance(number(time), number(rate), number(demand), body, exertion);
             })
        .def("advance_body",
             [](Character &c, nb::handle time, double demand, std::optional<double> exertion) {
                 c.advance_body(number(time), demand, exertion);
             })
        .def("context",
             [](Character &c, const std::string &key, nb::handle time, nb::handle demand) {
                 return c.context(key, number(time), number(demand));
             })
        .def("expectation",
             [r](const Character &c, const std::string &key, bool witnessed) {
                 return r.estimate(c.expectation(key, witnessed));
             })
        .def("learn",
             [r](Character &c, const std::string &key, bool adverse, bool witnessed,
                 double retention, double weight) {
                 return r.estimate(c.learn(key, adverse, witnessed, retention, weight));
             })
        .def("adaptation_at",
             [r](const Character &c, const std::string &key, nb::handle t, double danger) {
                 return r.adapt(c.adaptation_at(key, number(t), danger));
             })
        .def("set_adaptation", &Character::set_adaptation)
        .def("reset_adaptation", &Character::reset_adaptation)
        .def("resolve_adaptation",
             [](Character &c, uint64_t id, nb::handle t, bool adverse) {
                 c.resolve_adaptation(id, number(t), adverse);
             })
        .def_prop_ro("count", &Character::experience_count)
        .def("latest",
             [r](const Character &c) {
                 return c.memory().empty() ? nb::none() : r.event(c.memory().back());
             })
        .def("memory",
             [r](const Character &c) {
                 return records(c.memory(), [&](auto &e) { return r.event(e); });
             })
        .def(
            "evaluate",
            [r](const Character &c, nb::handle d, nb::handle options, const OutcomeLearner *model,
                const std::string &context, double weight, bool explain,
                std::optional<std::string_view> other) {
                return r.scores(c.evaluate_actions(decision(d), actions(options, r.action), model,
                                                   context, weight, explain, other),
                                d, options);
            },
            "decision"_a, "actions"_a, "model"_a.none(), "context"_a, "weight"_a, "explain"_a,
            "other"_a);

    m.def("batch", [r](nb::tuple jobs, bool best_only) {
        // Keep the GIL while the batch reads mutable characters and learners
        nb::object previous;
        std::vector<Action> options;
        return records(jobs, [&](nb::handle job) {
            nb::object owner = job.attr("character").attr("_core");
            nb::object model = job.attr("learner");
            if (!model.is_none())
                model = model.attr("_core");
            nb::object d = job.attr("decision"), items = job.attr("actions");
            if (!items.is(previous)) {
                options = actions(items, r.action);
                previous = items;
            }
            const auto &c = nb::cast<const Character &>(owner);
            auto target = field<std::optional<std::string>>(job, "other_id");
            auto value = c.evaluate_actions(
                decision(d), options,
                model.is_none() ? nullptr : nb::cast<const OutcomeLearner *>(model),
                text(job, "context"), real(job, "influence"),
                !best_only && field<bool>(job, "explain"), target);
            return best_only ? nb::cast(value.best) : r.scores(value, d, items);
        });
    });
}
