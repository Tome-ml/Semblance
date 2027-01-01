#pragma once
#include <semblance/semblance.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace semblance::binding {
template <class T> T field(nb::handle obj, const char *key) {
    return nb::cast<T>(obj.attr(key));
}
double number(nb::handle value);
double real(nb::handle obj, const char *key);
std::string text(nb::handle obj, const char *key);
std::optional<double> optional(nb::handle obj, const char *key);
Personality traits(nb::handle o);
Profile profile(nb::handle o);
SocialSignal signal_from(nb::handle s);
Expectation prior(nb::handle o);
Experience experience(nb::handle e);
Measurement sample(nb::handle s);
Goal goal(nb::handle o);
Decision decision(nb::handle o);
Action definition(nb::handle a);
std::vector<Action> actions(nb::handle items, nb::handle type);

template <class R, class F> nb::tuple records(const R &range, F convert) {
    nb::list out;
    for (auto &&item : range)
        out.append(convert(item));
    return nb::tuple(out);
}

// Python records must not borrow from history or learner tables subject to eviction
struct Records {
    nb::object api;
    nb::str slot{"_values"};
    nb::object evidence = nb::module_::import_("semblance.social").attr("_Evidence");
    nb::object emotion = api.attr("Emotion"), appraisal = api.attr("Appraisal"),
               result = api.attr("Decision"), score = api.attr("ActionScore"),
               action = nb::module_::import_("semblance.actions").attr("Action"),
               evaluation = api.attr("ActionEvaluation");
    nb::object mood(const Emotion &e) const;
    nb::object respond(const Decision &d) const;
    nb::object estimate(const Expectation &e, std::optional<bool> implicit = {}) const;
    nb::object event(const Experience &e) const;
    nb::object relation(const Relationship &r) const;
    nb::object adapt(const Adaptation &a) const;
    nb::tuple goals(const std::vector<Goal> &items) const;
    nb::object measurement(const Measurement &m) const;
    nb::object personality(const Personality &t) const;
    nb::object body_profile(const Profile &p) const;
    nb::object inspect(const Character &c) const;
    nb::object scores(const ActionEvaluation &value, nb::handle d, nb::handle items) const;
};
} // namespace semblance::binding

namespace semblance {
struct StateAccess {
    static nb::tuple configuration(const OutcomeLearner &model);
    static nb::tuple pending_feedback(const OutcomeLearner &model);
    static nb::tuple outcomes(const OutcomeLearner &model);
    static OutcomeLearner learner(nb::bytes data);
    static nb::tuple adaptation(const Character &c);
    static void import_adaptation(Character &c, nb::handle a);
    static void import_social(Character &c, nb::handle source);
    static void implicit_prior(Character &c);
    static void bind(nb::class_<Character> &cls, const binding::Records &r);
};
} // namespace semblance
