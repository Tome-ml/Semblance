#include "bindings.hpp"

namespace semblance::binding {
using namespace nb::literals;

double number(nb::handle value) {
    if (!PyFloat_CheckExact(value.ptr()) && !PyLong_CheckExact(value.ptr()))
        throw nb::value_error("Expected an int or float");
    const double x = PyFloat_AsDouble(value.ptr());
    if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
        PyErr_Clear();
        throw nb::value_error("Input integer is outside the double range");
    }
    if (PyErr_Occurred())
        throw nb::python_error();
    if (PyLong_CheckExact(value.ptr()) && (x >= 0x1p53 || x <= -0x1p53) &&
        PyObject_RichCompareBool(value.ptr(), nb::float_(x).ptr(), Py_EQ) != 1)
        throw nb::value_error("Input integer cannot be represented exactly as a double");
    return x;
}
double real(nb::handle obj, const char *key) {
    return number(obj.attr(key));
}
std::string text(nb::handle obj, const char *key) {
    return field<std::string>(obj, key);
}
std::optional<double> optional(nb::handle obj, const char *key) {
    auto v = obj.attr(key);
    if (v.is_none())
        return {};
    return number(v);
}
Personality traits(nb::handle o) {
    return {real(o, "valence_sensitivity"),
            real(o, "arousal_sensitivity"),
            real(o, "recovery_half_life_seconds"),
            real(o, "agency"),
            real(o, "affiliation"),
            real(o, "caution"),
            real(o, "social_susceptibility")};
}
Profile profile(nb::handle o) {
    return {real(o, "resting"), real(o, "sensitivity"), real(o, "onset"),   real(o, "recovery"),
            real(o, "strain"),  real(o, "physical"),    real(o, "coupling")};
}
SocialSignal signal_from(nb::handle s) {
    auto expression = text(s, "expression");
    return {real(s, "time_seconds"),
            text(s, "event_id"),
            text(s, "source"),
            text(s, "recipient"),
            expression == "alarm"         ? Expression::alarm
            : expression == "reassurance" ? Expression::reassurance
                                          : Expression::ambiguity,
            real(s, "intensity"),
            field<bool>(s, "use_trust")};
}
Expectation prior(nb::handle o) {
    return {real(o, "adverse"), real(o, "support"), field<uint64_t>(o, "observations")};
}
Experience experience(nb::handle e) {
    Experience event{real(e, "time_seconds"),
                     text(e, "label"),
                     real(e, "valence_delta"),
                     real(e, "arousal_delta"),
                     field<std::optional<bool>>(e, "adverse_outcome"),
                     real(e, "control"),
                     real(e, "uncertainty"),
                     real(e, "danger"),
                     real(e, "weight"),
                     optional(e, "stimulus"),
                     optional(e, "consequence"),
                     text(e, "location"),
                     text(e, "other_id"),
                     field<uint64_t>(e, "adaptation_id")};
    auto s = e.attr("signal"), p = e.attr("external_prior");
    if (!s.is_none() || !p.is_none()) {
        ExperienceSource source;
        if (!s.is_none())
            source.signal = signal_from(s);
        if (!p.is_none()) {
            source.prior = prior(p);
            source.implicit_support = p.attr("evidence").is_none();
        }
        event.source = std::make_shared<const ExperienceSource>(std::move(source));
    }
    return event;
}
Measurement sample(nb::handle s) {
    return {real(s, "time"),
            text(s, "context"),
            real(s, "excess"),
            field<bool>(s, "independent"),
            field<bool>(s, "contaminated"),
            field<bool>(s, "followup")};
}
Goal goal(nb::handle o) {
    return {text(o, "name"), real(o, "priority"), real(o, "motivation"), real(o, "progress"),
            field<bool>(o, "active")};
}
Decision decision(nb::handle o) {
    return {{},
            {},
            real(o, "self_preservation"),
            real(o, "cooperation"),
            real(o, "hesitation"),
            real(o, "avoidance"),
            real(o, "withdrawal"),
            real(o, "initiative")};
}
Action definition(nb::handle a) {
    return {text(a, "name"),
            real(a, "bias"),
            real(a, "self_preservation"),
            real(a, "cooperation"),
            real(a, "hesitation"),
            real(a, "avoidance"),
            real(a, "withdrawal"),
            real(a, "initiative"),
            field<bool>(a, "available"),
            field<decltype(Action::goals)>(a, "goals"),
            field<std::optional<std::string>>(a, "other_id"),
            real(a, "trust"),
            real(a, "affinity"),
            real(a, "familiarity"),
            real(a, "threat")};
}
std::vector<Action> actions(nb::handle items, nb::handle type) {
    std::vector<Action> result;
    result.reserve(nb::len(items));
    for (auto a : items) {
        if (!nb::isinstance(a, type))
            throw nb::type_error("Expected an Action");
        auto compiled = nb::getattr(a, "_compiled", nb::none());
        if (compiled.is_none())
            result.push_back(definition(a));
        else
            result.push_back(nb::cast<const Action &>(compiled));
    }
    return result;
}
} // namespace semblance::binding
