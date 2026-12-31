#include "internal.hpp"

namespace semblance {
using namespace detail;

Agent::Agent(const NamedValues &initial, Bounds limits, std::optional<OutcomeLearner> learner)
    : bounds(std::move(limits)), model(std::move(learner)) {
    for (const auto &[key, value] : initial) {
        require(identifier(key) && state.emplace(key, value).second, "Invalid or duplicate name");
        validate(key, value);
    }
    for (const auto &[key, range] : bounds)
        require(state.contains(key) && std::isfinite(range.first) && std::isfinite(range.second),
                "Expected finite bounds for an existing dimension");
    validate_learner();
}

void Agent::validate(const std::string &name, double value) const {
    require(std::isfinite(value), "Expected a finite state value");
    if (auto it = bounds.find(name); it != bounds.end())
        require(it->second.first <= value && value <= it->second.second,
                "State value outside its bounds");
}

double Agent::get(const std::string &name) const {
    auto it = state.find(name);
    require(it != state.end(), "Unknown state dimension");
    return it->second;
}

void Agent::update(const NamedValues &assignments, const NamedValues &increments) {
    std::map<std::string, double> changes;
    auto stage = [&](const std::string &name, double value) {
        validate(name, value);
        require(changes.emplace(name, value).second, "Duplicate state change");
    };
    for (const auto &[name, value] : assignments) {
        require(state.contains(name), "Unknown state dimension");
        stage(name, value);
    }
    for (const auto &[name, delta] : increments)
        stage(name, get(name) + delta);
    for (const auto &[name, value] : changes)
        state.at(name) = value;
}

void Agent::observe(Observation event) {
    require(identifier(event.label), "Invalid observation label");
    if (event.position)
        require(std::isfinite(*event.position) && (!cursor || *event.position >= *cursor),
                "Expected a finite, nondecreasing position");
    std::ranges::sort(event.values, {}, &NamedValues::value_type::first);
    std::string_view previous;
    for (const auto &[name, value] : event.values) {
        require(identifier(name) && name != previous && std::isfinite(value),
                "Expected distinct observation names with finite values");
        previous = name;
    }
    if (event.position)
        cursor = event.position;
    last = std::move(event);
}

} // namespace semblance
