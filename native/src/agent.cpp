#include "internal.hpp"
#include "serialization.hpp"
#include <limits>

namespace semblance {
using namespace detail;

Agent::Agent(const NamedValues &initial, Bounds limits, std::optional<OutcomeLearner> learner,
             size_t memory_limit)
    : bounds(std::move(limits)), limit(memory_limit), model(std::move(learner)) {
    require(limit && limit <= size_t(std::numeric_limits<std::ptrdiff_t>::max()),
            "Expected a positive observation limit");
    for (const auto &[key, value] : initial) {
        require(serialization::valid_name(key) && state.emplace(key, value).second,
                "Invalid or duplicate name");
        validate(key, value);
    }
    for (const auto &[key, range] : bounds)
        require(state.contains(key) && std::isfinite(range.first) && std::isfinite(range.second),
                "Expected finite bounds for an existing dimension");
    if (model) {
        model->validate_portable();
        model->portable = true;
    }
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
    // The state map has fixed keys, so each address identifies one dimension
    std::map<double *, double> changes;
    auto stage = [&](const std::string &name, double value, bool relative) {
        auto it = state.find(name);
        require(it != state.end(), "Unknown state dimension");
        if (relative)
            value = it->second + value;
        validate(name, value);
        require(changes.emplace(&it->second, value).second, "Duplicate state change");
    };
    for (const auto &[name, value] : assignments)
        stage(name, value, false);
    for (const auto &[name, delta] : increments)
        stage(name, delta, true);
    for (const auto &[target, value] : changes)
        *target = value;
}

void Agent::observe(Observation event) {
    require(serialization::valid_name(event.label), "Invalid observation label");
    if (event.position)
        require(std::isfinite(*event.position) && (!cursor || *event.position >= *cursor),
                "Expected a finite, nondecreasing position");
    std::ranges::sort(event.values, {}, &NamedValues::value_type::first);
    std::string_view previous;
    for (const auto &[name, value] : event.values) {
        require(serialization::valid_name(name) && name != previous && std::isfinite(value),
                "Expected distinct observation names with finite values");
        previous = name;
    }
    if (limit > 1 && last) {
        earlier.push_back(std::move(*last));
        if (earlier.size() == limit)
            earlier.pop_front();
    }
    if (event.position)
        cursor = event.position;
    last = std::move(event);
}

std::vector<Observation> Agent::recall(std::optional<std::string_view> label) const {
    require(!label || serialization::valid_name(*label), "Invalid observation label");
    std::vector<Observation> events;
    for (const auto &event : earlier)
        if (!label || event.label == *label)
            events.push_back(event);
    if (last && (!label || last->label == *label))
        events.push_back(*last);
    return events;
}

size_t Agent::forget(std::string label) {
    require(serialization::valid_name(label), "Invalid observation label");
    auto removed = std::erase_if(earlier, [&](const auto &e) { return e.label == label; });
    if (last && last->label == label) {
        ++removed;
        if (earlier.empty())
            last.reset();
        else {
            last = std::move(earlier.back());
            earlier.pop_back();
        }
    }
    return removed;
}

} // namespace semblance
