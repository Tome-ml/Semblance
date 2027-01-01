#include "internal.hpp"

namespace semblance {
using namespace detail;

double Character::ResponseTrace::retention(double now) const {
    return observations ? decay(now - learned_at, adaptation_half_life) : 1.;
}

const Character::ResponseTrace *Character::response(std::string_view label) const {
    auto it = std::ranges::find(responses, label, &ResponseTrace::label);
    return it == responses.end() ? nullptr : &*it;
}

Adaptation Character::adaptation_at(std::string_view label, double now, double danger) const {
    require(identifier(label) && valid(danger) && std::isfinite(now) && now >= adaptation_time &&
            (!time || now >= *time));
    Adaptation a;
    a.label = label;
    a.baseline = danger;
    a.enabled = adapting;
    if (auto t = response(label)) {
        a.observations = t->observations;
        if (t->pending)
            a.pending_id = t->event_id;
        a.retention = t->retention(now);
        a.tendency = t->tendency * a.retention;
    }
    a.effective = adapting ? adjusted(danger, a.tendency) : danger;
    return a;
}

void Character::adapt(std::string label, uint64_t id, double now, double weight,
                      std::optional<bool> adverse) {
    auto it = std::ranges::find(responses, label, &ResponseTrace::label);
    ResponseTrace next{std::move(label), id};
    next.time = next.learned_at = now;
    if (it != responses.end()) {
        next.observations = it->observations;
        next.tendency = it->tendency;
        if (adverse)
            next.tendency *= it->retention(now);
        else if (it->observations)
            next.learned_at = it->learned_at;
        responses.erase(it);
    } else if (responses.size() == adaptation_limit)
        responses.erase(responses.begin());
    if (adverse) {
        next.tendency += (adaptation_rate * weight) * ((*adverse ? 1. : -1.) - next.tendency);
        ++next.observations;
    } else
        next.pending = weight;
    responses.push_back(std::move(next));
    last_id = std::max(last_id, id);
    adaptation_time = now;
}

void Character::resolve_adaptation(uint64_t id, double now, bool adverse) {
    auto it = std::ranges::find(responses, id, &ResponseTrace::event_id);
    require(adapting && it != responses.end() && it->pending && std::isfinite(now) &&
                now >= adaptation_time && (!time || now >= *time),
            "Expected pending adaptation feedback in chronological order");
    adapt(it->label, id, now, it->pending, adverse);
}

void Character::reset_adaptation(std::optional<std::string_view> label) {
    if (!label) {
        responses.clear();
        return;
    }
    require(identifier(*label));
    auto it = std::ranges::find(responses, *label, &ResponseTrace::label);
    if (it != responses.end())
        responses.erase(it);
}
} // namespace semblance
