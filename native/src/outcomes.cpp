#include "internal.hpp"
#include "serialization.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace semblance {
namespace {
void require(bool valid) {
    if (!valid)
        throw std::invalid_argument("Invalid choice, consequence or observation");
}
bool learner_key(std::string_view key, bool portable) {
    // Standalone SDK histories may use opaque byte keys
    return serialization::valid_name(key) ||
           (!portable && key.find('\0') == key.npos && !serialization::utf8(key));
}

struct Parameters {
    double retention;
    std::array<double, 13> weights;
};

// transfer-1 development fits, indexed by decay in the feature order below
constexpr Parameters parameters[] = {
    {1,
     {0.17184758155939212, -0.14927475934749204, 0.5194286557293483, 1.6962636230866002,
      -0.9790322903229131, 0.610979352387606, 1.2381885496664793, -1.274595596785029,
      -0.6507044551758255, -0.5541911479610147, -0.43359606787372995, 1.121659888511695,
      0.1848091576377633}},
    {0.95,
     {0.1630616153638624, -0.1419926375915346, 0.518897133849362, 1.698004559265882,
      -0.9809213261168395, 0.610730629312782, 1.2265031511421123, -1.2920426395650841,
      -0.5812205756760016, -0.5007525500580597, -0.55469281991803, 1.1211539004480189,
      0.22029630965649333}}};
} // namespace

double Forecast::entropy() const {
    double result = 0;
    for (const auto &[_, p] : probabilities)
        if (p > 0)
            result -= p * std::log(p);
    return result;
}

OutcomeLearner::OutcomeLearner(std::vector<std::string> options, size_t memory_limit, bool discount)
    : OutcomeLearner(std::move(options), memory_limit, discount, false) {
}

OutcomeLearner::OutcomeLearner(std::vector<std::string> options, size_t memory_limit, bool discount,
                               bool restoring)
    : choices(std::move(options)), limit(memory_limit), decay(discount) {
    std::set<std::string_view> seen;
    require(limit && choices.size() >= 2);
    for (const auto &key : choices)
        require((restoring ? !key.empty() : learner_key(key, portable)) &&
                seen.emplace(key).second);
}

void OutcomeLearner::validate_context(const std::string &key) const {
    require(key.empty() || learner_key(key, portable) || contexts.contains(key));
}

void OutcomeLearner::Trace::update(double value, double retention) {
    support = support * retention + 1;
    gain = gain * retention + std::max(value, 0.);
    losses = losses * retention + (value < 0);
    harm = harm * retention + std::max(-value, 0.);
    latest = value;
}

double OutcomeLearner::max_support(uint64_t count) const {
    if (!decay)
        return double(count);
    // Match update rounding to bound reachable support
    static const auto bounds = [] {
        Trace trace;
        std::vector<double> values{0};
        for (;;) {
            trace.update(0, parameters[true].retention);
            if (trace.support == values.back())
                return values;
            values.push_back(trace.support);
        }
    }();
    return bounds[std::min<uint64_t>(count, bounds.size() - 1)];
}

Forecast OutcomeLearner::predict(const std::string &context,
                                 const std::vector<std::string> &available) const {
    validate_context(context);
    return forecast(context, available, true);
}

Forecast OutcomeLearner::forecast(const std::string &context,
                                  const std::vector<std::string> &available, bool details) const {
    require(!available.empty());
    Forecast result;
    auto it = contexts.find(context);
    const Context *state = it == contexts.end() ? nullptr : &it->second;
    const auto *row = state ? &state->traces.at(state->previous).transitions : nullptr;
    if (state && details) {
        result.observations = state->n;
        result.previous = state->previous;
        result.feedback = state->feedback;
    }
    double peak = -std::numeric_limits<double>::infinity();
    const bool uniform = !state || available.size() == 1;
    bool unseen = false;
    for (const auto &key : available) {
        double score = uniform ? 1. / available.size() : 0.;
        const Trace *t = nullptr;
        if (state) {
            auto trace = state->traces.find(key);
            if (trace != state->traces.end())
                t = &trace->second;
        }
        if (t && !uniform) {
            auto transition = row->find(key);
            const bool repeat = key == state->previous;
            double value = repeat ? state->feedback.value_or(0) : 0;
            double last = t->latest.value_or(0);
            const double features[] = {
                std::log1p(t->count),
                double(repeat),
                repeat ? std::log(state->run) : 0,
                repeat ? (state->repeats + 1.) / (state->n + 1.) : 0,
                1. / (1 + state->n - t->when),
                std::log1p(transition == row->end() ? 0 : transition->second),
                std::max(value, 0.),
                std::max(-value, 0.),
                t->gain / (1 + t->support),
                t->losses / (1 + t->support),
                t->harm / (1 + t->losses),
                std::max(last, 0.),
                std::max(-last, 0.)};
            static_assert(std::size(features) == parameters[0].weights.size());
            score = std::inner_product(std::begin(features), std::end(features),
                                       parameters[decay].weights.begin(), 0.);
        }
        unseen |= !t;
        require(result.probabilities.emplace(key, score).second);
        if (details) {
            result.evidence.emplace(key, t ? t->support : 0);
            auto &expected = result.expected[key];
            if (t && t->support)
                expected = (t->gain - t->harm) / (1 + t->support);
        }
        peak = std::max(peak, score);
    }
    // Restored traces also guarantee membership in the choice set
    if (unseen && &available != &choices) {
        size_t matched = 0;
        for (const auto &key : choices)
            if (result.probabilities.contains(key) && ++matched == available.size())
                break;
        require(matched == available.size());
    }
    if (uniform)
        return result;
    double total = 0;
    for (auto &[_, v] : result.probabilities) {
        v = std::exp(v - peak);
        total += v;
    }
    for (auto &[_, v] : result.probabilities)
        v /= total;
    return result;
}

uint64_t OutcomeLearner::record(const std::string &choice, std::optional<double> value,
                                const std::string &context) {
    validate_context(context);
    validate_record(choice, value);
    commit(choice, value, context);
    if (!value) {
        if (pending.size() == limit)
            pending.erase(pending.begin());
        pending.emplace(token, std::pair{context, choice});
    }
    return token;
}

void OutcomeLearner::validate_record(const std::string &choice, std::optional<double> value) const {
    require(std::ranges::find(choices, choice) != choices.end() &&
            std::abs(value.value_or(0)) <= 1 && token < detail::max_count);
}

void OutcomeLearner::commit(const std::string &choice, std::optional<double> value,
                            const std::string &context) {
    auto [it, inserted] = contexts.try_emplace(context);
    auto &s = it->second;
    s.token = ++token;
    if (inserted && contexts.size() > limit) {
        auto oldest =
            std::ranges::min_element(contexts, {}, [](const auto &p) { return p.second.token; });
        forget(oldest->first);
    }
    if (s.n) {
        auto &prior = s.traces.at(s.previous);
        if (s.feedback)
            prior.update(*s.feedback, parameters[decay].retention);
        ++prior.transitions[choice];
    }
    bool repeat = choice == s.previous;
    s.repeats += repeat;
    s.run = repeat ? s.run + 1 : 1;
    s.previous = choice;
    s.feedback = value;
    auto &trace = s.traces[choice];
    ++trace.count;
    trace.when = ++s.n;
}

bool OutcomeLearner::forget(const std::string &context) {
    validate_context(context);
    auto it = contexts.find(context);
    if (it == contexts.end())
        return false;
    std::erase_if(pending, [&](const auto &item) { return item.second.first == context; });
    contexts.erase(it);
    return true;
}

void OutcomeLearner::resolve(uint64_t observation, double value) {
    auto it = pending.find(observation);
    if (it == pending.end())
        throw std::invalid_argument("Unknown, expired or already resolved feedback token");
    if (!(std::abs(value) <= 1))
        throw std::invalid_argument("Consequence must be in [-1, 1]");
    auto &s = contexts.at(it->second.first);
    if (s.token == observation)
        s.feedback = value;
    else
        s.traces.at(it->second.second).update(value, parameters[decay].retention);
    pending.erase(it);
}

} // namespace semblance
