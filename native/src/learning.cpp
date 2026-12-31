#include "internal.hpp"
#include <numeric>
namespace semblance {
using namespace detail;

double Expectation::uncertainty() const {
    double p = probability();
    return std::sqrt(p * (1 - p) / (support + 3));
}

Expectation Expectation::updated(bool outcome, double retention, double weight) const {
    require(consistent() && observations + 1 < (1ULL << 53) && valid(retention) && valid(weight) &&
            weight > 0);
    return {adverse * retention + weight * outcome, support * retention + weight, observations + 1};
}

Preferences::Preferences(size_t categories, double r) : retention(r) {
    require(categories >= 2 && categories <= weights.max_size() && valid(r),
            "Expected a valid category count of at least two and retention in [0, 1]");
    weights.resize(categories);
}

Preference Preferences::predict() const {
    double mass = std::accumulate(weights.begin(), weights.end(), 0.);
    Preference p{weights, observations, mass};
    const double total = mass + weights.size();
    for (double &x : p.probabilities) {
        x = (x + 1) / total;
        if (x == 1)
            x = 1 - 1 / total;
    }
    return p;
}

double Preference::uncertainty(size_t choice) const {
    double p = probabilities.at(choice);
    return std::sqrt(p * (1 - p) / (evidence + (probabilities.size() + 1)));
}

double Preference::majority_lower_bound(size_t choice) const {
    const double margin = std::max(0., probabilities.at(choice) - .5);
    const double deviation = uncertainty(choice);
    return margin ? margin * margin / (margin * margin + deviation * deviation) : 0;
}

Preference Preferences::observe(size_t choice) {
    require(choice < weights.size() && observations < (1ULL << 53) - 1);
    auto prior = predict();
    if (retention != 1)
        for (auto &x : weights)
            x *= retention;
    weights[choice] += 1;
    ++observations;
    return prior;
}

Expectation Character::expectation(const std::string &key, bool witnessed) const {
    const auto &channel = beliefs[witnessed];
    auto it = channel.find(key);
    return it == channel.end() ? Expectation{} : it->second;
}

Expectation Character::learn(const std::string &key, bool adverse, bool witnessed, double retention,
                             double weight) {
    require(!key.empty());
    auto &channel = beliefs[witnessed];
    const auto it = channel.lower_bound(key);
    const auto prior = it != channel.end() && it->first == key ? it->second : Expectation{};
    const auto posterior = prior.updated(adverse, retention, weight);
    if (!learning)
        return prior;
    return channel.insert_or_assign(it, key, posterior)->second;
}
} // namespace semblance
