#include "internal.hpp"

namespace semblance {
using namespace detail;

namespace {
constexpr double dwell_gap = 3, dwell_half_life = 25;
constexpr double exposure_half_life = 480, pressure_half_life = 80;
constexpr double followup_start = 59, followup_end = 61;
constexpr double minimum_change = .05;
constexpr double measurement_retention = .95;
constexpr double recovery_adjustment = .2, response_adjustment = .2;
} // namespace

bool Character::valid_context(std::string_view key) {
    return !key.empty() && utf8(key, 64);
}

Expectation Character::measurement_prior(const std::string &key) const {
    auto it = measurements.find(key);
    return it == measurements.end() ? Expectation{} : it->second;
}

bool Character::separate_measurements() const {
    return !measurements.empty() || std::ranges::any_of(beliefs[false], [](const auto &row) {
        return measurement_label(row.first);
    });
}

void Character::validate(const Profile &p) {
    require(p.resting >= 0 && p.resting <= .5 && p.sensitivity >= .25 && p.sensitivity <= 2 &&
            p.coupling >= 0 && p.coupling <= .2);
    for (double half : {p.onset, p.recovery, p.strain, p.physical})
        require(half >= 1 && half <= 600);
}

void Character::reset_body(double now) {
    require(std::isfinite(now));
    if (!physiology)
        return;
    *physiology = Physiology{.profile = physiology->profile, .time = now, .exertion = {}};
    samples.clear();
    pending.reset();
    last_sample.reset();
    body_context.clear();
}

void Character::advance_body(double now, double demand, std::optional<double> exertion) {
    advance_profile(now, demand, exertion, {});
}

void Character::advance_profile(double now, double demand, std::optional<double> exertion,
                                std::optional<double> adjustment) {
    require(std::isfinite(now) && valid(demand) && valid(exertion.value_or(0)));
    if (!physiology)
        return;
    if (!physiology->time || now < *physiology->time)
        return reset_body(now);
    auto &b = *physiology;
    double dt = now - *b.time;
    b.time = now;
    if (demand || exertion.value_or(0))
        pending.reset();
    if (!dt)
        return;
    if (!std::isfinite(dt))
        return reset_body(now);
    const auto &p = b.profile;
    b.demand = demand;
    double target = unit(demand * p.sensitivity);
    if (!adjustment)
        adjustment = body_context.empty()
                         ? 0
                         : measurement_prior(recovery_prefix + body_context).influence();
    bool rising = target > b.acute;
    double half = rising ? p.onset : p.recovery * (1 + recovery_adjustment * *adjustment);
    double k = std::log(2.) / half, j = std::log(2.) / p.strain;
    double a = std::exp(-k * dt), s = std::exp(-j * dt);
    double cross = std::abs(k - j) < 1e-10 ? j * dt * s : j * (a - s) / (j - k);
    b.strain = unit(target + (b.strain - target) * s + (b.acute - target) * cross);
    b.acute = unit(target + (b.acute - target) * a);
    if (rising)
        b.peak = b.acute;
    if (exertion)
        b.exertion = unit(*exertion + (b.exertion.value_or(0) - *exertion) *
                                          std::exp(-std::log(2.) * dt / p.physical));
    else
        b.exertion.reset();
}

void Character::cue(double intensity, double familiarity, double influence) {
    auto &b = *physiology;
    if (!intensity)
        return;
    pending.reset();
    if (intensity < 0)
        b.acute *= 1 + intensity;
    else {
        double pulse =
            intensity * b.profile.sensitivity * (1 + response_adjustment * familiarity * influence);
        if (pulse > b.acute)
            b.acute = b.peak = unit(pulse);
    }
}

std::optional<Expectation> Character::measure(const Measurement &s) {
    return measure_sample(s, nullptr, nullptr);
}

std::optional<Expectation> Character::measure_sample(const Measurement &s, Expectation *prior,
                                                     bool *outcome) {
    require(std::isfinite(s.time) && valid(s.excess) && valid_context(s.context));
    if (!physiology || (last_sample && s.time <= *last_sample) ||
        (physiology->time && s.time < *physiology->time))
        return {};
    const bool independent = s.independent && !s.contaminated;
    std::string label;
    bool adverse = false;
    Expectation before, after;
    if (independent) {
        if (s.followup) {
            if (pending && pending->context == s.context &&
                s.time - pending->time >= followup_start &&
                s.time - pending->time <= followup_end) {
                label = recovery_prefix + s.context;
                adverse = s.excess > pending->excess / 2;
            }
        } else if (s.excess >= minimum_excess) {
            auto it = std::ranges::find(samples, s.context, &Measurement::context);
            if (it != samples.end() && s.time - it->time > followup_end &&
                std::abs(s.excess - it->excess) >= minimum_change) {
                label = response_prefix + s.context;
                adverse = s.excess > it->excess;
            }
        }
        if (!label.empty()) {
            before = measurement_prior(label);
            after = before.updated(adverse, measurement_retention, 1.);
        }
        advance(s.time);
    }
    pending.reset();
    last_sample = s.time;
    if (independent && !s.followup && s.excess >= minimum_excess) {
        pending = s;
        auto it = std::ranges::find(samples, s.context, &Measurement::context);
        if (it == samples.end()) {
            if (samples.size() == sample_limit)
                samples.pop_front();
            samples.push_back(s);
        } else
            *it = s;
    }
    if (label.empty())
        return {};
    if (prior)
        *prior = before;
    if (outcome)
        *outcome = adverse;
    if (!learning)
        return before;
    measurements.insert_or_assign(label, after);
    return after;
}

std::pair<double, double> Character::context(const std::string &key, double now, double demand) {
    require(valid_context(key) && std::isfinite(now) && valid(demand));
    require(places.empty() || now >= places.back().time);
    auto it = std::ranges::find(places, key, &Trace::key);
    double residual = 0, exposure = 0;
    if (it != places.end()) {
        const double dt = now - it->time;
        const double gain = dt <= dwell_gap && it + 1 == places.end() ? 1. / dwell_half_life : 0;
        const double rate = gain + 1. / exposure_half_life, equilibrium = gain / rate;
        residual = it->impact * decay(dt, pressure_half_life);
        exposure = equilibrium + (it->amount - equilibrium) * std::pow(.5, dt * rate);
        places.erase(it);
    }
    if (places.size() == std::min(place_limit, limit ? limit : place_limit))
        places.pop_front();
    places.push_back({key, now, exposure, std::max(residual, demand)});
    return {exposure, residual};
}
} // namespace semblance
