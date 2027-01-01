#pragma once
#include <semblance/semblance.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace semblance::detail {
inline constexpr uint64_t max_count = (1ULL << 53) - 1;

inline bool identifier(std::string_view name) {
    return name.size() <= 64 && name.find_first_not_of(' ') != name.npos &&
           std::ranges::all_of(name, [](unsigned char c) { return c >= 32 && c <= 126; });
}

inline bool valid(double x) {
    return x >= 0 && x <= 1;
}
inline double unit(double x) {
    return std::clamp(x, 0., 1.);
}
inline double decay(double dt, double half) {
    return std::pow(.5, dt / half);
}
inline void require(bool ok, const char *message = "Invalid Semblance observation or parameter") {
    if (!ok) [[unlikely]]
        throw std::invalid_argument(message);
}
inline constexpr double adaptation_half_life = 3600;
inline constexpr double adaptation_rate = .25;
inline constexpr double minimum_signal_weight = .01;
inline double adjusted(double danger, double tendency) {
    constexpr double danger_adjustment = .5;
    return danger + danger_adjustment * (1 - danger) * tendency * (tendency < 0 ? danger : 1.);
}

inline constexpr char recovery_prefix[] = "physiology/recovery/";
inline constexpr char response_prefix[] = "physiology/response/";
inline bool measurement_label(std::string_view key) {
    return key.starts_with(recovery_prefix) || key.starts_with(response_prefix);
}
inline constexpr size_t sample_limit = 64;
inline constexpr double minimum_excess = .05;

double stimulus_for(const Experience &);
void validate_signal(const SocialSignal &);
} // namespace semblance::detail
