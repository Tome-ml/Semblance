#pragma once
#include <semblance/semblance.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace semblance::detail {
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
inline double adjusted(double danger, double tendency) {
    return danger + .5 * (1 - danger) * tendency * (tendency < 0 ? danger : 1.);
}

double stimulus_for(const Experience &);
void validate_signal(const SocialSignal &);
} // namespace semblance::detail
