#pragma once
#include <semblance/semblance.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace semblance::detail {
inline constexpr uint64_t max_count = (1ULL << 53) - 1;

// Count Unicode code points so limits agree with Python len(str)
inline bool utf8(std::string_view text, size_t limit = SIZE_MAX, bool name = false) {
    unsigned remaining = 0, point = 0;
    bool named = false;
    unsigned low = 0x80, high = 0xbf;
    for (unsigned char byte : text) {
        if (remaining) {
            if (byte < low || byte > high)
                return false;
            low = 0x80;
            high = 0xbf;
            point = (point << 6) | (byte & 0x3f);
            --remaining;
        } else {
            if (!limit || (byte >= 0x80 && byte < 0xc2) || byte > 0xf4)
                return false;
            --limit;
            remaining = (byte >= 0x80) + (byte >= 0xe0) + (byte >= 0xf0);
            point = remaining ? byte & (0x3f >> remaining) : byte;
            // Exclude overlong encodings, surrogate code points and values above U+10FFFF
            if (byte == 0xe0)
                low = 0xa0;
            if (byte == 0xed)
                high = 0x9f;
            if (byte == 0xf0)
                low = 0x90;
            if (byte == 0xf4)
                high = 0x8f;
        }
        if (name && !remaining) {
            if (!point)
                return false;
            // Match Python str.isspace() independently of the host locale
            named |= !((point >= 9 && point <= 13) || (point >= 28 && point <= 32) ||
                       point == 0x85 || point == 0xa0 || point == 0x1680 ||
                       (point >= 0x2000 && point <= 0x200a) || point == 0x2028 || point == 0x2029 ||
                       point == 0x202f || point == 0x205f || point == 0x3000);
        }
    }
    return remaining == 0 && (!name || named);
}

inline bool valid_name(std::string_view text) {
    return utf8(text, SIZE_MAX, true);
}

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
