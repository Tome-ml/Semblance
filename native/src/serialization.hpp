#pragma once
#include <semblance/semblance.hpp>
#include <stdexcept>

namespace semblance::serialization {
inline void check(bool ok) {
    if (!ok)
        throw std::invalid_argument("Invalid Semblance snapshot");
}

inline uint64_t checksum(std::string_view bytes) {
    uint64_t n = 14695981039346656037ULL;
    for (uint8_t c : bytes)
        n = (n ^ c) * 1099511628211ULL;
    return n;
}

// Python decodes snapshot strings as strict UTF-8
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

inline bool valid_owner(std::string_view id) {
    return id.find_first_not_of(" \t\n\r\v\f") != id.npos && id.find('\0') == id.npos;
}

inline bool valid_name(std::string_view text) {
    return utf8(text, SIZE_MAX, true);
}

template <class IO, class P> void traits_io(IO &io, P &p) {
    io(p.valence_sensitivity, p.arousal_sensitivity, p.half_life, p.agency, p.affiliation,
       p.caution, p.social_susceptibility);
}
template <class IO, class B> void body_io(IO &io, B &b) {
    auto &p = b.profile;
    io(p.resting, p.sensitivity, p.onset, p.recovery, p.strain, p.physical, p.coupling, b.acute,
       b.strain, b.peak, b.demand, b.time, b.exertion);
}
template <class IO, class T> void sample_io(IO &io, T &s) {
    io(s.time, s.context, s.excess, s.independent, s.contaminated, s.followup);
}
template <class IO, class T> void event_io(IO &io, T &e) {
    io(e.time, e.label, e.valence, e.arousal, e.outcome, e.control, e.uncertainty, e.danger,
       e.weight, e.stimulus);
}
template <class IO, class E> void evidence_io(IO &io, E &e) {
    io(e.exposure, e.reliability, e.reliability_weight, e.benefit, e.benefit_weight, e.harm,
       e.harm_weight);
}
inline constexpr std::array expressions{"alarm", "reassurance", "ambiguity"};

} // namespace semblance::serialization
