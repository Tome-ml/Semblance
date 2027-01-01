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

inline bool valid_owner(std::string_view id) {
    return id.find_first_not_of(" \t\n\r\v\f") != id.npos && id.find('\0') == id.npos;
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
