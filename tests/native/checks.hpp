#pragma once
#include <semblance/semblance.hpp>
#include <bit>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace semblance;

inline void check(bool ok) {
    if (!ok)
        throw std::runtime_error("Semblance invariant failed");
}

inline void rejects(auto call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Expected invalid argument");
}

template <class... T> void row(T... x) {
    ((std::cout << x << " "), ...);
    std::cout << "\n";
}

// Recompute the checksum so malformed snapshots reach semantic validation
inline void set_number(std::string &data, size_t offset, uint64_t value) {
    auto write = [&](size_t at, uint64_t n) {
        for (size_t i = 0; i < 8; ++i)
            data.at(at + i) = char(n >> (8 * i));
    };
    write(offset, value);
    uint64_t hash = 14695981039346656037ULL;
    for (uint8_t byte : std::string_view(data).substr(0, data.size() - 8))
        hash = (hash ^ byte) * 1099511628211ULL;
    write(data.size() - 8, hash);
}

void check_goals();
void check_relationships();
void check_adaptation();
void check_feedback_timing();
Character check_character(bool compare);
void check_state(bool compare);
void check_actions(Character &scout, bool compare);
void exchange();
void compare_scenarios(int argc, char **argv);
