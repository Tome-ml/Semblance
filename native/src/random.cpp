#include <semblance/semblance.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace semblance {
namespace {
// Python appends the SHA512 digest of the UTF8 seed
using Block = std::array<uint64_t, 8>;
constexpr Block initial{
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};
constexpr uint64_t constants[]{
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
};
Block digest(std::string_view key) {
    using std::rotr;
    Block hash = initial;
    std::vector<uint8_t> padded(key.begin(), key.end());
    padded.push_back(128);
    while (padded.size() % 128 != 112)
        padded.push_back(0);
    padded.resize(padded.size() + 8); // The length field reserves 128 bits
    uint64_t bits = key.size() * 8;
    for (int i = 7; i >= 0; --i)
        padded.push_back(uint8_t(bits >> (8 * i)));
    for (size_t offset = 0; offset < padded.size(); offset += 128) {
        uint64_t w[80]{};
        for (int i = 0; i < 128; ++i)
            w[i / 8] = (w[i / 8] << 8) | padded[offset + i];
        for (int i = 16; i < 80; ++i) {
            auto x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rotr(x, 1) ^ rotr(x, 8) ^ (x >> 7)) + w[i - 7] +
                   (rotr(y, 19) ^ rotr(y, 61) ^ (y >> 6));
        }
        auto [a, b, c, d, e, f, g, h] = hash;
        for (int i = 0; i < 80; ++i) {
            auto x = h + (rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41)) + ((e & f) ^ (~e & g)) +
                     constants[i] + w[i];
            auto y = (rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + x;
            d = c;
            c = b;
            b = a;
            a = x + y;
        }
        Block sum{a, b, c, d, e, f, g, h};
        for (int i = 0; i < 8; ++i)
            hash[i] += sum[i];
    }
    return hash;
}
} // namespace

// Python seeds MT19937 with the least significant word first
Random::Random(std::string_view seed) {
    const auto hash = digest(seed);
    std::vector<uint32_t> keys;
    keys.reserve(2 * hash.size() + (seed.size() + 3) / 4);
    for (auto it = hash.rbegin(); it != hash.rend(); ++it) {
        keys.push_back(uint32_t(*it));
        keys.push_back(uint32_t(*it >> 32));
    }
    while (seed.starts_with('\0'))
        seed.remove_prefix(1);
    for (size_t i = 0; i < seed.size(); ++i) {
        if (i % 4 == 0)
            keys.push_back(0);
        keys.back() |= uint32_t(uint8_t(seed[seed.size() - 1 - i])) << ((i % 4) * 8);
    }
    words[0] = 19650218;
    for (uint32_t i = 1; i < words.size(); ++i)
        words[i] = 1812433253u * (words[i - 1] ^ (words[i - 1] >> 30)) + i;
    size_t pos = 1;
    auto mix = [&](uint32_t multiplier, uint32_t add) {
        auto prior = words[pos - 1];
        words[pos] = (words[pos] ^ ((prior ^ (prior >> 30)) * multiplier)) + add;
        if (++pos == words.size()) {
            words[0] = words.back();
            pos = 1;
        }
    };
    for (size_t j = 0; j < std::max(keys.size(), words.size()); ++j) {
        size_t k = j % keys.size();
        mix(1664525, keys[k] + uint32_t(k));
    }
    for (size_t j = 1; j < words.size(); ++j)
        mix(1566083941, 0u - uint32_t(pos));
    words[0] = 0x80000000;
}

uint32_t Random::next() {
    if (cursor == words.size()) {
        for (size_t i = 0; i < words.size(); ++i) {
            auto pair = (words[i] & 0x80000000) | (words[(i + 1) % words.size()] & 0x7fffffff);
            words[i] =
                words[(i + 397) % words.size()] ^ (pair >> 1) ^ ((pair & 1) ? 0x9908b0df : 0);
        }
        cursor = 0;
    }
    auto n = words[cursor++];
    n ^= n >> 11;
    n ^= (n << 7) & 0x9d2c5680;
    n ^= (n << 15) & 0xefc60000;
    return n ^ (n >> 18);
}

double Random::uniform(double low, double high) {
    auto first = next() >> 5;
    double u = (first * 67108864. + (next() >> 6)) / 9007199254740992.;
    return low + (high - low) * u;
}

double Random::triangular(double r) {
    double u = uniform();
    if (u > .5)
        return r - 2 * r * std::sqrt((1 - u) * .5);
    return -r + 2 * r * std::sqrt(u * .5);
}

double Random::gamma(double shape) {
    if (!(shape > 1 && shape <= 1000))
        throw std::invalid_argument("Expected a shape in (1,1000]");
    double k = std::sqrt(2 * shape - 1), offset = shape - std::log(4.);
    for (;;) {
        double u = uniform();
        if (!(u > 1e-7 && u < .9999999))
            continue;
        double v = std::log(u / (1 - u)) / k, x = shape * std::exp(v), z = u * u * (1 - uniform());
        double score = offset + (shape + k) * v - x;
        if (score + (1 + std::log(4.5)) - 4.5 * z >= 0 || score >= std::log(z))
            return x;
    }
}

double Random::beta(double a, double b) {
    double x = gamma(a);
    return x / (x + gamma(b));
}

Profile Profile::individual(std::string_view id) {
    Random rng("physiology/" + std::string(id));
    Profile p;
    p.resting = rng.uniform(.04, .12);
    p.sensitivity = rng.uniform(.8, 1.2);
    p.recovery *= rng.uniform(.9, 1.1);
    return p;
}
} // namespace semblance
