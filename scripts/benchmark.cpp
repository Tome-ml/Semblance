#include <semblance/semblance.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <new>
#include <type_traits>

using namespace semblance;

// Count live requested bytes, excluding allocator bookkeeping
static size_t live = 0;
struct alignas(std::max_align_t) Size {
    size_t bytes;
};
void *operator new(size_t size) {
    if (size > SIZE_MAX - sizeof(Size))
        throw std::bad_alloc();
    auto block = static_cast<Size *>(std::malloc(sizeof(Size) + size));
    if (!block)
        throw std::bad_alloc();
    block->bytes = size;
    live += size;
    return block + 1;
}
void operator delete(void *ptr) noexcept {
    if (ptr) {
        auto block = static_cast<Size *>(ptr) - 1;
        live -= block->bytes;
        std::free(block);
    }
}
void operator delete(void *ptr, size_t) noexcept {
    ::operator delete(ptr);
}

const std::string choices[]{"inspect", "allow", "refuse", "wait"};
const std::string contexts[]{"port", "road", "gate"};

template <class Model>
void measure(int count, const char *name, Model initial, auto predict, auto update, auto save) {
    using clock = std::chrono::steady_clock;
    auto start_bytes = live;
    std::vector<Model> actors(count, initial);
    for (auto &actor : actors)
        for (int i = 0; i < 32; ++i)
            update(actor, i);
    auto bytes = live - start_bytes;
    std::cout << count << " " << name << " " << bytes / double(count) << " retained bytes/NPC, "
              << save(actors[0]) << " serialized bytes\n";
    constexpr int operations = std::is_same_v<Model, OutcomeLearner> ? 6 : 4;
    std::array<double, 31> times[operations];
    double sink = 0;
    for (int i = 32; i < 63; ++i) {
        auto start = clock::now();
        for (auto &actor : actors)
            sink += predict(actor, i);
        auto predicted = clock::now();
        for (auto &actor : actors)
            update(actor, i);
        auto updated = clock::now();
        for (auto &actor : actors)
            sink += save(actor);
        auto saved = clock::now();
        using ms = std::chrono::duration<double, std::milli>;
        times[0][i - 32] = ms(predicted - start).count();
        times[1][i - 32] = ms(updated - predicted).count();
        times[2][i - 32] = ms(saved - updated).count();
        times[3][i - 32] = ms(updated - start).count();
    }
    if constexpr (std::is_same_v<Model, OutcomeLearner>) {
        std::vector<std::string> snapshots;
        std::vector<uint64_t> tokens(count);
        for (auto &actor : actors)
            snapshots.push_back(actor.save());
        for (int i = 32; i < 63; ++i) {
            for (int j = 0; j < count; ++j)
                tokens[j] = actors[j].record(choices[i % 4], {}, contexts[i % 3]);
            auto start = clock::now();
            for (int j = 0; j < count; ++j)
                actors[j].resolve(tokens[j], (i % 5 - 2) / 2.);
            auto resolved = clock::now();
            for (const auto &snapshot : snapshots)
                OutcomeLearner::restore(snapshot);
            using ms = std::chrono::duration<double, std::milli>;
            times[4][i - 32] = ms(resolved - start).count();
            times[5][i - 32] = ms(clock::now() - resolved).count();
        }
    }
    if (!(sink > 0))
        std::abort();
    const char *labels[] = {"predict", "update", "save", "predict + update", "resolve", "restore"};
    for (int i = 0; i < operations; ++i) {
        auto &t = times[i];
        std::ranges::sort(t);
        std::cout << labels[i] << " median " << t[15] << " p95 " << t[29] << " ms\n";
    }
}

int main() {
    for (int n : {100, 1000, 10000}) {
        measure(
            n, "Bayesian", std::array{Preferences(4), Preferences(4), Preferences(4)},
            [](auto &a, int i) { return a[i % 3].predict().probabilities[0]; },
            [](auto &a, int i) { a[i % 3].observe(i % 4); },
            [](auto &a) { return a[0].save().size() + a[1].save().size() + a[2].save().size(); });
        measure(
            n, "Outcome", OutcomeLearner({"inspect", "allow", "refuse", "wait"}),
            [](auto &a, int i) { return a.predict(contexts[i % 3]).probabilities.at(choices[0]); },
            [](auto &a, int i) { a.record(choices[i % 4], (i % 5 - 2) / 2., contexts[i % 3]); },
            [](auto &a) { return a.save().size(); });
    }
}
