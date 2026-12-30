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
        for (int i = 0; i < 32; ++i) {
            predict(actor, i);
            update(actor, i);
            save(actor);
        }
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
        for (int i = 0; i < 63; ++i) {
            for (int j = 0; j < count; ++j)
                tokens[j] = actors[j].record(choices[i % 4], {}, contexts[i % 3]);
            auto start = clock::now();
            for (int j = 0; j < count; ++j)
                actors[j].resolve(tokens[j], (i % 5 - 2) / 2.);
            auto resolved = clock::now();
            for (const auto &snapshot : snapshots)
                OutcomeLearner::restore(snapshot);
            auto restored = clock::now();
            if (i < 32)
                continue;
            using ms = std::chrono::duration<double, std::milli>;
            times[4][i - 32] = ms(resolved - start).count();
            times[5][i - 32] = ms(restored - resolved).count();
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

void time_batch(int count, const char *label, auto run) {
    using clock = std::chrono::steady_clock;
    std::array<double, 31> times;
    double sink = 0;
    for (int tick = 0; tick < 63; ++tick) {
        auto start = clock::now();
        sink += run(tick);
        if (tick >= 32)
            times[tick - 32] =
                std::chrono::duration<double, std::milli>(clock::now() - start).count();
    }
    if (!(sink > 0))
        std::abort();
    std::ranges::sort(times);
    std::cout << label << " median " << times[15] << " p95 " << times[29] << " ms, "
              << times[15] * 1000 / count << " us/NPC\n";
}

void responses(int count) {
    std::vector<Character> guards(count, Character("guard", {}, false, 32));
    std::cout << count << " NPCs\n";
    time_batch(count, "respond", [&](int tick) {
        Experience event{.time = double(tick),
                         .label = "delivery",
                         .valence = 0,
                         .arousal = .12,
                         .danger = .4,
                         .consequence = tick % 5 ? 1. : -1.,
                         .location = "port",
                         .other_id = std::to_string(tick % 4)};
        double sum = 0;
        for (auto &guard : guards)
            sum += guard.respond(event).avoidance;
        return sum;
    });
}

void snapshots(std::vector<Character> &guards) {
    int count = int(guards.size());
    auto snapshot = guards.front().save();
    std::cout << snapshot.size() << " serialized bytes\n";
    time_batch(count, "save", [&](int) {
        size_t bytes = 0;
        for (auto &guard : guards)
            bytes += guard.save().size();
        return bytes;
    });
    time_batch(count, "restore", [&](int) {
        for (auto &guard : guards)
            guard = Character::restore(snapshot);
        return count;
    });
}

void goal_state(std::vector<Character> &guards) {
    snapshots(guards);
    int count = int(guards.size());
    if (guards.front().goals().empty())
        return;
    time_batch(count, "priority + progress", [&](int tick) {
        double x = (tick % 8) / 8.;
        for (auto &guard : guards)
            guard.update_goal("0", {.priority = x, .progress = x});
        return count;
    });
    time_batch(count, "suspend + resume", [&](int) {
        for (auto &guard : guards) {
            guard.update_goal("0", {.active = false});
            guard.update_goal("0", {.active = true});
        }
        return count;
    });
}

void actions(int count, int size, std::string_view mode, int goals = -1) {
    const bool enabled = mode != "off";
    const double influence = mode == "on" || mode == "restricted" ? .2 : 0;
    std::vector<Action> options;
    std::vector<std::string> names;
    int links = goals == 4 || goals == 16 ? 3 : int(goals > 0);
    for (int i = 0; i < size; ++i) {
        names.push_back(std::to_string(i));
        options.push_back(
            {.name = names.back(), .bias = double(i) / size, .avoidance = .5, .initiative = -.3});
        constexpr double weights[] = {.5, -.25, .125};
        for (int j = 0; j < links; ++j)
            options.back().goals.emplace_back(std::to_string((i + j) % goals), weights[j]);
    }
    auto initial = live;
    std::vector<Character> guards(count, Character("guard", {}, enabled));
    std::vector<Decision> decisions;
    decisions.reserve(count);
    for (auto &guard : guards)
        decisions.push_back(guard.respond({.time = 0,
                                           .label = "delivery",
                                           .valence = 0,
                                           .arousal = .12,
                                           .danger = .4,
                                           .consequence = -1.,
                                           .location = "port",
                                           .other_id = "0"}));
    if (goals >= 0) {
        auto before = live;
        for (auto &guard : guards)
            for (int i = 0; i < goals; ++i)
                guard.set_goal({std::to_string(i)});
        double extra = goals ? (live - before) / double(count * goals) : 0;
        std::cout << count << " NPCs, " << goals << " goals, " << links << " links/action, "
                  << (live - initial) / double(count) - sizeof(Decision) << " bytes/NPC, " << extra
                  << " bytes/goal\n";
    }
    std::vector<OutcomeLearner> models;
    if (enabled) {
        if (mode == "restricted")
            for (int i = size; i < 256; ++i)
                names.push_back(std::to_string(i));
        OutcomeLearner model(names);
        for (int i = 0; i < 32; ++i)
            model.record(names[i % size], (i % 5 - 2) / 2., "port");
        models.assign(count, model);
    }
    auto evaluate = [&](int i) {
        return guards[i].evaluate_actions(decisions[i], options, enabled ? &models[i] : nullptr,
                                          "port", influence);
    };
    auto start = live;
    auto sample = evaluate(0);
    auto bytes = live - start + sizeof(sample);
    std::cout << size << " actions, prediction=" << mode << ", " << bytes
              << " retained bytes/result\n";
    for (bool rank : {false, true}) {
        if (goals >= 0 && rank)
            break;
        time_batch(count, rank ? "evaluate + rank" : "evaluate + best", [&](int) {
            size_t sum = 0;
            for (int i = 0; i < count; ++i) {
                auto result = evaluate(i);
                sum += rank ? result.ranked().front().name.size() : result.best->size();
            }
            return sum;
        });
    }
    if (goals >= 0 && !enabled)
        goal_state(guards);
}

void relationships(int n, int count) {
    auto start = live;
    std::vector<Character> guards(n, Character("guard", {}, true, 32));
    for (auto &g : guards)
        g.set_goal({"watch"});
    auto empty = live;
    for (auto &g : guards)
        for (int i = 0; i < count; ++i)
            g.interact({0, std::to_string(i), "p" + std::to_string(i), .5, 1});
    std::cout << n << " NPCs, " << count << " relationships, " << (live - start) / double(n)
              << " bytes/NPC, " << (count ? (live - empty) / double(n * count) : 0)
              << " bytes/relationship, " << guards.front().save().size() << " serialized bytes\n";
    auto decision =
        Character("guard").respond({.time = 0, .label = "delivery", .arousal = .12, .danger = .4});
    std::vector<Action> options;
    for (int i = 0; i < 4; ++i)
        options.push_back({.name = choices[i], .bias = i / 4., .avoidance = .5});
    auto evaluate = [&](const char *label, OutcomeLearner *learner = nullptr) {
        time_batch(n, label, [&](int) {
            size_t sum = 0;
            for (auto &g : guards)
                sum += g.evaluate_actions(decision, options, learner, "", learner ? .2 : 0)
                           .best->size();
            return sum;
        });
    };
    if (!count) {
        time_batch(n, "signal", [&](int tick) {
            SocialSignal cue{tick * 30., std::to_string(tick), "p0",
                             "guard",    Expression::alarm,    .6};
            for (auto &g : guards)
                g.receive(cue);
            return n;
        });
        evaluate("plain");
        return;
    }
    const auto target = "p" + std::to_string(count / 2);
    time_batch(n, "lookup", [&](int) {
        double sum = 0;
        for (auto &g : guards)
            sum += g.relationship(target).trust();
        return sum;
    });
    for (auto &a : options) {
        a.other_id = target;
        a.trust = .5;
        a.threat = -.25;
    }
    evaluate("social");
    for (auto &a : options)
        a.goals.emplace_back("watch", .25);
    evaluate("social + goal");
    OutcomeLearner model({"inspect", "allow", "refuse", "wait"});
    for (int i = 0; i < 32; ++i)
        model.record(choices[i % 4], .5);
    evaluate("social + goal + learn", &model);
    auto snapshot = guards.front().save();
    time_batch(n, "save", [&](int) {
        size_t size = 0;
        for (auto &g : guards)
            size += g.save().size();
        return size;
    });
    time_batch(n, "restore", [&](int) {
        for (auto &g : guards)
            g = Character::restore(snapshot);
        return n;
    });
    for (bool witnessed : {false, true})
        time_batch(n, witnessed ? "witnessed" : "direct", [&](int tick) {
            Interaction e{double(tick + 64 * witnessed),
                          "e" + std::to_string(tick + 64 * witnessed), target, .5, 1};
            if (witnessed) {
                e.recipient_id = "peer";
                e.weight = .5;
            }
            size_t sum = 0;
            for (auto &g : guards)
                sum += g.interact(e);
            return sum;
        });
    time_batch(n, count == 64 ? "evict + create" : "create + remove", [&](int tick) {
        auto id = "n" + std::to_string(tick);
        Interaction e{double(tick + 128), id, id, .5, 1};
        for (auto &g : guards) {
            g.interact(e);
            if (count < 64)
                g.forget_relationship(id);
        }
        return n;
    });
}

void adaptation(int n, int count) {
    auto population = [&](bool enabled) {
        std::vector<Character> guards(n, Character("guard", {}, true, 1));
        for (auto &g : guards) {
            g.set_adaptation(enabled);
            for (int i = 0; i < count; ++i)
                g.observe({.time = 0,
                           .label = std::to_string(i),
                           .outcome = enabled ? std::optional(true) : std::nullopt,
                           .adaptation_id = enabled ? uint64_t(i + 1) : 0});
        }
        return guards;
    };
    size_t plain;
    {
        auto control = population(false);
        plain = live;
    }
    auto guards = population(true);
    auto used = live - plain;
    std::cout << n << " NPCs, " << count << " contexts, " << used / double(n)
              << " additional bytes/NPC\n";
    time_batch(n, "respond", [&](int tick) {
        Experience cue{.time = double(tick), .label = "0", .arousal = .1, .danger = .5};
        double sum = 0;
        for (auto &g : guards)
            sum += g.respond(cue).self_preservation;
        return sum;
    });
    time_batch(n, "lookup + recovery", [&](int tick) {
        double sum = 0;
        for (auto &g : guards)
            sum += g.adaptation_at("0", tick + 3600).effective;
        return sum;
    });
    snapshots(guards);
    if (!count)
        return;
    time_batch(n, "observe harm", [&](int tick) {
        Experience e{.time = double(tick + 100),
                     .label = "0",
                     .outcome = true,
                     .adaptation_id = uint64_t(tick + 100)};
        for (auto &g : guards)
            g.observe(e);
        return n;
    });
    time_batch(n, "observe + resolve safe", [&](int tick) {
        Experience e{
            .time = double(tick + 200), .label = "0", .adaptation_id = uint64_t(tick + 200)};
        for (auto &g : guards) {
            g.observe(e);
            g.resolve_adaptation(e.adaptation_id, e.time, false);
        }
        return n;
    });
}

void runtime(int n, int count) {
    std::vector<Character> guards(n, Character("guard", {}, false, 32));
    for (int tick = 0; tick < count; ++tick) {
        Experience event{double(tick), std::to_string(tick), 0, .12, true, .5, .5, .4};
        for (auto &guard : guards)
            guard.observe(event);
    }
    std::cout << n << " NPCs, " << count << " events each\n";
    time_batch(n, "inspect", [&](int) {
        size_t bytes = 0;
        for (auto &guard : guards)
            bytes += guard.inspect().character_id.size();
        return bytes;
    });
    snapshots(guards);
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--runtime") {
        for (int n : {1, 100, 1000, 10000})
            for (int count : {0, 8, 32})
                runtime(n, count);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--adaptation") {
        for (int n : {1, 100, 1000, 10000})
            for (int count : {0, 4, 32})
                adaptation(n, count);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--relationships") {
        for (int n : {100, 1000, 10000})
            for (int count : {0, 1, 4, 16, 64})
                if (n == 100 || count == 0 || count == 4)
                    relationships(n, count);
        return 0;
    }
    bool goals = argc == 2 && std::string_view(argv[1]) == "--goals";
    if (argc > 1 && !goals && (argc != 2 || std::string_view(argv[1]) != "--actions"))
        return 1;
    for (int n : {100, 1000, 10000}) {
        if (goals) {
            for (int g : {0, 1, 4, 8, 16})
                for (auto mode : {"off", "on"})
                    actions(n, g ? std::max(g, 2) : 4, mode, g);
            continue;
        }
        if (argc > 1) {
            responses(n);
            for (int size : {2, 4, 8, 16})
                for (auto mode : {"off", "zero", "on", "restricted"})
                    actions(n, size, mode);
            continue;
        }
        measure(
            n, "Preference", std::array{Preferences(4), Preferences(4), Preferences(4)},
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
