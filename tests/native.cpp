#include <semblance/semblance.hpp>
#include <bit>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace semblance;

static void check(bool ok) {
    if (!ok)
        throw std::runtime_error("Semblance invariant failed");
}

static void rejects(auto call) {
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

// Keep the checksum valid so malformed fixtures reach the state checks
static void set_number(std::string &data, size_t offset, uint64_t value) {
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

static void compare_actions() {
    bool decay, fresh;
    std::string names;
    double danger, influence;
    size_t count;
    while (std::cin >> decay >> names >> danger >> influence >> fresh >> count) {
        Character actor("guard", {}, true);
        auto d = actor.respond({.time = 0, .label = "cue", .danger = danger});
        std::vector<std::string> choices;
        for (char name : names)
            choices.emplace_back(1, name);
        OutcomeLearner model(choices, 32, decay);
        for (size_t i = 0; i < count; ++i) {
            std::string key;
            double value;
            std::cin >> key >> value;
            model.record(key, value);
        }
        actor = Character::restore(actor.save());
        model = OutcomeLearner::restore(model.save());
        std::cin >> count;
        std::vector<Action> options(count);
        for (auto &a : options)
            std::cin >> a.name >> a.bias >> a.self_preservation >> a.avoidance >> a.available;
        check(!std::cin.fail());
        const auto context = fresh ? "new" : "";
        auto result = actor.evaluate_actions(d, options, &model, context, influence);
        const auto ranked = result.ranked();
        check(ranked.empty() ? !result.best : result.best == ranked.front().name);
        std::string eligible, excluded, order;
        for (const auto &s : result.scores)
            eligible += s.name;
        for (const auto &name : result.excluded)
            excluded += name;
        for (const auto &s : ranked)
            order += s.name;
        row(result.best.value_or("-"), eligible.empty() ? "-" : eligible,
            excluded.empty() ? "-" : excluded, order.empty() ? "-" : order,
            model.predict(context).observations);
        for (const auto &s : result.scores)
            row(s.score, s.probability.value(), s.learned);
    }
}

static void check_goals() {
    Character actor("guard", {}, true, 4, Profile{});
    auto d = actor.respond({1, "delivery", -.2, .3, true});
    actor.set_goal({"b", .5, 1, .25});
    actor.set_goal({"a"});
    Action patrol{.name = "patrol", .bias = -.25, .goals = {{"b", -1}, {"a", 1}, {"missing", 1}}};
    Action cover{.name = "cover", .goals = {{"b", 1}}};
    OutcomeLearner model({"patrol", "cover"});
    auto token = model.record("patrol");
    const auto saved = actor.save(), history = model.save();
    for (int i = 0; i < 3; ++i) {
        auto r = actor.evaluate_actions(d, {patrol, cover}, &model, "", .5, true);
        auto &s = r.scores[0];
        check(s.goals.size() == 2 && s.goals[0].name == "a" &&
              s.goals[1].effective_priority == .375);
        check(s.goals[1].contribution == -.375 && s.goal_utility == .625);
        check(s.score == s.behavioral() + s.learned + s.goal_utility);
        cover.available = !cover.available;
    }
    check(actor.save() == saved && model.save() == history);
    for (auto id : {"", " ", "a\t", "a", "\xc3\xa9"})
        rejects([&] { actor.set_goal({id}); });
    rejects([&] { actor.set_goal({"done", 1, 1, 1}); });
    rejects([&] { actor.remove_goal("missing"); });
    rejects([&] { actor.update_goal("missing", {.active = true}); });
    rejects([&] { actor.update_goal("a", {}); });
    cover.goals.emplace_back("b", 1);
    rejects([&] { actor.evaluate_actions(d, {cover}); });
    for (double v : {1.1, -1.1, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
        rejects([&] { actor.update_goal("a", {.priority = v, .progress = 1}); });
        rejects([&] { actor.update_goal("b", {.motivation = v}); });
        rejects([&] { actor.update_goal("b", {.progress = v}); });
        cover.goals = {{"a", v}};
        rejects([&] { actor.evaluate_actions(d, {cover}); });
    }
    check(actor.save() == saved);
    // Each SC03 record stores two names of one byte each, three doubles and a flag
    for (auto [offset, value] : std::vector<std::pair<size_t, uint64_t>>{
             {84, 65}, {33, std::bit_cast<uint64_t>(-1.)}, {17, std::bit_cast<uint64_t>(1.)}}) {
        auto bad = saved;
        set_number(bad, bad.size() - offset, value);
        rejects([&] { Character::restore(bad); });
    }
    auto duplicate = saved;
    duplicate[duplicate.size() - 34] = 'a';
    set_number(duplicate, duplicate.size() - 84, 2);
    rejects([&] { Character::restore(duplicate); });
    actor.update_goal("a", {.active = false});
    actor = Character::restore(actor.save());
    check(!actor.goals()[0].active && actor.goals()[1].progress == .25);
    actor.update_goal("a", {.active = true});
    check(actor.save() == saved);
    model.resolve(token, -1);
    actor.update_goal("b", {.progress = 1});
    rejects([&] { actor.update_goal("b", {.progress = 1}); });
    check(actor.evaluate_actions(d, {patrol}).scores[0].goal_utility == 1);
    actor.remove_goal("a");
    check(actor.evaluate_actions(d, {patrol}).scores[0].score == -.25);
}

static void compare_goals(int count) {
    Random rng("harbor/goals");
    Character actor("guard", {}, true);
    auto decision = actor.respond({.time = 0, .label = "cue", .danger = .6});
    actor.set_goal({"a"});
    actor.set_goal({.name = "c", .motivation = decision.self_preservation});
    const std::vector<std::string> names{"x", "y", "z", "w"};
    OutcomeLearner model(names);
    uint64_t token = 0;
    for (int i = 0; i < count; ++i) {
        if (i % 5 == 0) {
            int phase = i / 5 % 10;
            double x = rng.uniform();
            if (phase == 0 || phase == 5)
                actor.set_goal({"b", x});
            else if (phase == 1)
                actor.update_goal("b", {.progress = x});
            else if (phase == 2 || phase == 3 || phase == 8)
                actor.update_goal("b", {.active = phase == 3});
            else if (phase == 4)
                actor.update_goal("b", {.progress = 1});
            else if (phase == 6)
                actor.update_goal("a", {.priority = x});
            else if (phase == 7)
                actor.update_goal("b", {.motivation = x});
            else
                actor.remove_goal("b");
            if (token)
                model.resolve(token, 2 * x - 1);
            token = model.record(names[i % 4]);
            if (phase == 2) {
                auto state = actor.save();
                actor = Character::restore(state);
                check(actor.save() == state);
                model = OutcomeLearner::restore(model.save());
            }
        }
        std::vector<Action> options;
        for (const auto &key : names) {
            Action a{.name = key,
                     .bias = rng.uniform(-1, 1),
                     .avoidance = rng.uniform(-1, 1),
                     .available = rng.uniform() > .2};
            for (auto goal : {"c", "a", "b"})
                a.goals.emplace_back(goal, rng.uniform(-1, 1));
            options.push_back(std::move(a));
        }
        if (i % 50 == 0)
            options = {{.name = "x", .goals = {{"a", .5}}},
                       {.name = "y", .goals = {{"a", std::nextafter(.5, 1.)}}}};
        auto r = actor.evaluate_actions(decision, options, &model, "", i % 2 ? .3 : 0);
        std::string all, active, order, excluded;
        for (const auto &g : actor.goals()) {
            all += g.name;
            if (g.active)
                active += g.name;
        }
        for (const auto &s : r.ranked())
            order += s.name;
        for (const auto &name : r.excluded)
            excluded += name;
        std::cout << all << " " << active << " " << r.best.value_or("-") << " "
                  << (order.empty() ? "-" : order) << " " << (excluded.empty() ? "-" : excluded);
        for (const auto &g : actor.goals())
            std::cout << " " << g.effective_priority();
        for (const auto &s : r.scores)
            std::cout << " " << s.goal_utility;
        for (const auto &s : r.scores)
            std::cout << " " << s.score;
        std::cout << "\n";
    }
}

static void check_relationships() {
    Character one("g", {}, true, 1, Profile{}, true, 1);
    one.interact({1, "met", "b"});
    one.interact({2, "one", "a", {}, .25});
    one.interact({3, "two", "a", {}, .25});
    for (auto [offset, value] : {std::pair{145, 2.}, std::pair{112, .5}}) {
        auto bad = one.save();
        set_number(bad, bad.size() - offset, std::bit_cast<uint64_t>(value));
        rejects([&] { Character::restore(bad); });
    }
    for (bool trust : {false, true}) {
        auto actor = one;
        SocialSignal first{4, "first", "a", "g", Expression::alarm, .8, trust};
        check(actor.receive(first).has_value());
        auto before = actor.save();
        for (auto bad : {-1., 2., std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()})
            rejects([&] { actor.receive({5, "next", "a", "g", Expression::alarm, bad, trust}); });
        check(actor.save() == before);
        actor = Character::restore(before);
        SocialSignal next{5, "next", "a", "g", Expression::alarm, .8, trust};
        check(!actor.receive(first) && actor.receive(next) && !actor.receive(next));
        check(!actor.receive({6, "quiet", "a", "g", Expression::alarm, 0, trust}));
        check(!actor.receive({7, "quiet", "a", "g", Expression::alarm, 1, trust}));
    }
    Character g("g", {}, true, 2, Profile{}, true, 2);
    auto d = g.respond({0, "visit", -.2, .1, true});
    check(!g.relationship("a").last_time && !g.relationship("a").trust());
    check(g.interact({1, "first", "a", 1, 0}));
    check(g.interact({2, "second", "b", -1, 1, 1, "peer", .5}));
    g.set_goal({.name = "aid", .motivation = g.relationship("a").affinity()});
    auto saved = g.save();
    check(saved.starts_with("SC04"));
    g = Character::restore(saved);
    auto r = g.relationship("b");
    check(!r.direct.count && r.witnessed.count == 1 && r.last_witnessed_recipient == "peer" &&
          r.trust() == .2 && r.threat() == .2 && r.affinity() == -.2 && r.familiarity() == .2);
    check(!g.interact({2, "second", "b", 1}));
    for (auto id : {"", "g", " ", "a\n"})
        rejects([&] { g.interact({3, "retry", id}); });
    for (double value : {-1., 2., std::numeric_limits<double>::quiet_NaN()}) {
        rejects([&] { g.interact({3, "retry", "b", {}, value}); });
        rejects([&] { g.interact({3, "retry", "b", {}, {}, {}, {}, value}); });
    }
    rejects([&] { g.interact({1, "retry", "b"}); });
    rejects([&] { g.interact({3, "retry", "b", {}, {}, {}, "g"}); });
    rejects([&] { g.interact({3, "retry", "b", {}, {}, {}, "b"}); });
    rejects([&] { g.forget_relationship("c"); });
    rejects([&] { g.evaluate_actions(d, {{.name = "help", .trust = 1}}); });
    rejects([&] { g.evaluate_actions(d, {{.name = "help", .other_id = "g"}}); });
    rejects([&] {
        g.evaluate_actions(d, {{.name = "help", .available = false, .other_id = "a", .threat = 2}});
    });
    rejects([&] { g.receive({1, "cue", "a", "g", Expression::alarm, 1, true}); });
    OutcomeLearner model({"ask", "help", "locked"});
    auto token = model.record("ask");
    const auto pending = model.save();
    for (int i = 0; i < 3; ++i) {
        auto result = g.evaluate_actions(
            d,
            {{.name = "ask", .trust = 1},
             {.name = "help", .goals = {{"aid", 1}}, .other_id = "b", .trust = 1, .affinity = -1},
             {.name = "locked", .bias = 1, .available = false, .familiarity = 1}},
            &model, "", .1, true, "a");
        check(result.best == "help" && result.scores.at(0).social_utility == -1. / 3);
        const auto &s = result.scores.at(1);
        check(s.social && s.social->relationship.other_id == "b" && s.social->affinity == .2 &&
              s.score == s.behavioral() + s.learned + s.goal_utility + s.social_utility);
    }
    check(g.save() == saved && model.save() == pending);
    model.resolve(token, 0);
    for (auto [offset, value] :
         std::vector<std::pair<size_t, uint64_t>>{{16, std::bit_cast<uint64_t>(.25)},
                                                  {72, 0},
                                                  {72, 1ULL << 53},
                                                  {64, std::bit_cast<uint64_t>(-1.)}}) {
        auto bad = saved;
        set_number(bad, bad.size() - offset, value);
        rejects([&] { Character::restore(bad); });
    }
    check(g.interact({3, "retry", "c"}));
    check(!g.relationship("a").last_time);
    g.forget_relationship("c");
    check(!g.interact({3, "retry", "c"}) && !g.relationship("c").last_time);
    for (int i = 0; i < 64; ++i)
        check(g.interact({4, std::to_string(i), "b", {}, 1}));
    auto full = g.save();
    set_number(full, full.size() - 72, (1ULL << 53) - 65);
    g = Character::restore(full);
    rejects([&] { g.interact({5, "retry", "b"}); });
    check(g.save() == full && g.interact({5, "retry", "a"}));

    g.receive({6, "11111111", "wire", "g", Expression::alarm, .6});
    g.receive({7, "22222222", "wire", "g", Expression::alarm, .6});
    auto signals = g.save();
    auto duplicate = signals;
    set_number(duplicate, duplicate.find("22222222"), 0x3131313131313131ULL);
    rejects([&] { Character::restore(duplicate); });
    for (auto offset : {0, 16}) {
        auto bad = signals;
        set_number(bad, bad.rfind("wire") + 4 + offset, std::bit_cast<uint64_t>(100.));
        rejects([&] { Character::restore(bad); });
    }
}

static void compare_relationships(int count) {
    Random rng("harbor/people");
    Character actor("guard", {}, true, 4, {}, true, 4);
    auto d = actor.respond({.time = 0, .label = "cue", .danger = .4});
    actor.set_goal({"aid"});
    OutcomeLearner model({"x", "y", "z"}, 32, true);
    const std::string names = "abcdefg";
    auto person = [&] { return names.substr(size_t(rng.uniform() * 7), 1); };
    Interaction event;
    for (int i = 0; i < count; ++i) {
        auto who = person();
        if (i % 2 == 0) {
            event = {double(i), std::to_string(i), who, rng.uniform(-1, 1)};
            if (i % 6)
                event.reliability = rng.uniform();
            if (i % 10)
                event.harm = rng.uniform();
            if (i % 4)
                event.recipient_id = "peer";
            event.weight = rng.uniform(.01, 1);
            check(actor.interact(event) && !actor.interact(event));
            if (i % 74 == 0)
                actor.forget_relationship(who);
        }
        const auto r = actor.relationship(who);
        if (i % 4 == 0) {
            actor.update_goal("aid",
                              {.motivation = std::max(0., r.affinity()), .active = i % 15 != 0});
            model.record(std::string("xyz").substr(i % 3, 1), r.trust());
        }
        if (i % 50 == 0) {
            auto state = actor.save();
            actor = Character::restore(state);
            check(actor.save() == state && !actor.interact(event));
            model = OutcomeLearner::restore(model.save());
        }
        if (i % 100 == 0)
            d = actor
                    .receive(
                        {double(i), std::to_string(i), who, "guard", Expression::alarm, 1, true})
                    .value_or(d);
        std::vector<Action> actions;
        for (auto name : {"x", "y", "z"}) {
            Action a{.name = name, .avoidance = .25, .other_id = person()};
            a.bias = rng.uniform(-1, 1);
            a.trust = rng.uniform(-1, 1);
            a.affinity = rng.uniform(-1, 1);
            a.familiarity = rng.uniform(-1, 1);
            a.threat = rng.uniform(-1, 1);
            a.goals.emplace_back("aid", rng.uniform(-1, 1));
            a.available = rng.uniform() > .2;
            actions.push_back(std::move(a));
        }
        if (i % 101 == 1)
            actions = {{.name = "x", .bias = -r.trust(), .trust = 1},
                       {.name = "y", .bias = std::nextafter(-r.trust(), 1.), .trust = 1}};
        auto result =
            actor.evaluate_actions(d, actions, &model, "", i % 101 == 1 ? 0 : .25, true, who);
        std::string known, order, excluded, targets;
        for (char k : names)
            if (actor.relationship(std::string(1, k)).last_time)
                known += k;
        for (const auto &s : result.ranked())
            order += s.name;
        for (const auto &id : result.excluded)
            excluded += id;
        for (const auto &s : result.scores)
            targets += s.social->relationship.other_id;
        auto show = [](const auto &s) { return s.empty() ? "-" : s; };
        auto &g = actor.goals().front();
        std::cout << show(known) << " " << who << " " << r.direct.count << " " << r.witnessed.count
                  << " " << r.last_witnessed_recipient.value_or("-") << " " << r.trust() << " "
                  << r.affinity() << " " << r.familiarity() << " " << r.threat() << " " << g.active
                  << " " << g.effective_priority() << " " << model.predict().observations << " "
                  << result.best.value_or("-") << " " << show(order) << " " << show(excluded) << " "
                  << show(targets);
        for (auto &s : result.scores)
            std::cout << " " << s.social_utility;
        for (auto &s : result.scores)
            std::cout << " " << s.score;
        std::cout << "\n";
    }
}

static void check_adaptation() {
    Character g("g", {}, true, 4, Profile{});
    Experience e{.time = 1, .label = "bell", .danger = .5, .weight = .5, .adaptation_id = 1};
    const auto original = g.save();
    rejects([&] { g.respond(e); });
    check(g.save() == original);
    g.set_adaptation(true);
    check(g.respond(e).appraisal.danger == .5);
    auto saved = g.save();
    check(saved.starts_with("SC05") && g.adaptation_at("bell", 2).pending_id == 1);
    rejects([&] { g.respond(e); });
    rejects([&] { g.resolve_adaptation(1, 0, true); });
    rejects([&] { g.resolve_adaptation(1, NAN, true); });
    rejects([&] { g.resolve_adaptation(2, 1, true); });
    rejects([&] { g.adaptation_at("", 1); });
    rejects([&] { g.adaptation_at("bell", 1, INFINITY); });
    e.adaptation_id = 2;
    e.consequence = 1;
    rejects([&] { g.respond(e); });
    check(g.save() == saved);
    // The tail holds the update time, signed response, pending weight, ID and count
    for (auto [offset, value] :
         std::vector<std::pair<size_t, uint64_t>>{{48, std::bit_cast<uint64_t>(2.)},
                                                  {40, std::bit_cast<uint64_t>(.1)},
                                                  {32, 0},
                                                  {32, std::bit_cast<uint64_t>(.25)},
                                                  {24, 2},
                                                  {16, 1},
                                                  {60, 33},
                                                  {84, std::bit_cast<uint64_t>(2.)}}) {
        auto bad = saved;
        set_number(bad, bad.size() - offset, value);
        rejects([&] { Character::restore(bad); });
    }
    auto restored = Character::restore(saved);
    for (auto p : {&g, &restored}) {
        p->resolve_adaptation(1, 2, true);
        rejects([&] { p->resolve_adaptation(1, 2, false); });
        auto a = p->adaptation_at("bell", 3602);
        check(a.tendency == .0625 && a.retention == .5 && a.observations == 1 && !a.pending_id);
        check(p->adaptation_at("bell", 2, 1).effective == 1);
        check(p->adaptation_at("gate", 2).contribution() == 0);
        p->set_adaptation(false);
        check(p->adaptation_at("bell", 2).contribution() == 0);
        *p = Character::restore(p->save());
        p->set_adaptation(true);
        check(p->respond({2, "bell", 0, 0}, false).appraisal.danger == .0625);
        check(p->expectation("bell").observations == 0);
    }
    check(g.save() == restored.save());
    for (uint64_t i = 2; i <= 34; ++i)
        g.observe({.time = 3, .label = std::to_string(i), .adaptation_id = i});
    rejects([&] { g.resolve_adaptation(2, 3, true); });
    check(!g.adaptation_at("bell", 3).observations);
    g.resolve_adaptation(3, 3, true);
    g.reset_adaptation("3");
    check(!g.adaptation_at("3", 3).observations);
    g.reset_adaptation();
    rejects([&] { g.resolve_adaptation(34, 3, false); });
    e.consequence.reset();
    e.time = 4;
    e.adaptation_id = (1ULL << 53);
    rejects([&] { g.observe(e); });
    --e.adaptation_id;
    g.observe(e);
    g.resolve_adaptation(e.adaptation_id, 4, false);
    check(Character::restore(g.save()).save() == g.save());
}

static void check_feedback_timing() {
    Character a("g", {}, true, 1), b("g", {}, true, 1);
    a.set_adaptation(true);
    b.set_adaptation(true);
    Experience e{.time = 0, .label = "bell", .valence = -1, .danger = .25, .adaptation_id = 1};
    b.respond(e);
    b.resolve_adaptation(1, 0, true);
    e.outcome = true;
    a.respond(e);
    auto first = a.respond({0, "bell", 0, 0});
    auto second = b.respond({0, "bell", 0, 0});
    check(first.appraisal.remembered_adversity > 0 &&
          first.appraisal.remembered_adversity == second.appraisal.remembered_adversity);

    Character pending("g");
    pending.set_adaptation(true);
    pending.observe({.time = 3600, .label = "bell", .outcome = true, .adaptation_id = 1});
    pending.observe({.time = 7200, .label = "bell", .adaptation_id = 2});
    check(Character::restore(pending.save()).adaptation_at("bell", 7200).tendency == .125);
    for (auto [offset, value] :
         std::vector<std::pair<size_t, double>>{{16, 0.}, {16, 5000.}, {16, 7200.}, {48, -.25}}) {
        auto altered = pending.save();
        set_number(altered, altered.size() - offset, std::bit_cast<uint64_t>(value));
        rejects([&] { Character::restore(altered); });
    }

    for (uint64_t i = 1; i <= 25000; ++i)
        a.observe({.time = i * 1e-10, .label = "bell", .adaptation_id = i + 1});
    a.observe({.time = 1800, .label = "bell", .adaptation_id = 25002});
    auto snapshot = a.save();
    auto bad = snapshot;
    set_number(bad, bad.size() - 16, std::bit_cast<uint64_t>(1801.));
    rejects([&] { Character::restore(bad); });
    auto copy = Character::restore(snapshot);
    for (auto actor : {&a, &copy}) {
        auto x = actor->adaptation_at("bell", 3600);
        check(x.retention == .5 && x.tendency == .125 && x.pending_id == 25002);
        actor->resolve_adaptation(25002, 3600, false);
        check(actor->adaptation_at("bell", 3600).tendency == -.15625);
        actor->set_adaptation(false);
        auto saved = actor->save();
        rejects([&] { actor->respond({3599, "bell", 0, 0}); });
        check(actor->save() == saved);
        actor->respond({3600, "bell", 0, 0});
    }
    check(a.save() == copy.save());

    b.observe({.time = 1, .label = "bell", .outcome = true, .adaptation_id = 2});
    bad = b.save();
    set_number(bad, bad.size() - 40, std::bit_cast<uint64_t>(-.4));
    rejects([&] { Character::restore(bad); });
}

static void compare_adaptation(int steps) {
    Random rng("harbor/adaptation");
    Character c("g", {}, true, 4, Profile{});
    c.set_adaptation(true);
    c.set_goal({"watch"});
    double now = 0;
    for (int i = 1; i <= steps; ++i) {
        auto bits = uint64_t(rng.uniform() * 65536);
        auto key = std::to_string(i <= 1024 ? 0 : bits % 40);
        now += i % 101 == 0 ? 7200 : i % 3 ? .125 : 1e-10;
        if (i % 97 == 0)
            c.reset_adaptation(key);
        if (i % 997 == 0)
            c.reset_adaptation();
        if (i % 11 == 0)
            c.interact({now, std::to_string(i), "Ada", {}, double(bits % 2)});
        if (i % 5 == 0)
            c.update_goal("watch", {.progress = double(bits % 8) / 8});
        bool on = i % 47 != 0;
        c.set_adaptation(on);
        double danger = double(bits % 17) / 16;
        auto prior = c.adaptation_at(key, now, danger);
        Experience e{.time = now,
                     .label = key,
                     .arousal = .02,
                     .danger = danger,
                     .weight = double(1 + bits % 4) / 4,
                     .adaptation_id = on ? uint64_t(i) : 0};
        if (on && (i <= 1024 || bits % 3))
            e.outcome = i <= 512 || (i <= 1024 ? i % 2 : bits % 2);
        auto d = c.respond(e, i % 2);
        if (on && !e.outcome && bits % 5)
            c.resolve_adaptation(i, now, bool(bits % 2));
        if (i % 23 == 0)
            c = Character::restore(c.save());
        bool rejected = false;
        if (i % 17 == 0 && on) {
            auto saved = c.save();
            try {
                c.observe(e);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected && c.save() == saved);
        }
        auto a = c.adaptation_at(key, now);
        auto probe = c.adaptation_at(std::to_string((bits / 40) % 40), now);
        std::vector<Action> options{
            {.name = "a", .self_preservation = 1},
            {.name = "b",
             .bias = i % 2 ? d.self_preservation : std::nextafter(d.self_preservation, 2.)},
            {.name = "c",
             .available = bool(i % 7),
             .goals = {{"watch", .5}},
             .other_id = "Ada",
             .trust = .25}};
        auto result = c.evaluate_actions(d, options);
        std::string order;
        for (auto &s : result.ranked())
            order += s.name;
        row(a.label, a.enabled, a.observations, a.pending_id.value_or(0), a.tendency,
            prior.retention, prior.effective, d.appraisal.danger, d.hesitation, d.self_preservation,
            probe.observations, probe.pending_id.value_or(0), probe.tendency, rejected,
            *result.best, order);
    }
    c.set_adaptation(true);
    for (int i = 0; i < 256; ++i) {
        now += 30;
        auto id = uint64_t(steps + i + 1);
        auto d = c.respond({.time = now,
                            .label = "bell",
                            .valence = (i % 3 - 1) * .25,
                            .danger = .4,
                            .adaptation_id = id});
        c = Character::restore(c.save());
        auto a = c.adaptation_at("bell", now + 15, .4);
        row(a.pending_id.value(), a.observations, a.retention, a.tendency, a.effective,
            d.appraisal.remembered_adversity, d.self_preservation);
        if (i % 5 == 0)
            c.resolve_adaptation(id, now + 15, bool(i % 2));
    }
}

int main(int argc, char **argv) {
    check_adaptation();
    check_feedback_timing();
    check_relationships();
    check_goals();
    std::cout << std::setprecision(17);
    if (argc > 1)
        for (int length : {111, 112, 119, 120, 240})
            row(Random(std::string(length, 'x')).uniform(0, 1));
    for (bool learning : {false, true})
        for (bool outcomes : {false, true}) {
            Character actor("a", {}, learning, 4, {}, outcomes);
            std::optional<double> values[] = {-1., 0., 1., -.5, {}, {}, {}};
            for (int i = 0; i < 7; ++i) {
                Experience event{i * 30., "visit", 0, .12};
                event.location = "gate";
                event.other_id = i != 3 ? "b" : "c";
                event.danger = .4;
                event.consequence = values[i];
                if (i == 5)
                    event.outcome = true;
                auto d = actor.respond(event);
                auto a = d.appraisal;
                check(a.outcome_support == 0 || (outcomes && i != 0 && i != 3));
                if (argc > 1)
                    row(a.control, a.uncertainty, a.familiarity, a.remembered_adversity, a.danger,
                        a.outcome_support, a.expected_consequence, d.emotion.arousal, d.avoidance,
                        d.hesitation, d.initiative, d.cooperation);
                auto data = actor.save();
                actor = Character::restore(data);
                check(actor.save() == data && actor.memory().size() <= 4);
            }
        }
    for (double half_life : {60., 4096.}) {
        Character probe("continuity", {.half_life = half_life});
        probe.observe({0, "report", 0., .75});
        for (double gap : {0., 60., 780., 6420., 32220.}) {
            auto amount = probe.emotion_at(gap).arousal;
            if (argc > 1)
                row(amount);
        }
    }
    for (bool learning : {false, true})
        for (bool recall : {false, true})
            for (bool body : {false, true}) {
                auto profile = Profile::individual("one");
                Character c("one", {}, learning, 8, body ? std::optional(profile) : std::nullopt);
                Random rng("background/one");
                double x = rng.beta(3, 2);
                if (argc > 1)
                    row(x, rng.triangular(9), profile.resting, profile.sensitivity,
                        profile.recovery);
                for (int i = 0; i < 60; ++i) {
                    double t = i * 2.125;
                    c.advance(t, .82, i % 4 / 4., {}, i % 5 / 5.);
                    auto [place, pressure] = c.context("site", t, i % 2);
                    auto p = c.expectation("cue");
                    auto d = c.respond({t, "cue", i % 3 ? -.2 : .1, .08, {}, .3, .8, .6}, recall);
                    auto a = d.appraisal;
                    auto e = d.emotion;
                    if (i % 3 != 1)
                        c.learn("cue", i % 2, false, .95);
                    c.learn("other", i % 2, true, .95, .5);
                    SocialSignal signal{t,     std::to_string(i), "peer",
                                        "one", Expression(i % 3), .48};
                    const auto other = c.expectation("other", true);
                    auto received = c.receive(signal, recall, other);
                    check(!c.receive(signal));
                    auto task =
                        performance(c.traits(), a, e, i / 60., .4, i % 2, p.influence(), c.body());
                    if (argc > 1) {
                        row(place, pressure, p.probability(), p.uncertainty(), p.influence(),
                            a.control, a.uncertainty, a.familiarity, a.remembered_adversity,
                            a.danger, a.outcome_support, a.expected_consequence, e.valence,
                            e.arousal, e.fear, e.anger, e.distress, e.composure(),
                            d.self_preservation, d.cooperation, d.hesitation, d.avoidance,
                            d.withdrawal, d.initiative, c.emotion_at(t + .1).distress,
                            received.has_value(), other.uncertainty(), task.load,
                            task.motor_stability, task.attention_stability, task.latency_cost);
                        if (body)
                            row(c.body()->activation(), c.body()->strain, c.body()->recovered(),
                                c.body()->exertion.value_or(-1));
                    }
                    auto data = c.save();
                    c = Character::restore(data);
                    check(c.save() == data && c.memory().size() <= 8);
                }
            }
    Character scout("scout");
    scout.observe({.time = 0, .label = "attack", .valence = 0, .arousal = 0, .consequence = -.5});
    auto restored = Character::restore(scout.save());
    Experience threat{.time = 10, .label = "attack", .valence = -.06, .arousal = .12, .danger = .5};
    auto recalled = restored.respond(threat);
    auto fresh = scout.respond(threat, false);
    check(recalled.appraisal.expected_consequence < 0 &&
          recalled.emotion.arousal > fresh.emotion.arousal && recalled.avoidance > fresh.avoidance);
    Character repeated("guard", {}, false, 2);
    for (auto place : {"A", "B", "A"})
        repeated.observe({.time = 0, .label = "bell", .location = place});
    auto resumed = Character::restore(repeated.save());
    for (auto actor : {&repeated, &resumed}) {
        auto visit = [&](const char *place) {
            return actor->respond({.time = 0, .label = "bell", .location = place})
                .appraisal.familiarity;
        };
        check(visit("C") == 0 && visit("A") == 2. / 3 && visit("B") == 0);
    }
    check(repeated.save() == resumed.save());

    Character limited("sample", {}, true, 1);
    const std::string label(64, 'x');
    limited.observe({0, label, -.1, .2, true});
    limited.respond(limited.memory().front());
    check(limited.memory().size() == 1 && limited.memory().front().label == label);
    check(limited.expectation(label).observations == 2);
    OutcomeLearner aliased({label, "stay"});
    limited.respond_choice(limited.memory().front(), aliased, .5);
    check(aliased.predict().previous == label && limited.expectation(label).observations == 3);
    rejects([&] { aliased.resolve(1, 0); });
    Character boundary("a");
    Character intense("a", {.arousal_sensitivity = 1e308});
    for (int i = 0; i < 2; ++i)
        check(intense.observe({0, "shock", 0, 10}).arousal == 1);
    boundary.observe({-1e308, "cue", -.1, .4});
    check(boundary.emotion_at(1e308, 0).arousal == .4);
    boundary.context("first", 4, 1);
    rejects([&] { boundary.context("other", 3, 0); });
    Preferences prefs(3, .95);
    for (int i = 0; i < 100; ++i) {
        auto p = prefs.observe(i % 7 ? 0 : 1);
        if (argc > 1)
            row(p.evidence, p.probabilities[0], p.uncertainty(0), p.majority_lower_bound(0));
        prefs = Preferences::restore(prefs.save());
    }
    for (bool decay : {false, true}) {
        OutcomeLearner model({"a", "b", "c"}, 2, decay);
        for (int i = 0; i < 120; ++i) {
            auto context = std::to_string(i % 2);
            auto p = model.predict(context);
            if (argc > 1)
                row(p.observations, p.previous.value_or("-"), p.feedback.has_value(),
                    p.feedback.value_or(0), p.entropy(), p.probabilities["a"], p.probabilities["b"],
                    p.probabilities["c"], p.evidence["a"], p.evidence["b"], p.evidence["c"],
                    p.expected["a"].value_or(0), p.expected["b"].value_or(0),
                    p.expected["c"].value_or(0));
            if (i % 9 == 3)
                model.resolve(i - 2, -.75);
            model.record(std::string(1, "abc"[(i * i + i / 4) % 3]),
                         i % 9 ? std::optional<double>((i % 5 - 2) / 2.) : std::nullopt, context);
            auto data = model.save();
            model = OutcomeLearner::restore(data);
            check(data == model.save());
        }
        Character actor("one", {}, true);
        auto d = actor.respond_choice(
            {.time = 0, .label = "a", .valence = 0, .arousal = 0, .location = "0"}, model, .4);
        if (argc > 1)
            row(d.initiative);
        check(model.predict("0", {"c"}).probabilities.at("c") == 1);
        rejects([&] { model.record("q", 1); });
        rejects([&] { model.resolve(1, 0); });
        rejects([&] { model.predict("", {"a", "a"}); });
        rejects([&] { OutcomeLearner::restore(model.save().substr(1)); });

        model = OutcomeLearner({"a", "b", "c"}, 2, decay);
        auto empty = model.save();
        auto restricted = model.predict("port", {"a", "b"});
        check(model.save() == empty);
        Experience event{.time = 1, .label = "a", .valence = 0, .arousal = 0, .location = "port"};
        auto decision = actor.respond_choice(event, model, 1);
        check(restricted.probabilities.at("a") == .5 && decision.initiative == 1. / 3);
        if (argc > 1)
            row(restricted.probabilities.at("a"), decision.initiative);
        auto first = model.record("a", {}, "port");
        auto second = model.record("a", {}, "port");
        auto before = actor.save(), pending_state = model.save();
        for (double value : {-0.1, 1.1, std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()})
            rejects([&] { actor.respond_choice(event, model, value); });
        check(actor.save() == before && model.save() == pending_state);
        actor.respond_choice(event, model, .3);
        auto saved = model.save();
        model = OutcomeLearner::restore(saved);
        rejects([&] { model.resolve(first, std::numeric_limits<double>::quiet_NaN()); });
        rejects([&] { model.resolve(second, -1.1); });
        check(model.save() == saved);
        model.resolve(second, 1);
        model.resolve(first, -1);
        rejects([&] { model.resolve(first, 0); });
        auto p = model.predict("port", {"c", "a"});
        if (argc > 1)
            row(first, second, *p.previous, p.observations, !p.feedback, p.evidence.at("a"),
                p.expected.at("a").value(), p.probabilities.at("a"), p.entropy());
        auto expired = model.record("b", {}, "port");
        auto gate = model.record("b", {}, "gate");
        model = OutcomeLearner::restore(model.save());
        model.record("c", 0, "road");
        rejects([&] { model.resolve(expired, 1); });
        model.resolve(gate, 0);
        check(model.predict("gate").feedback == 0);
        if (argc > 1) {
            row(expired, gate, model.predict("gate").feedback == 0);
            row(model.predict("port").observations, model.predict("gate").observations,
                model.predict("road").observations);
        }

        OutcomeLearner feedback({"a", "b"}, 2, decay);
        auto completed = feedback.record("a");
        feedback.resolve(completed, 1);
        for (int i = 0; i < 7; ++i)
            feedback.record("a", 1);
        auto last = feedback.record("b");
        auto reopened = feedback.save();
        // Duplicate the SO01 pending entry, keeping the current choice pending
        auto entry = reopened.size() - 33;
        reopened.insert(entry, reopened.substr(entry, 25));
        reopened[entry + 24] = 'a';
        set_number(reopened, entry, completed);
        set_number(reopened, entry - 8, 2);
        rejects([&] { OutcomeLearner::restore(reopened); });
        feedback = OutcomeLearner::restore(feedback.save());
        rejects([&] { feedback.resolve(completed, -1); });
        feedback.resolve(last, 0);

        for (int i = 0; i < 1000; ++i)
            feedback.record("a", 1);
        auto history = feedback.save();
        check(OutcomeLearner::restore(history).save() == history);
        auto support = feedback.predict().evidence.at("a");
        // The first trace follows the context header, immediate feedback and a key of one byte
        set_number(history, 130, std::bit_cast<uint64_t>(support) + 1);
        rejects([&] { OutcomeLearner::restore(history); });
    }
    constexpr uint64_t max_count = (1ULL << 53) - 1;
    Expectation binary{double(max_count), double(max_count), max_count};
    check(binary.probability() < 1 && binary.uncertainty() > 0);
    if (argc > 1)
        row(binary.probability(), binary.uncertainty());
    auto full = Preferences(2).save();
    set_number(full, 12, max_count);
    set_number(full, 20, std::bit_cast<uint64_t>(double(max_count)));
    auto saturated = Preferences::restore(full);
    check(saturated.predict().uncertainty(0) == binary.uncertainty());
    rejects([&] { saturated.observe(1); });
    check(saturated.save() == full);

    OutcomeLearner pending({"a", "b"}, 1);
    pending.record("a", 1);
    pending.record("b");
    // SO01 has two choices of one byte each, an empty context and one pending token
    constexpr size_t clock_offset = 13, context_clock_offset = 97;
    auto capped = pending.save();
    const auto pending_offset = capped.size() - 33;
    set_number(capped, clock_offset, max_count);
    set_number(capped, context_clock_offset, max_count);
    set_number(capped, pending_offset, max_count);
    pending = OutcomeLearner::restore(capped);
    auto prior_state = limited.save();
    rejects([&] { limited.respond_choice({1, "a", 0, 0}, pending, .5); });
    check(pending.save() == capped && limited.save() == prior_state);
    Character a("two", {}, true, 8, Profile{});
    a.advance(0);
    auto initial = a.save();
    rejects([&] { a.respond({0, "cue", 0, 0, false, .5, .5, 0, 1, {}, 0.}); });
    rejects([&] { a.respond({0, "cue", 0, 0, {}, .5, .5, 0, 1, {}, 1.1}); });
    rejects([&] { a.respond({0, "cue"}, true, Expectation{0, -2, 0}); });
    check(a.save() == initial);
    SocialSignal retry{0, "one", "peer", "two", Expression(3), .8};
    rejects([&] { a.receive(retry); });
    check(a.save() == initial);
    a.advance(120, 1, 0, {}, 1);
    check(a.emotion_at(120).distress == 0 && a.body()->activation() > .8);
    const auto context = std::string(63, 'x') + "\xc3\xa9";
    a.context(context, 130, .2);
    rejects([&] { a.context(context + "x", 130, .2); });
    rejects([&] { a.context(label + "\x80", 130, .2); });
    rejects([&] { a.measure({130, context + "x", .9, true}); });
    a.measure({130, context, .9, true});
    a = Character::restore(a.save());
    check(a.measure({190, context, .6, true, false, true}).value().observations == 1);
    check(!a.measure({200, "task", .6, true, true}));
    auto bad = a.save();
    bad.back() ^= 1;
    rejects([&] { Character::restore(bad); });

    Character guard("guard", {}, true, 4, Profile{});
    auto d = guard.respond({1, "cargo", -.2, .3, true, .5, .5, .6});
    Action locked{.name = "locked", .bias = 1, .available = false};
    check(!guard.evaluate_actions(d, {}).best);
    rejects([&] { guard.evaluate_actions(d, {Action{" \t\n\r\v\f"}}); });
    rejects([&] { guard.evaluate_actions(d, {Action{std::string("a\0b", 3)}}); });
    check(guard.evaluate_actions(d, {Action{" a "}}).best == " a ");
    auto none = guard.evaluate_actions(d, {locked});
    check(!none.best && none.ranked().empty() && none.excluded.front() == "locked");
    Action z{"z", -.5}, other{"a", -.5};
    auto tied = guard.evaluate_actions(d, {locked, z, other});
    check(tied.best == "z" && tied.ranked().back().name == "a");
    other.bias = std::nextafter(-.5, 0.);
    check(guard.evaluate_actions(d, {z, other}).best == "a");
    check(guard.evaluate_actions(d, {locked, z}).best == "z");

    OutcomeLearner choices({"z", "a", "b"}, 2, true);
    auto gate = choices.record("b", {}, "gate");
    choices.record("a", 1, "port");
    const auto actor_state = guard.save(), learner_state = choices.save();
    rejects([&] { guard.evaluate_actions(d, {z, z}); });
    for (int size : {16, 17}) {
        std::vector<Action> many;
        for (int i = 0; i < size; ++i)
            many.push_back({std::to_string(i)});
        check(guard.evaluate_actions(d, many).best == "0");
        many.back().name = "0";
        rejects([&] { guard.evaluate_actions(d, many); });
    }
    rejects([&] { guard.evaluate_actions(d, {{" "}}); });
    rejects([&] { guard.evaluate_actions(d, {{"unknown"}}, &choices); });
    rejects([&] { choices.predict("port", {"a", "a"}); });
    rejects([&] { guard.evaluate_actions(d, {z}, nullptr, "", .2); });
    rejects([&] { scout.evaluate_actions(d, {z}, &choices, "", 1); });
    for (double value : {-1.1, 1.1, std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        rejects([&] { guard.evaluate_actions(d, {z}, &choices, "", value); });
        rejects([&] {
            guard.evaluate_actions(d, {{.name = "bad", .bias = value, .available = false}});
        });
        auto invalid = d;
        invalid.initiative = value;
        rejects([&] { guard.evaluate_actions(invalid, {z}); });
    }
    std::vector<Action> options{{"z", .1}, {"a"}, {.name = "b", .available = false}};
    check(guard.evaluate_actions(d, options, &choices, "port").best == "z");
    auto prior = choices.predict("port", {"z", "a"});
    for (int i = 0; i < 5; ++i) {
        auto result = guard.evaluate_actions(d, options, &choices, "port", .5);
        check(result.best == "a" && result.excluded.front() == "b");
        check(result.ranked().front().probability == prior.probabilities.at("a"));
    }
    check(guard.save() == actor_state && choices.save() == learner_state);
    guard = Character::restore(actor_state);
    choices = OutcomeLearner::restore(learner_state);
    options[1].available = false;
    auto only = guard.evaluate_actions(d, options, &choices, "port", 1);
    check(only.best == "z" && only.scores.front().probability == 1);
    options[0].available = false;
    check(!guard.evaluate_actions(d, options, &choices, "port", 1).best);
    options[0].available = options[1].available = true;
    check(guard.evaluate_actions(d, options, &choices, "port", .5).best == "a");
    check(guard.save() == actor_state && choices.save() == learner_state);
    auto executed = choices.record("z", {}, "port");
    check(!choices.predict("port").feedback);
    rejects([&] { choices.resolve(executed, 2); });
    choices.resolve(executed, -1);
    rejects([&] { choices.resolve(executed, 1); });
    auto actual = choices.predict("port");
    check(actual.observations == 2 && actual.previous == "z" && actual.feedback == -1);
    choices.resolve(gate, 0);
    check(guard.save() == actor_state);

    if (argc > 1) {
        options = {{"z", -.2, 1, -1, .5, -.4, .2, .7}, {"a", .1}, {"b", .1}, locked};
        const std::string ids = "zab";
        for (double influence : {0., .25, 1.}) {
            auto result = guard.evaluate_actions(d, options, influence ? &choices : nullptr, "port",
                                                 influence);
            row(ids.find(*result.best), result.excluded.size());
            for (const auto &s : result.ranked())
                row(ids.find(s.name), s.score, s.bias, s.self_preservation, s.cooperation,
                    s.hesitation, s.avoidance, s.withdrawal, s.initiative, s.learned,
                    s.probability.value_or(-1));
        }
        if (argc > 2)
            compare_goals(std::stoi(argv[2]));
        compare_actions();
        if (argc > 3)
            compare_relationships(std::stoi(argv[3]));
        if (argc > 4)
            compare_adaptation(std::stoi(argv[4]));
    }
}
