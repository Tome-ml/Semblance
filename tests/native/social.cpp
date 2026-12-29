#include "checks.hpp"

void check_relationships() {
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
    set_number(duplicate, duplicate.rfind("22222222"), 0x3131313131313131ULL);
    rejects([&] { Character::restore(duplicate); });
    for (auto offset : {0, 16}) {
        auto bad = signals;
        set_number(bad, bad.rfind("wire") + 4 + offset, std::bit_cast<uint64_t>(100.));
        rejects([&] { Character::restore(bad); });
    }
}
