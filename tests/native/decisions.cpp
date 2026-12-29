#include "checks.hpp"

void check_goals() {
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
    // This SC03 fixture has two goals, each with a one-byte name, three doubles and a flag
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

void check_actions(Character &scout, bool compare) {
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

    if (compare) {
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
    }
}
