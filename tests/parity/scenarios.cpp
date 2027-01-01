#include "../native/checks.hpp"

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

static void compare_goals(int count) {
    Random rng("court/goals");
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

static void compare_relationships(int count) {
    Random rng("court/people");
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

static void compare_adaptation(int steps) {
    Random rng("court/adaptation");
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

void exchange() {
    // Hex protects binary snapshots from Windows text-mode translation
    constexpr std::string_view hex = "0123456789abcdef";
    std::string input;
    int step;
    while (std::cin >> step >> input) {
        std::string bytes;
        for (size_t i = 1; i < input.size(); i += 2)
            bytes += char(16 * hex.find(input[i - 1]) + hex.find(input[i]));
        try {
            if (bytes.starts_with("SO")) {
                auto model = OutcomeLearner::restore(bytes);
                if (step) {
                    model.resolve(step, .5);
                    model.record("short", {}, "round");
                }
                bytes = model.save();
                for (unsigned char b : bytes)
                    std::cout << hex[b >> 4] << hex[b & 15];
                std::cout << std::endl;
                continue;
            }
            if (bytes.starts_with("AG")) {
                const auto original = Agent::restore(bytes);
                auto agent = original;
                if (step) {
                    agent.update({{"offset", -step * .25}}, {{"stock", 3}});
                    agent.observe({"delivery", {{"stock", 3}}, double(step)});
                    agent.learner()->resolve(step, -.25);
                    agent.learner()->record(step % 2 ? "rail" : "road", {}, "west");
                }
                check(original.save() == bytes);
                for (unsigned char b : agent.save())
                    std::cout << hex[b >> 4] << hex[b & 15];
                std::cout << std::endl;
                continue;
            }
            auto g = input == "-"
                         ? Character("guard", {.caution = .7}, true, 6, Profile{}, true, 2, true)
                         : Character::restore(bytes);
            if (step == -1) {
                auto latest = g.memory().back();
                g.observe(latest);
            } else if (step) {
                const auto now = double(step);
                auto id = uint64_t(step);
                if (step > 1) {
                    g.resolve_adaptation(id - 1, now, step % 2);
                    rejects([&] { g.resolve_adaptation(id - 1, now, false); });
                } else
                    g.set_goal({"watch"});
                g.update_goal("watch", {.progress = (step % 4) * .125});
                auto who = std::to_string(step % 3);
                auto key = std::to_string(step);
                g.interact({now, key, who, {}, .75});
                g.context(who, now, .25);
                g.learn("rumor", step % 2, true);
                g.receive({now, key, who, "guard", Expression::alarm, .45});
                auto before = g.adaptation_at("bell", now, .6);
                auto decision = g.respond({.time = now,
                                           .label = "bell",
                                           .arousal = .15,
                                           .danger = .6,
                                           .adaptation_id = id});
                const auto saved = g.save();
                auto state = g.inspect();
                auto result = g.evaluate_actions(
                    decision,
                    {{.name = "pass", .trust = .9},
                     {.name = "inspect", .self_preservation = .8, .goals = {{"watch", .4}}},
                     {.name = "wait", .available = false}},
                    nullptr, "", 0, true, who);
                const auto &score = result.scores[1];
                row(*result.best, result.ranked().back().name, result.excluded.at(0),
                    state.character_id, state.experience_count, state.retained,
                    state.contexts.front(), state.goals.front().name, state.goals.front().progress,
                    state.relationships.front().other_id,
                    state.expectations.at({"rumor", true}).observations,
                    state.adaptations.front().pending_id.value(), *state.time, state.emotion.fear,
                    state.physiology->activation(), before.effective, decision.appraisal.danger,
                    decision.avoidance, score.behavioral(), score.goal_utility, score.score,
                    result.scores[0].social->trust);
                state.relationships.clear();
                state.goals.front().priority = 0;
                state.latest->label.clear();
                check(saved == g.save());
            }
            for (unsigned char b : g.save())
                std::cout << hex[b >> 4] << hex[b & 15];
            std::cout << std::endl;
        } catch (const std::invalid_argument &) {
            std::cout << "invalid" << std::endl;
        }
    }
}

void compare_scenarios(int argc, char **argv) {
    if (argc > 2)
        compare_goals(std::stoi(argv[2]));
    compare_actions();
    if (argc > 3)
        compare_relationships(std::stoi(argv[3]));
    if (argc > 4)
        compare_adaptation(std::stoi(argv[4]));
}
