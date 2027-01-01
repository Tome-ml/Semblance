#include "checks.hpp"

static void check_agent() {
    const std::string key = std::string(128, 'a') + "\xf0\x9f\x8c\x8a";
    Agent names({{key, 1}}, {}, OutcomeLearner({key, "other"}));
    names.observe({key, {{key, 2}}});
    names.learner()->record(key, {}, key);
    const auto snapshot = names.save();
    check(Agent::restore(snapshot).recall(key).front().values.front().second == 2);
    for (const std::string &bad :
         std::vector<std::string>{" ", "\xc2\xa0", "\xe3\x80\x80", std::string("a\0b", 3)}) {
        rejects([&] { OutcomeLearner({bad, key}); });
        rejects([&] { names.learner()->record(key, {}, bad); });
        rejects([&] { evaluate_actions({{bad, {}}}); });
        rejects([&] { names.observe({bad}); });
    }
    for (auto bad : {"\xff", "\xed\xa0\x80", "\xf0\x80\x80\x80", "\xe2"}) {
        rejects([&] { Agent({{bad, 1}}); });
        rejects([&] { names.observe({key, {{bad, 1}}}); });
        rejects([&] { names.learner()->record(key, {}, bad); });
        rejects([&] { evaluate_actions({{bad, 0}}); });
        OutcomeLearner opaque({key, bad}, SIZE_MAX);
        opaque.record(bad, {}, bad);
        check(OutcomeLearner::restore(opaque.save()).predict(bad).previous == bad);
        rejects([&] { Agent({}, {}, opaque); });
    }
    check(names.save() == snapshot);
    Agent empty;
    check(empty.inspect().empty() && !empty.latest() && !empty.position() && !empty.learner());
    rejects([&] { empty.set("new", 1); });
    rejects([] { Agent({{"x", 1}, {"x", 2}}); });
    rejects([] { Agent({{" ", 1}}); });
    rejects([] { Agent({{"a", 0}}, {{"a", {1, -1}}}); });
    rejects([] { Agent({}, {{"a", {0, 1}}}); });
    const double maximum = std::numeric_limits<double>::max();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    OutcomeLearner learner({"east", "west"});
    Agent agent({{"x", -10}, {"z", maximum}}, {{"x", {-10, 10}}}, learner);
    agent.update({{"z", -maximum}}, {{"x", 20}});
    Observation event{"east", {{"z", 0}, {"x", -2}}, -1};
    agent.observe(event);
    event.values.clear();
    check(agent.latest()->values.front().first == "x" && agent.get("x") == 10);
    check(agent.learner()->predict().observations == 0);
    auto token = agent.learner()->record("west");
    check(learner.pending_feedback().empty());
    agent.observe({"tie", {}, -1});
    agent.observe({"gap"});
    auto saved = agent.save();
    auto independent = agent;
    independent.learner()->resolve(token, -1);
    independent.increment("x", -1);
    independent.observe({"new"});
    check(agent.save() == saved && independent.learner()->predict().feedback == -1);
    auto copy = Agent::restore(saved);
    check(copy.position() == -1 && !copy.latest()->position && copy.latest()->label == "gap");
    rejects([&] { copy.observe({"early", {}, -2}); });
    rejects([&] { copy.observe({"", {}, 4}); });
    rejects([&] { copy.observe({"cue", {{"v", 0}, {"v", 1}}, 4}); });
    rejects([&] { copy.observe({"cue", {{"v", nan}}, 4}); });
    rejects([&] { copy.observe({"cue", {}, nan}); });
    rejects([&] { copy.update({{"x", -1}}, {{"z", -maximum}}); });
    rejects([&] { copy.update({{"x", -1}, {"z", nan}}); });
    rejects([&] { copy.update({{"x", -1}}, {{"x", 1}}); });
    rejects([&] { copy.update({{"z", 100}}, {{"x", 1}}); });
    rejects([&] { copy.update({}, {{"x", -1}, {"z", 1}, {"x", -2}}); });
    rejects([&] { copy.update({{"x", -1}, {"unknown", 0}}); });
    check(copy.save() == saved);
    copy.increment("x", -20);
    copy.learner()->resolve(token, .5);
    check(copy.get("x") == -10 && agent.save() == saved);
    rejects([&] { Character::restore(saved); });
    rejects([&] { Agent::restore(Character("actor").save()); });
    set_number(saved, 4, UINT64_MAX);
    rejects([&] { Agent::restore(saved); });

    rejects([] { Agent({}, {}, {}, 0); });
    Agent queue({}, {}, {}, 3);
    queue.observe({"old"});
    queue.observe({"x", {}, 1});
    queue.observe({"y", {}, 2});
    queue.observe({"x", {}, 3});
    check(queue.recall("old").empty() && queue.recall("x").size() == 2);
    queue = Agent::restore(queue.save());
    check(queue.memory_limit() == 3 && queue.recall().front().position == 1);
    check(queue.forget("x") == 2 && queue.latest()->position == 2);
    auto retained = Agent::restore(queue.save());
    rejects([&] { retained.observe({"late", {}, 2}); });
    check(retained.forget("y") == 1 && !retained.latest() && retained.position() == 3);
    auto malformed = retained.save();
    set_number(malformed, 12, 0);
    rejects([&] { Agent::restore(malformed); });
}

void check_state(bool compare) {
    check_agent();
    check(!evaluate_actions({}).best && !evaluate_actions({{"x", {}}}).best);
    auto tie = evaluate_actions({{"b", -3}, {"a", -3}});
    check(tie.best == "b" && tie.ranked().back().name == "a");
    rejects([] { evaluate_actions({{"a", 1}, {"a", {}}}); });
    rejects([] { evaluate_actions({{" ", 0}}); });
    rejects([] { evaluate_actions({{"a", 0}}, nullptr, "", .5); });
    rejects([] { evaluate_actions({{"a", std::numeric_limits<double>::infinity()}}); });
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

    for (bool decay : {false, true}) {
        OutcomeLearner sessions({"a", "b"}, 4, decay);
        auto kept = sessions.record("a", {}, "solo");
        auto dropped = sessions.record("a", {}, "team");
        check(sessions.forget("team") && !sessions.forget("team"));
        auto partial = sessions.save();
        check(partial.starts_with("SO02"));
        sessions = OutcomeLearner::restore(partial);
        rejects([&] { sessions.resolve(dropped, 1); });
        check(sessions.save() == partial && !sessions.predict("team").observations);
        sessions.resolve(kept, -.5);
        check(sessions.predict("solo").feedback == -.5);
        check(sessions.forget("solo"));
        sessions = OutcomeLearner::restore(sessions.save());
        check(sessions.record("b") == dropped + 1);

        OutcomeLearner model({"a", "b", "c"}, 2, decay);
        rejects([&] { evaluate_actions({{"x", 1}}, &model); });
        rejects([&] { evaluate_actions({{"a", 1e308}}, &model, "", 1e308); });
        for (int i = 0; i < 120; ++i) {
            auto context = std::to_string(i % 2);
            auto p = model.predict(context);
            if (compare) {
                const auto pending = model.pending_feedback();
                const auto first = pending.begin();
                row(pending.size(), pending.empty() ? 0 : first->first,
                    pending.empty() ? "-" : first->second.first,
                    pending.empty() ? "-" : first->second.second, p.observations,
                    p.previous.value_or("-"), p.feedback.has_value(), p.feedback.value_or(0),
                    p.entropy(), p.probabilities["a"], p.probabilities["b"], p.probabilities["c"],
                    p.evidence["a"], p.evidence["b"], p.evidence["c"], p.expected["a"].value_or(0),
                    p.expected["b"].value_or(0), p.expected["c"].value_or(0));
                auto result = evaluate_actions({{"b", -2}, {"c", {}}, {"a", -2}}, &model, context,
                                               i % 2 ? -3 : 2);
                const auto &score = result.scores.front();
                row(*result.best, result.ranked().back().name, result.excluded.front(),
                    *score.probability, score.learned, score.score);
            }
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
        if (compare)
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
        if (compare)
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
        if (compare)
            row(first, second, *p.previous, p.observations, !p.feedback, p.evidence.at("a"),
                p.expected.at("a").value(), p.probabilities.at("a"), p.entropy());
        auto expired = model.record("b", {}, "port");
        auto gate = model.record("b", {}, "gate");
        model = OutcomeLearner::restore(model.save());
        model.record("c", 0, "road");
        rejects([&] { model.resolve(expired, 1); });
        model.resolve(gate, 0);
        check(model.predict("gate").feedback == 0);
        if (compare) {
            row(expired, gate, model.predict("gate").feedback == 0);
            row(model.predict("port").observations, model.predict("gate").observations,
                model.predict("road").observations);
        }

        OutcomeLearner repeated({"a", "b"}, 2, decay);
        repeated.record("a", 1);
        repeated.record("a", .5);
        // SO01 offsets for one context and two identical choices with immediate feedback
        auto invalid = repeated.save();
        set_number(invalid, 97, 1); // Final run length
        rejects([&] { OutcomeLearner::restore(invalid); });
        invalid = repeated.save();
        set_number(invalid, 146, std::bit_cast<uint64_t>(1.)); // Loss weight
        rejects([&] { OutcomeLearner::restore(invalid); });
        invalid = repeated.save();
        set_number(invalid, 163, 0); // Latest outcome
        rejects([&] { OutcomeLearner::restore(invalid); });
        invalid = repeated.save();
        set_number(invalid, 13, 4);
        set_number(invalid, 105, 4);
        rejects([&] { OutcomeLearner::restore(invalid); });

        OutcomeLearner delayed({"a", "b"}, 2, decay);
        delayed.record("a", 1);
        delayed.record("b");
        delayed.record("a", 0);
        auto early = delayed.save();
        set_number(early, early.size() - 33, 1);
        rejects([&] { OutcomeLearner::restore(early); });

        OutcomeLearner feedback({"a", "b"}, 2, decay);
        auto completed = feedback.record("a");
        feedback.resolve(completed, 1);
        for (int i = 0; i < 7; ++i)
            feedback.record("a", 1);
        auto last = feedback.record("b");
        auto reopened = feedback.save();
        // Reopen a resolved token without disturbing the pending choice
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
        // Raise the first SO01 trace's support one ULP above its reachable bound
        set_number(history, 130, std::bit_cast<uint64_t>(support) + 1);
        rejects([&] { OutcomeLearner::restore(history); });
    }
    constexpr uint64_t max_count = (1ULL << 53) - 1;
    Expectation binary{double(max_count), double(max_count), max_count};
    check(binary.probability() < 1 && binary.uncertainty() > 0);
    if (compare)
        row(binary.probability(), binary.uncertainty());
    rejects([] { Preferences(SIZE_MAX); });
    rejects([] { Preferences(2, -1); });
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
    // SO01 with two one-byte choices, an empty context and one pending token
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
    auto source = std::make_shared<ExperienceSource>();
    Experience past{.time = 0, .label = "bell", .danger = .4, .source = source};
    Character replay("test", {}, true, 1);
    rejects([&] { replay.observe(past); });
    source->prior = Expectation{1, 1, 1};
    auto original = replay.respond(past);
    source->prior.reset();
    auto saved_replay = replay.save();
    check(Character::restore(saved_replay).memory().front().source->prior->observations == 1);
    Character new_actor("test", {}, true, 1);
    check(new_actor.respond(replay.memory().front()).appraisal.danger == original.appraisal.danger);
    rejects([] { Character("guard", {}, false, SIZE_MAX); });
    rejects([] { Character("\xff").save(); });
    Character measured("test", {}, true, 0, Profile{});
    const std::string recovery = "physiology/recovery/gate";
    measured.measure({-61, "gate", .5, true});
    measured.measure({-1, "gate", .4, true, false, true});
    check(!measured.expectation(recovery).observations);
    measured.measure({0, "gate", .5, true});
    auto measurement_limit = measured.save();
    set_number(measurement_limit, measurement_limit.find(recovery) + recovery.size() + 16,
               max_count);
    measured = Character::restore(measurement_limit);
    check(measured.learn(recovery, false).observations == 1);
    measurement_limit = measured.save();
    rejects([&] { measured.measure({60, "gate", .4, true, false, true}); });
    check(measured.save() == measurement_limit);
    measured.measure({60, "gate", .4, true});
    check(measured.inspect().time == 60);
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
}
