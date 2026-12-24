#include <semblance/semblance.hpp>
#include <iomanip>
#include <iostream>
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

int main(int argc, char **) {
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
    Character limited("sample", {}, true, 1);
    const std::string label(64, 'x');
    limited.observe({0, label, -.1, .2, true});
    limited.respond(limited.memory().front());
    check(limited.memory().size() == 1 && limited.memory().front().label == label);
    check(limited.expectation(label).observations == 2);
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
                row(p.observations, p.entropy(), p.probabilities["a"], p.probabilities["b"],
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
    }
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
