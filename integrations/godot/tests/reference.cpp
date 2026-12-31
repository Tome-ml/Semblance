#include <semblance/semblance.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>

int main() {
    using namespace semblance;
    std::ofstream("neutral.bin", std::ios::binary) << Character("idle").save();
    Personality traits;
    traits.caution = .7;
    Character guard("guard", traits, true, 8, Profile{}, true, 64, true);
    guard.set_goal({"watch", .8});
    guard.interact({1, "arrival", "Ada", .4, .8});
    Experience cue{2, "bell", -.2, .6};
    cue.danger = .4;
    cue.adaptation_id = 1;
    auto decision = guard.respond(cue);
    Action wait{"wait"};
    wait.self_preservation = .6;
    wait.goals = {{"watch", .4}};
    wait.trust = .25;
    Action leave{"leave"};
    leave.available = false;
    OutcomeLearner learner({"wait", "ask"});
    auto result =
        guard.evaluate_actions(decision, {wait, {"ask"}, leave}, &learner, "gate", .2, true, "Ada");
    learner.record(*result.best == "wait" ? "ask" : "wait", {}, "gate");
    std::ofstream("character.bin", std::ios::binary) << guard.save();
    std::ofstream("learner.bin", std::ios::binary) << learner.save();
    guard.resolve_adaptation(1, 3, true);
    guard.advance(5);
    auto next = guard.respond({6, "bell", -.2, .6});
    std::cout << std::setprecision(17) << *result.best << '\n'
              << result.scores[0].score << '\n'
              << next.self_preservation << '\n';
    std::ofstream("continued.bin", std::ios::binary) << guard.save();
    guard.observe({7, std::string("a\0b", 3), 0, 0});
    std::ofstream("embedded-null.bin", std::ios::binary) << guard.save();

    OutcomeLearner routes({"bridge", "tunnel", "ferry"}, 2, true);
    auto token = routes.record("tunnel", {}, "rush");
    routes.record("bridge", {}, "practice");
    routes.forget("practice");
    std::ofstream("routes.bin", std::ios::binary) << routes.save();
    routes.resolve(token, .75);
    routes.record("bridge", -.25, "rush");
    const auto forecast = routes.predict("rush", {"bridge", "tunnel"});
    std::cout << forecast.probabilities.at("tunnel") << '\n'
              << *forecast.expected.at("tunnel") << '\n';
    std::ofstream("resolved.bin", std::ios::binary) << routes.save();
    auto ranking = evaluate_actions({{"tunnel", 12}, {"ferry", {}}, {"bridge", 6}},
                                    &routes, "rush", -2);
    std::cout << ranking.scores.front().score << '\n';

    Preferences modes(2, .5);
    modes.observe(1);
    std::ofstream("modes.bin", std::ios::binary) << modes.save();
    modes.observe(0);
    std::ofstream("discounted.bin", std::ios::binary) << modes.save();

    Agent idle;
    idle.observe({"pause"});
    std::ofstream("idle.bin", std::ios::binary) << idle.save();
    Agent depot({{"stock", 2}, {"credit", -8}}, {{"stock", {0, 10}}}, routes, 2);
    depot.observe({"order", {{"stock", 5}}, 7});
    depot.observe({"arrival", {{"cost", -4}}});
    depot.update({{"stock", 7}}, {{"credit", -4}});
    auto delivery = depot.learner()->record("ferry", {}, "night");
    auto stored = depot.save();
    std::ofstream("depot.bin", std::ios::binary) << stored;
    auto restored = Agent::restore(stored);
    restored.learner()->resolve(delivery, -.5);
    restored.observe({"order", {}, 7});
    restored.increment("stock", -1);
    std::ofstream("delivered.bin", std::ios::binary) << restored.save();
}
