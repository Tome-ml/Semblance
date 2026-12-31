#include <semblance/semblance.hpp>
#include <cmath>

static bool checkpoint() {
    using namespace semblance;
    Character guard("guard", {.caution = .7}, true, 32);
    guard.set_adaptation(true);
    guard.set_goal({"watch"});
    guard.interact({.time = 0, .event_id = "delivery", .other_id = "Ada", .reliability = 1});
    OutcomeLearner choices({"inspect", "pass"});
    const std::vector<Action> actions{
        {.name = "inspect", .self_preservation = .8, .goals = {{"watch", .25}}},
        {.name = "pass", .trust = 1}};
    auto decision = guard.respond({.time = 1, .label = "bell", .danger = .5, .adaptation_id = 1});
    auto result = guard.evaluate_actions(decision, actions, &choices, "quay", .2, true, "Ada");
    if (!result.best || !result.scores.at(1).social)
        return false;

    // The game chooses pass and receives feedback after the checkpoint
    auto token = choices.record("pass", {}, "quay");
    guard = Character::restore(guard.save());
    choices = OutcomeLearner::restore(choices.save());
    if (guard.inspect().adaptations.at(0).pending_id != 1 ||
        choices.pending_feedback().at(token).second != "pass")
        return false;
    choices.resolve(token, .75);
    guard.resolve_adaptation(1, 5, false);
    guard.update_goal("watch", {.progress = .5});
    auto next = guard.respond({.time = 6, .label = "bell", .danger = .5});
    return guard.evaluate_actions(next, actions, &choices, "quay", .2, true, "Ada")
               .best.has_value() &&
           guard.adaptation_at("bell", 6).contribution() < 0;
}

int main() {
    if (!checkpoint())
        return 1;
    semblance::Agent depot({{"stock", -3}}, {}, semblance::OutcomeLearner({"rail", "road"}));
    depot.observe({"delivery", {{"stock", 5}}, 7});
    depot.increment("stock", depot.latest()->values.front().second);
    auto token = depot.learner()->record("rail");
    auto resumed = semblance::Agent::restore(depot.save());
    resumed.learner()->resolve(token, .5);
    auto routes = semblance::evaluate_actions({{"rail", -5}, {"road", -4}, {"air", std::nullopt}},
                                              resumed.learner());
    if (routes.best != "road" || routes.ranked().front().utility != -4)
        return 1;
    if (resumed.get("stock") != 2 || resumed.learner()->predict().feedback != .5)
        return 1;
    semblance::Character actor("Mira", {}, true);
    const auto decision = actor.respond({10, "river", -0.1, 0.2});
    actor.learn("river", true);
    actor.set_goal({"cross"});
    actor.update_goal("cross", {.progress = .25});
    const auto restored = semblance::Character::restore(actor.save());
    actor.remove_goal("cross");
    auto swim = restored.evaluate_actions(decision, {{.name = "swim", .goals = {{"cross", 1}}}},
                                          nullptr, "", 0, true);
    if (!actor.goals().empty() || swim.scores.at(0).goals.at(0).contribution != .75)
        return 1;
    semblance::OutcomeLearner learner({"left", "right"});
    auto result = actor.evaluate_actions(
        decision, {{.name = "left", .initiative = 1}, {.name = "right", .available = false}},
        &learner, "river", .2);
    if (result.best != "left" || result.ranked().front().probability != 1)
        return 1;
    learner.record("left", 1);
    if (semblance::OutcomeLearner::restore(learner.save()).predict().probabilities.at("left") <= .5)
        return 1;
    actor.interact({.time = 11, .event_id = "aid", .other_id = "peer", .benefit = 1});
    actor.interact({.time = 12,
                    .event_id = "promise",
                    .other_id = "peer",
                    .reliability = 1,
                    .recipient_id = "friend"});
    auto copy = semblance::Character::restore(actor.save());
    actor.forget_relationship("peer");
    copy.set_goal({.name = "ask", .motivation = copy.relationship("peer").affinity()});
    auto ask = copy.evaluate_actions(decision, {{.name = "ask", .trust = 1}}, nullptr, "", 0, true,
                                     "peer");
    const auto &social = ask.scores.at(0).social;
    if (!social || social->trust != 1. / 3 || social->relationship.witnessed.count != 1 ||
        actor.relationship("peer").familiarity() != 0)
        return 1;
    actor.set_adaptation(true);
    actor.respond({.time = 14, .label = "bell", .adaptation_id = 1});
    actor.resolve_adaptation(1, 15, false);
    auto adapted = semblance::Character::restore(actor.save());
    if (adapted.adaptation_at("bell", 15).contribution() >= 0)
        return 1;
    adapted.reset_adaptation("bell");
    if (adapted.adaptation_at("bell", 15).observations)
        return 1;
    return !std::isfinite(decision.hesitation) || restored.experience_count() != 1 ||
           std::abs(restored.expectation("river").probability() - 2.0 / 3.0) > 1e-12;
}
