#include <semblance/semblance.hpp>
#include <cmath>

int main() {
    semblance::Character actor("Mira", {}, true);
    const auto decision = actor.respond({10, "river", -0.1, 0.2});
    actor.learn("river", true);
    const auto restored = semblance::Character::restore(actor.save());
    semblance::OutcomeLearner learner({"left", "right"});
    learner.record("left", 1);
    if (semblance::OutcomeLearner::restore(learner.save()).predict().probabilities.at("left") <= .5)
        return 1;
    return !std::isfinite(decision.hesitation) || restored.experience_count() != 1 ||
           std::abs(restored.expectation("river").probability() - 2.0 / 3.0) > 1e-12;
}
