import sys
from importlib.metadata import distribution
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

import semblance
from semblance import (
    Appraisal,
    Character,
    Expectation,
    Experience,
    Personality,
    PreferenceLearner,
    SocialSignal,
    performance,
)

version, backend = sys.argv[1:]
assert semblance.backend == backend, f"Expected {backend}, got {semblance.backend}"
assert find_spec("numpy") is None
root = files("semblance")
assert Path(root).resolve().is_relative_to(Path(sys.prefix).resolve())
dist = distribution("tome-ml-semblance")
assert (root / "py.typed").is_file()
assert not dist.requires and dist.version == version
assert set(semblance.__all__) == {
    "backend",
    "Agent",
    "Observation",
    "evaluate_actions",
    "Ranking",
    "UtilityScore",
    "ActionRequest",
    "evaluate_batch",
    "Action",
    "Adaptation",
    "ActionScore",
    "ActionEvaluation",
    "Character",
    "BodyState",
    "CharacterState",
    "Personality",
    "Experience",
    "Emotion",
    "Appraisal",
    "Decision",
    "Goal",
    "GoalContribution",
    "SocialSignal",
    "Interaction",
    "Relationship",
    "SocialContribution",
    "Expectation",
    "Preference",
    "PreferenceLearner",
    "Forecast",
    "OutcomeLearner",
    "Measurement",
    "Physiology",
    "Profile",
    "Performance",
    "performance",
}
for directory in (root, root / "learning"):
    assert (directory / "__init__.py").is_file()
    assert all(file.read_bytes() for file in directory.iterdir() if file.name.endswith(".py"))
(resource,) = (p for p in dist.files if p.as_posix().endswith(".dist-info/licenses/LICENSE"))
assert resource.read_binary()

ranking = semblance.evaluate_actions({"fast": -2, "slow": -3, "skip": None})
assert isinstance(ranking, semblance.Ranking) and ranking.best == "fast"
assert ranking.ranked[0] == semblance.UtilityScore("fast", -2, -2, 0, None)

actor = Character("Mira", Personality(), learning=True)
response = actor.respond(Experience(10, "river", -0.1, 0.2))
result = actor.evaluate_actions(response, [semblance.Action("wait", hesitation=1)])
assert isinstance(result, semblance.ActionEvaluation) and result.best == "wait"
assert isinstance(result.ranked[0], semblance.ActionScore)
actor.set_goal(semblance.Goal("cross"))
actor.update_goal("cross", progress=0.25)
saved = actor.save_goals()
actor.remove_goal("cross")
actor.restore_goals(saved)
result = actor.evaluate_actions(
    response, [semblance.Action("swim", goals={"cross": 1})], explain=True
)
assert result.scores[0].goals == (semblance.GoalContribution("cross", 0.75, 1, 0.75),)
assert isinstance(response.appraisal, Appraisal)
assert performance(actor.personality, response.appraisal, response.emotion, 0.5, 0.4, 0.1)
assert isinstance(actor.learn("river", True), Expectation)
assert actor.expectation("river").probability == 2 / 3
signal = SocialSignal(11, "message", "peer", "Mira", "alarm", 0.48)
assert actor.receive(signal) is not None
actor.interact(semblance.Interaction(12, "aid", "peer", benefit=1))
actor.interact(semblance.Interaction(13, "promise", "peer", reliability=1, recipient_id="friend"))
saved = actor.save_relationships()
actor.forget_relationship("peer")
actor.restore_relationships(saved)
peer = actor.relationship("peer")
assert isinstance(peer, semblance.Relationship) and peer.witnessed.count == 1
actor.update_goal("cross", motivation=peer.affinity)
score = actor.evaluate_actions(
    response, [semblance.Action("ask", trust=1)], other_id="peer", explain=True
).scores[0]
assert isinstance(score.social, semblance.SocialContribution) and score.social.trust == 1 / 3
learner = PreferenceLearner(["red", "blue"])
learner.observe("Mira", "side", "blue")
assert learner.predict("Mira", "side").probabilities["blue"] == 2 / 3
model = semblance.OutcomeLearner(["red", "blue"])
model.record("red", 1)
assert model.predict().probabilities["red"] > 0.5
actor.set_adaptation(True)
actor.respond(Experience(14, "bell", 0, 0, adaptation_id=1))
actor.resolve_adaptation(1, 15, False)
actor.restore_adaptation(actor.save_adaptation())
cue = actor.adaptation_at("bell", 15)
assert isinstance(cue, semblance.Adaptation) and cue.contribution < 0
actor.reset_adaptation("bell")
assert actor.adaptation_at("bell", 15).observations == 0
actor.respond(Experience(16, "bell", 0, 0.2, adaptation_id=2))
token = model.record("blue")
actor = Character.restore(actor.save())
model = semblance.OutcomeLearner.restore(model.save())
assert isinstance(actor.inspect(), semblance.CharacterState)
assert actor.inspect().adaptations[0].pending_id == 2
assert model.pending_feedback() == ((token, "", "blue"),)
actor.resolve_adaptation(2, 17, True)
model.resolve(token, -0.5)
decision = actor.respond(Experience(18, "bell", 0, 0, danger=0.5))
assert actor.evaluate_actions(decision, [semblance.Action("wait")]).as_dict()["best"] == "wait"
print("Installed Semblance package and resources passed")
job = semblance.ActionRequest(actor, decision, (semblance.Action("wait"),))
assert semblance.evaluate_batch([job], best_only=True) == ("wait",)
print(f"Installed backend {semblance.backend}")
