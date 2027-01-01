"""Replay a council meeting or use --play to petition the duke's advisor."""

import argparse
import sys
from dataclasses import replace

from semblance import Action, Character, Experience, Goal, Interaction, OutcomeLearner, Personality

PETITIONS = (
    Action("support", initiative=0.5, trust=1, goals={"influence": 0.75, "confidence": -0.25}),
    Action("defer", avoidance=1, goals={"confidence": 0.5}),
    Action("grant relief", available=False),
)


def advisor():
    martin = Character("Martin", Personality(agency=0.8, caution=0.7), memory_limit=32)
    martin.set_goal(Goal("influence", priority=0.8))
    martin.set_goal(Goal("confidence", priority=0.6))
    return martin


def petition(martin, courtier, now, *, recall=True):
    request = Experience(now, "petition", 0, 0.1, danger=0.4, other_id=courtier)
    decision = martin.respond(request, recall=recall)
    return martin.evaluate_actions(decision, PETITIONS, other_id=courtier, explain=True)


def vote(martin, courtier, now, kept):
    value = 1 if kept else -1
    event = Interaction(now, f"vote-{now}", courtier, reliability=int(kept), benefit=value)
    martin.interact(event)
    martin.observe(
        Experience(now, "petition", 0.2 * value, 0.1, other_id=courtier, consequence=value)
    )
    return event


def explain(result):
    for score in result.scores:
        goals = ", ".join(f"{g.name} {g.contribution:+.2f}" for g in score.goals)
        print(
            f"  {score.name:<7} {score.score:.3f} = behavior {score.behavioral:+.3f}, "
            f"trust {score.social_utility:+.3f}, {goals}"
        )


def replay():
    martin = advisor()
    clerk = Character("Clerk")
    last_vote = {}
    agenda = []
    print("Martin can put a village's request for tax relief before the duke.")
    print("Each petitioner promises to back Martin's nominee in the next council vote.")
    print("Favors build his influence, but the duke wants to collect the levy.\n")
    print("Courtier  Last promise  Trust    Recall   Off       Defer score (recall / off)")
    votes = (("Alice", False), ("Robert", True), ("Alice", True), ("Alice", True))
    for round_number, (courtier, kept) in enumerate(votes):
        now = round_number * 60
        # Only the live advisor's recommendation affects the agenda
        control = Character.restore(martin.save())
        without = petition(control, courtier, now, recall=False)
        result = petition(martin, courtier, now)
        support, defer = result.scores
        print(
            f"{courtier:<10}{last_vote.get(courtier, 'Unknown'):<14}"
            f"{support.social.relationship.trust:+.3f}   {result.best:<9}{without.best:<10}"
            f"{defer.score:.3f} / {without.scores[1].score:.3f}"
        )
        if result.best == "support":
            agenda.append(courtier)
        event = vote(martin, courtier, now + 30, kept)
        last_vote[courtier] = "Kept" if kept else "Broken"

        if round_number == 0:
            clerk.interact(replace(event, recipient_id="Martin", weight=0.5))
            martin = Character.restore(martin.save())
        elif round_number == 1:
            # Compare both targets at the same instant without adding another live event
            meeting = Character.restore(martin.save())

    print("Recall off keeps the same relationships and emotions at the start of each request.")
    print("Petitions on the duke's agenda:", ", ".join(agenda))
    evidence = clerk.relationship("Alice")
    print(
        f"Clerk's record of Alice's first vote: witnessed {evidence.witnessed.count}, "
        f"direct {evidence.direct.count}"
    )
    print("\nAfter the first two votes, changing only the relationship target")
    decision = meeting.respond(Experience(meeting.inspect().time, "petition", 0, 0.1, danger=0.4))
    for name in ("Alice", "Robert"):
        result = meeting.evaluate_actions(decision, PETITIONS, other_id=name, explain=True)
        print(f"{name}: {result.best}")
        explain(result)


def summons():
    martin = Character("Martin", adaptation=True)
    actions = (Action("attend", self_preservation=1), Action("send clerk", bias=0.35))
    print("\nExperimental adaptation to a summons from the duke")
    print("Prior evidence     Risk   With adaptation  Without")

    def compare(stage, label="summons", danger=0.5):
        # Fresh emotions and no recall isolate the saved adaptation
        probe = Character("Martin", martin.personality)
        probe.restore_adaptation(martin.save_adaptation())
        control = Character("Martin", martin.personality)
        cue = probe.adaptation_at(label, now, danger)
        event = Experience(now, label, 0, 0, danger=danger)
        choices = []
        for actor in (probe, control):
            decision = actor.respond(event, recall=False)
            choices.append(actor.evaluate_actions(decision, actions).best)
        print(f"{stage:<18} {cue.effective:.3f}  {choices[0]:<17}{choices[1]}")

    def calls(count, adverse):
        nonlocal now
        for _ in range(count):
            now += 1
            martin.observe(Experience(now, "summons", 0, 0, adverse, danger=0.5, adaptation_id=now))

    now = 0
    compare("First summons")
    calls(6, False)
    compare("Six routine calls")
    compare("Urgent summons", danger=1)
    calls(1, True)
    compare("One reprimand")
    calls(4, True)
    compare("Four more")
    compare("Unrelated cue", "meeting")
    calls(1, False)
    compare("Routine call")
    now += 3 * 3600
    compare("Three hours later")


def hearing():
    martin = advisor()
    martin.learning = True
    martin.set_adaptation(True)
    choices = OutcomeLearner(["support", "defer"])

    def advice(now, tag=0):
        cue = martin.adaptation_at("audit", now, 0.8)
        event = Experience(now, "audit", -0.2, 0.3, danger=0.8, adaptation_id=tag)
        decision = martin.respond(event)
        result = martin.evaluate_actions(
            decision,
            PETITIONS,
            learner=choices,
            context="audit",
            influence=0.2,
            other_id="Alice",
        )
        print(f"Martin recommends {result.best} during the tax audit (risk {cue.effective:.3f})")
        for score in result.scores:
            print(f"  {score.name} {score.score:.3f}, learned contribution {score.learned:+.3f}")

    print("\nOptional learning and delayed feedback")
    advice(1, 1)
    executed = "support"
    print("The duke orders a hearing. The game records", executed)
    token = choices.record(executed, context="audit")

    martin = Character.restore(martin.save())
    choices = OutcomeLearner.restore(choices.save())
    print(f"Restored {martin.latest.label} with {len(choices.pending_feedback())} pending choice")
    print("The audit clears the petition. Martin secures half the votes he needs.")
    choices.resolve(token, 0.5)
    martin.resolve_adaptation(1, 5, False)
    martin.update_goal("influence", progress=0.5)
    advice(6)


def play(commands):
    martin = advisor()
    courtier = "Alice"
    now = 0
    pending = False
    print("You are Alice. Ask Martin to back tax relief for your village.")
    print("In return you promise to vote for his nominee. Only the duke can grant relief.")
    print("Commands: request, honor, betray, switch, wait, inspect, quit")
    for line in commands:
        command = line.strip().lower()
        if command == "quit":
            break
        if command == "inspect":
            emotion = martin.emotion_at(now)
            trust = martin.relationship(courtier).trust
            print(f"{now}s  {courtier}  trust {trust:+.3f}  Martin's mood {emotion.valence:+.3f}")
        elif command == "wait":
            now += 600
            martin.advance(now)
            print("Ten minutes pass.")
        elif pending:
            if command not in ("honor", "betray"):
                print("Vote first. Type honor or betray.")
                continue
            now += 30
            vote(martin, courtier, now, command == "honor")
            print("Promise kept." if command == "honor" else "Promise broken.")
            pending = False
            now += 30
        elif command == "switch":
            courtier = "Robert" if courtier == "Alice" else "Alice"
            print(f"You are now {courtier}.")
        elif command == "request":
            result = petition(martin, courtier, now)
            print(f"{now}s  {courtier}  Martin recommends {result.best}")
            explain(result)
            if result.best == "support":
                print("Your petition goes on the agenda.")
            else:
                print("Your petition must wait.")
            print("Will you honor your promise or betray Martin?")
            pending = True
        else:
            print("Type request to make a promise, switch, inspect, wait or quit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="Take a seat on the council")
    if parser.parse_args().play:
        try:
            play(sys.stdin)
        except KeyboardInterrupt:
            print()
    else:
        replay()
        hearing()
        summons()
