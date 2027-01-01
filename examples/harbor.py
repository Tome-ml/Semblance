"""Run a checkpoint replay, or use --play to choose each shipment."""

import argparse
import sys

from semblance import Action, Character, Experience, Goal, Interaction, OutcomeLearner, Personality

OPTIONS = (
    Action("inspect", avoidance=1, goals={"warehouse": 0.05}),
    Action("pass", bias=0.42),
    Action("backup", self_preservation=1, available=False),
)
REPLAY = ("smuggle", "smuggle", "switch", "honest", "switch", "honest", "honest", "honest", "alarm")


def checkpoint():
    """Record the harbor master's choice even when it overrides the guard's recommendation."""
    guard = Character(
        "guard", Personality(caution=0.7), learning=True, memory_limit=32, adaptation=True
    )
    guard.set_goal(Goal("watch"))
    guard.interact(Interaction(0, "delivery", "Ada", reliability=1))
    choices = OutcomeLearner(["inspect", "pass"])
    actions = (
        Action("inspect", self_preservation=0.8, goals={"watch": 0.25}),
        Action("pass", trust=1),
    )

    def bell(now, event_id=0):
        cue = guard.adaptation_at("bell", now, 0.5)
        decision = guard.respond(Experience(now, "bell", 0, 0, danger=0.5, adaptation_id=event_id))
        result = guard.evaluate_actions(
            decision,
            actions,
            learner=choices,
            context="quay",
            influence=0.2,
            explain=True,
            other_id="Ada",
        )
        print(f"Bell at {now}s, cue {cue.effective:.4f}, guard recommends {result.best}")
        for s in result.ranked:
            print(
                f"  {s.name} {s.score:.3f} (behavior {s.behavioral:.3f}, goals {s.goal_utility:.3f}, "
                f"relationship {s.social_utility:.3f}, learned {s.learned:.3f})"
            )

    bell(1, 1)
    executed = "pass"
    token = choices.record(executed, context="quay")
    print("Emergency medicine, game chose", executed)

    guard = Character.restore(guard.save())
    choices = OutcomeLearner.restore(choices.save())
    state = guard.inspect()
    print(f"Restored {state.latest.label}, trust in Ada {guard.relationship('Ada').trust:.3f}")
    # The medicine arrived in time and the alarm proved harmless
    choices.resolve(token, 0.75)
    guard.resolve_adaptation(1, 5, False)
    guard.update_goal("watch", progress=0.5)
    bell(6)


def merchants(guard, time, shipment):
    options = [Action("inspect", bias=0.44), Action("allow", trust=1)]

    def compare(name):
        result = guard.evaluate_actions(shipment, options, other_id=name, explain=True)
        inspect, allow = result.scores
        r = allow.social.relationship
        print(
            f"{name}  trust {r.trust:+.3f}  affinity {r.affinity:+.3f}  "
            f"inspect {inspect.score:.3f}  allow (trust) {allow.social_utility:+.3f}  {result.best}"
        )

    print("\nSame sealed crate, before checking the merchants' promises")
    compare("Ada")
    compare("Eli")
    print("Ada keeps three promises. Eli breaks two.")
    for i, kept in enumerate((0, 1, 0), 1):
        guard.interact(Interaction(time + i, f"a{i}", "Ada", benefit=0.6, reliability=1))
        guard.interact(Interaction(time + i, f"e{i}", "Eli", reliability=kept))
    compare("Ada")
    compare("Eli")
    print("Ada breaks a commitment to the guard. Mira sees it happen.")
    guard.interact(Interaction(time + 4, "breach", "Ada", benefit=-1, reliability=0))
    mira = Character("Mira")
    mira.interact(
        Interaction(time + 4, "breach", "Ada", recipient_id="harbor", reliability=0, weight=0.5)
    )
    compare("Ada")
    r = mira.relationship("Ada")
    print(f"Mira  trust {r.trust:+.3f}  witnessed {r.witnessed.count}  direct {r.direct.count}")
    return compare


def watch(guard, time):
    watch_decision = guard.respond(Experience(time, "watch", 0, 0))
    compare = merchants(guard, time, watch_decision)
    actions = (
        Action("patrol", goals={"warehouse": 1}),
        Action("take cover", bias=0.05, goals={"safety": 1}),
        Action("cover Ada", other_id="Ada", affinity=0.6, goals={"safety": 1}),
        Action("backup", available=False, goals={"safety": 1, "warehouse": 1}),
    )
    history = OutcomeLearner([a.name for a in actions])

    def choose(label, decision):
        result = guard.evaluate_actions(decision, actions, explain=True)
        best = result.ranked[0]
        print(
            label,
            best.name,
            [(g.name, round(g.contribution, 3)) for g in best.goals],
            f"social {best.social_utility:+.3f}",
        )
        return history.record(best.name)

    print("The warehouse confirms the loading bay is secure. Half the patrol remains.")
    guard.update_goal("warehouse", progress=0.5)
    guard.set_goal(Goal("safety", motivation=0))
    first = choose("On watch:", watch_decision)
    alarm = guard.respond(Experience(time + 5, "gunfire", -0.4, 0.7, danger=1))
    guard.update_goal("safety", motivation=alarm.self_preservation)
    second = choose("Gunfire:", alarm)
    clear = guard.respond(Experience(time + 30, "all clear", 0.2, -0.2))
    history.resolve(first, 0)
    history.resolve(second, 1)
    guard.update_goal("safety", progress=1)
    choose("All clear:", clear)
    print("Warehouse progress:", guard.goals[0].progress, "Experiences:", guard.experience_count)
    print("Ada keeps four more promises. Recheck the original crate.")
    for i in range(4):
        guard.interact(Interaction(time + 31 + i, f"repair{i}", "Ada", reliability=1))
    compare("Ada")


def warnings():
    guard = Character("guard", adaptation=True)
    options = (Action("inspect", self_preservation=1), Action("continue", bias=0.35))
    print("\nQuay bell  |  Same personality, fresh emotions, ordinary recall off")
    print("After               Cue  Self-preservation   Guard     Control")
    tick = 0

    def compare(stage, label="bell", danger=0.5):
        # Fresh guards isolate saved adaptation from ordinary memory and emotion
        probe = Character("guard", guard.personality)
        probe.restore_adaptation(guard.save_adaptation())
        control = Character("guard", guard.personality)
        cue = probe.adaptation_at(label, tick, danger)
        event = Experience(tick, label, 0, 0, danger=danger)
        guards = (probe, control)
        decisions = [npc.respond(event, recall=False) for npc in guards]
        best = [npc.evaluate_actions(d, options).best for npc, d in zip(guards, decisions)]
        print(
            f"{stage:<18} {cue.effective:.3f}  {decisions[0].self_preservation:.3f} vs "
            f"{decisions[1].self_preservation:.3f}     {best[0]:<9} {best[1]}"
        )

    def bells(count, harm):
        nonlocal tick
        for _ in range(count):
            tick += 1
            guard.observe(Experience(tick, "bell", 0, 0, harm, danger=0.5, adaptation_id=tick))

    original = guard.personality
    compare("First warning")
    bells(6, False)
    compare("Six false alarms")
    compare("Immediate danger", danger=1)
    bells(1, True)
    compare("One incident")
    bells(4, True)
    compare("Four more")
    compare("Patrol", "patrol")
    bells(1, False)
    compare("Confirmed safe")
    tick += 3 * 3600
    compare("Three hours later")
    print("Original caution:", original.caution, "Current:", guard.personality.caution)


def play(commands):
    guard = Character("harbor", memory_limit=32, learning=True)
    control = Character("harbor", memory_limit=32)
    for actor in (guard, control):
        actor.set_goal(Goal("warehouse", priority=0.8))
    courier = "Ada"
    time = coins = 0
    print("Harbor watch  |  Inspect when avoidance reaches 0.38. The radio is offline.")
    print("The warehouse reports each shipment after the guard decides.")
    print(" Time  Courier  Cargo     Expected  Avoidance  Guard    No recall  Coins")
    for command in commands:
        action = command.strip().lower()
        if action == "quit":
            break
        if action == "alarm":
            watch(guard, time)
            break
        if action == "wait":
            time += 600
            print("Ten minutes pass.")
            continue
        if action == "switch":
            courier = "Eli" if courier == "Ada" else "Ada"
            print(f"{courier} takes the next shipment.")
            continue
        if action not in ("honest", "smuggle"):
            print("Choose honest or smuggle. You can also switch couriers, wait, alarm or quit.")
            continue

        # Only later decisions can use this shipment's outcome
        event = Experience(
            time,
            "delivery",
            0,
            0.12,
            danger=0.4,
            location="port",
            other_id=courier,
            consequence=1 if action == "honest" else -1,
        )
        decision = guard.respond(event)
        comparison = control.respond(event, recall=False)
        executed = guard.evaluate_actions(decision, OPTIONS).best
        alternative = control.evaluate_actions(comparison, OPTIONS).best
        if action == "honest":
            coins += 1
        else:
            coins += 3 if executed == "pass" else -2
        a = decision.appraisal
        expected = f"{a.expected_consequence:+.2f}" if a.outcome_support else "new"
        print(
            f"{time:4}s  {courier:<7}  {action:<8}  {expected:>8}  {decision.avoidance:9.3f}"
            f"  {executed:<7}  {alternative:<9}  {coins:5}"
        )
        time += 20


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="Read one command per line")
    args = parser.parse_args()
    if args.play:
        print("Type honest (+1 coin) or smuggle (+3 if passed, -2 if caught).")
        print("Use switch to change couriers or wait to skip ten minutes.")
        print("Type alarm to end on patrol or quit to stop here.")
        try:
            play(sys.stdin)
        except KeyboardInterrupt:
            print()
    else:
        play(REPLAY)
        warnings()
        checkpoint()
