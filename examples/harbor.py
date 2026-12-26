"""Run a checkpoint replay, or use --play to choose each shipment."""

import argparse
import sys

from semblance import Action, Character, Experience, Goal, OutcomeLearner

OPTIONS = (
    Action("inspect", avoidance=1, goals={"warehouse": 0.05}),
    Action("pass", bias=0.42),
    Action("backup", self_preservation=1, available=False),
)
REPLAY = ("smuggle", "smuggle", "switch", "honest", "switch", "honest", "honest", "honest", "alarm")


def watch(guard, time):
    actions = (
        Action("patrol", goals={"warehouse": 1}),
        Action("cover", goals={"safety": 1}),
        Action("backup", available=False, goals={"safety": 1, "warehouse": 1}),
    )
    history = OutcomeLearner([a.name for a in actions])

    def choose(label, decision):
        result = guard.evaluate_actions(decision, actions, explain=True)
        best = result.ranked[0]
        print(label, best.name, [(g.name, g.contribution) for g in best.goals])
        return history.record(best.name)

    print("The warehouse confirms the loading bay is secure. Half the patrol remains.")
    guard.update_goal("warehouse", progress=0.5)
    guard.set_goal(Goal("safety", motivation=0))
    first = choose("On watch:", guard.respond(Experience(time, "watch", 0, 0)))
    alarm = guard.respond(Experience(time + 5, "gunfire", -0.4, 0.7, danger=1))
    guard.update_goal("safety", motivation=alarm.self_preservation)
    second = choose("Gunfire:", alarm)
    clear = guard.respond(Experience(time + 30, "all clear", 0.2, -0.2))
    history.resolve(first, 0)
    history.resolve(second, 1)
    guard.update_goal("safety", progress=1)
    choose("All clear:", clear)
    print("Warehouse progress:", guard.goals[0].progress, "Experiences:", guard.experience_count)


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

        # The consequence enters memory only after this decision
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
        print("Use switch to change couriers, wait to skip ten minutes or alarm to end on patrol.")
    play(sys.stdin if args.play else REPLAY)
