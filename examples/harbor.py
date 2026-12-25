"""Run a checkpoint replay, or use --play to choose each shipment."""

import argparse
import sys

from semblance import Action, Character, Experience

OPTIONS = (
    Action("inspect", avoidance=1),
    Action("pass", bias=0.38),
    Action("backup", self_preservation=1, available=False),
)
REPLAY = ("smuggle", "smuggle", "switch", "honest", "switch", "honest", "honest", "honest")


def play(commands):
    guard = Character("harbor", memory_limit=32)
    control = Character("harbor", memory_limit=32)
    courier = "Ada"
    time = coins = 0
    print("Harbor watch  |  Inspect when avoidance reaches 0.38. The radio is offline.")
    print("The warehouse reports each shipment after the guard decides.")
    print(" Time  Courier  Cargo     Expected  Avoidance  Guard    No recall  Coins")
    for command in commands:
        action = command.strip().lower()
        if action == "quit":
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
            print("Choose honest or smuggle. You can also switch couriers, wait or quit.")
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
        result = guard.evaluate_actions(decision, OPTIONS)
        verdict = result.best
        alternative = control.evaluate_actions(comparison, OPTIONS).best
        if action == "honest":
            coins += 1
        else:
            coins += 3 if verdict == "pass" else -2
        a = decision.appraisal
        expected = f"{a.expected_consequence:+.2f}" if a.outcome_support else "new"
        print(
            f"{time:4}s  {courier:<7}  {action:<8}  {expected:>8}  {decision.avoidance:9.3f}"
            f"  {verdict:<7}  {alternative:<9}  {coins:5}"
        )
        time += 20


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="Read one command per line")
    args = parser.parse_args()
    if args.play:
        print("Type honest (+1 coin) or smuggle (+3 if passed, -2 if caught).")
        print("Use switch to change couriers, wait to skip ten minutes or quit to end.")
    play(sys.stdin if args.play else REPLAY)
