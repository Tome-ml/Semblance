"""Convert raw AGAIN telemetry from completed windows into immutable inputs shared across models."""

from collections import Counter
from dataclasses import dataclass
from math import floor

from semblance import Experience

GAMES = {
    "TinyCars": "tiny",
    "Solid": "solid",
    "ApexSpeed": "apex",
    "Heist!": "fps",
    "Shootout": "gallery",
    "TopDown": "topdown",
    "Run'N'Gun": "gun",
    "Pirates!": "platform",
    "Endless": "endless",
}
GENRES = {
    game: genre
    for genre, games in {
        "racing": ("tiny", "solid", "apex"),
        "shooter": ("fps", "gallery", "topdown"),
        "platform": ("gun", "platform", "endless"),
    }.items()
    for game in games
}
TITLES = {"platform": "Platformer", "shooter": "Shooter", "racing": "Racing"}


COMBAT = (
    "player_death",
    "player_damaged",
    "player_kill_count",
    "player_health",
    "player_health_pickup",
    "bot_shooting",
)
SIGNALS = {
    "Racing": (
        "player_lap",
        "player_is_crashing",
        "player_is_off_road",
        "visible_obstacle_count",
        "player_is_mid_air",
        "player_is_looping",
    ),
    "Shooter": (*COMBAT, "player_healing", "bot_aim_at_player", "bot_projectile_count"),
    "Platformer": (
        *COMBAT,
        "player_point_pickup",
        "player_power_pickup",
        "player_is_colliding_left",
        "player_is_colliding_right",
        "player_is_colliding_above",
        "bot_charging",
    ),
}
PULSE = 0.12

# Context comes from the scene independently
CONTEXTS = {
    "off road": ("player_is_off_road",),
    "obstacle": ("visible_obstacle_count",),
    "loop": ("player_is_looping",),
    "airborne": ("player_is_mid_air",),
    "charge": ("bot_charging",),
    "projectile": ("bot_projectile_count",),
    "gunfire": ("bot_shooting",),
    "targeted": ("bot_aim_at_player",),
    "overhead contact": ("player_is_colliding_above",),
    "side contact": ("player_is_colliding_left", "player_is_colliding_right"),
}
LABELS = (*CONTEXTS, "visible bot", "activity")


@dataclass(frozen=True)
class Window:
    t: int
    activity: float
    onset: Experience | None
    rich: Experience | None
    seed: int = 41703


def prepare(game, windows, *, seed=41703):
    """No target fields. State is local to one contiguous block."""
    genre = TITLES[GENRES[game]]
    last = {}
    recovered = False
    previous = simple = None
    inputs, counts = [], Counter()
    for t, x, visible, samples in windows:
        flags = set()
        for sample in samples:
            row = dict(zip(SIGNALS[genre], sample, strict=True))
            flags.update(k for k, value in row.items() if value)
            if genre == "Racing":
                if row["player_is_crashing"] and not last.get("player_is_crashing"):
                    flags.add("crash")
                if last and floor(row["player_lap"]) > floor(last["player_lap"]):
                    flags.add("lap")
            else:
                if not (row["player_health_pickup"] or row.get("player_healing")):
                    recovered = False
                elif not recovered and 0 < last.get("player_health", 0) < row["player_health"]:
                    flags.add("recovery")
                    recovered = True
            last = row

        loss = flags & {"player_damaged", "crash"}
        gain = flags & {
            "player_kill_count",
            "player_point_pickup",
            "player_power_pickup",
            "recovery",
        }
        harm = 1.0 if "player_death" in flags else 0.5 * bool(loss)
        benefit = 1.0 if "lap" in flags else 0.5 * bool(gain)
        value = benefit - harm if harm or benefit else None
        label = None
        if x or value is not None:
            label = next(
                (key for key, fields in CONTEXTS.items() if not flags.isdisjoint(fields)),
                "visible bot" if visible else "activity",
            )

        rich = None
        if label and (label != previous or value is not None):
            rich = Experience(t, label, PULSE * (value or 0), PULSE, danger=harm, consequence=value)
            counts["event/" + label] += 1
            outcome = "unknown" if value is None else "balanced"
            if value:
                outcome = "harm" if value < 0 else "benefit"
            counts["outcome/" + outcome] += 1
        counts.update(sorted(flags - {"player_health", "player_lap"}))
        onset = Experience(t, str(visible), 0, PULSE) if x and visible != simple else None
        inputs.append(Window(t, x, onset, rich, seed))
        previous, simple = label, visible if x else None
    return inputs, counts
