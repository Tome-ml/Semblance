<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

![version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FTome-ml%2FSemblance%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=111111&style=flat-square&labelColor=555555)
![godot](https://img.shields.io/badge/Godot-4.7-111111?style=flat-square&labelColor=555555)
![python](https://img.shields.io/badge/Python-3.12%2B-111111?style=flat-square&labelColor=555555)
![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555)
![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

[Download](https://github.com/Tome-ml/Semblance/releases/latest) · [Godot](integrations/godot/) · [Python](src/semblance/) · [C++](native/include/semblance/semblance.hpp)

</div>

Semblance is game AI middleware that gives NPCs psychological continuity.

Characters remember past encounters and develop relationships that influence their decisions. Optional machine learning allows them to adapt through experience.

Semblance works alongside your existing AI systems, leaving you in control of gameplay.

## Features

- **Personality** — Individual traits shape emotional and physiological responses.
- **Memory** — Past experiences influence how characters perceive familiar situations.
- **Relationships** — Characters form their own opinions of others.
- **Goals** — Personal priorities influence which actions characters favor.
- **Decision-making** — Inspect how characters evaluate each available action.
- **Machine learning** — Characters learn from the consequences of their actions.
- **Behavioral adaptation** — Repeated experiences can change how characters respond. Experimental.

## Getting started

### Godot

Extract the [Godot addon](https://github.com/Tome-ml/Semblance/releases/latest) alongside `project.godot` with the editor closed.

Supports Godot 4.7.x on Windows and Linux x86-64.

[Integration guide](integrations/godot/)

### Python

Install from the repository root and run the interactive example.

```sh
python -m pip install .
python examples/harbor.py --play
```

[View example](examples/harbor.py)

### C++

Set `CMAKE_PREFIX_PATH` to the extracted SDK directory and link your target.

```cmake
find_package(Semblance CONFIG REQUIRED)
target_link_libraries(consumer PRIVATE Semblance::semblance)
```

[SDK example](tests/consumer/main.cpp)

## Built with Semblance

[Human Factor](https://github.com/Tome-ml/Human-Factor) is a single-player AI overhaul for *Ready or Not* that gives NPCs persistent memories and adaptive behavior throughout a mission.

[Download on Nexus Mods](https://www.nexusmods.com/readyornot/mods/10105)

## License

[Apache License 2.0](LICENSE)

<p align="center">
  <a href="https://tome.ml">
    <img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170">
  </a>
</p>
