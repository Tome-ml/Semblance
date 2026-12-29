<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

![version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FTome-ml%2FSemblance%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=111111&style=flat-square&labelColor=555555) ![python](https://img.shields.io/badge/python-3.12%2B-111111?style=flat-square&labelColor=555555) ![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555) ![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

</div>

Semblance is a game AI library that combines character simulation with online machine learning.

It models the internal state of individual NPCs and how that state evolves through experience. Characters form relationships and make decisions influenced by their personalities and memories.

Semblance integrates with existing game AI systems and runs entirely locally without third-party runtime dependencies.

## Features

- **Character simulation** — Individual personalities shape how characters respond emotionally and physically to their experiences.
- **Memory** — Past experiences influence how characters interpret new situations.
- **Relationships** — Characters develop individual perceptions of others through social interactions.
- **Goals** — Personal objectives influence decisions based on their priority and progress.
- **Decision-making** — Evaluates available actions and explains how each score was calculated.
- **Machine learning** — Optional online learning allows characters to adjust their expectations based on observed outcomes.
- **Behavioral adaptation** — Experimental support for changing responses to recurring experiences.

## Getting started

[Download the Python wheel or Windows x64 SDK](https://github.com/Tome-ml/Semblance/releases/latest).

### Python

With Python 3.12 or later, install from the repository root.

```sh
python -m pip install .
```

For optional native acceleration, install the matching wheel from the SDK `python` directory or run `python -m pip install ./native/python` with a C++20 toolchain. Set `SEMBLANCE_BACKEND` to `auto` (default), `python` or `native`. Check `semblance.backend` to see which one is active.

### C++20

Set `CMAKE_PREFIX_PATH` to the SDK directory. Add this to `CMakeLists.txt` with your target name in place of `consumer`.

```cmake
find_package(Semblance CONFIG REQUIRED)
target_link_libraries(consumer PRIVATE Semblance::semblance)
```

Include `<semblance/semblance.hpp>` in your code.

Run these commands from the repository root with CMake 3.22 or later and a C++20 compiler.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/native --config Release
cmake --install build/native --config Release --prefix "$PWD/build/sdk"
```

## Machine learning

Set `learning=True` to enable Bayesian learning.

The experimental [`OutcomeLearner`](src/semblance/learning/outcomes.py) predicts the next choice. For delayed feedback, pass the token from `record` to `resolve`.

## Resources

- [Python harbor example](examples/harbor.py)
- [C++ SDK example](tests/consumer/main.cpp)
- [Python API](src/semblance/)
- [C++ API](native/include/semblance/semblance.hpp)
- [Releases](https://github.com/Tome-ml/Semblance/releases)

## Projects

[Human Factor](https://github.com/Tome-ml/Human-Factor) is a single-player AI overhaul for *Ready or Not* powered by Semblance.

## License

Semblance is licensed under [Apache 2.0](LICENSE).

<p align="center">
  <a href="https://tome.ml"><img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170"></a>
</p>
