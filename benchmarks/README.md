# Runtime costs

If your game calls Semblance from Python, use [benchmark.py](benchmark.py). Its timings
include the cost of converting Python values when you use the native extension.
[benchmark.cpp](benchmark.cpp) calls the C++ SDK directly. Neither benchmark needs game
assets or research data.

## Choose a workload

| Python option | What the timer covers |
| --- | --- |
| No option | `advance` and one `respond` per NPC, with recall off and on |
| `--actions` | Evaluate 2 to 16 actions and read the winner or the full ranking |
| `--batch` | Compare individual calls with batches returning all scores or names only |
| `--goals` | Score linked actions and measure goal updates and persistence separately |
| `--relationships 4` | Score social actions and time direct or witnessed interactions |
| `--learning` | Predict and record choices, including separate timings for delayed feedback |
| `--adaptation 4` | Look up cues and update risk with immediate or delayed evidence |
| `--runtime 8` | Read state after eight events and time snapshot round trips separately |

Before each tick, the default workload prepares one event for the whole population.
It cycles through four identities, and each NPC keeps up to 32 events.

The batch workload reuses each NPC's decision and shares one tuple of actions across
requests. It times request preparation separately. To measure what happens when a new
contact displaces an old one, run `--relationships 64` at the default capacity.

## Reproduce the Python measurements

Follow the [Python setup](../README.md#python) and install the matching native extension
for comparisons. Check the `Backend` line. Requesting a missing extension stops the run.

In PowerShell, run twice from the repository root, changing `python` to `native` on the
first line for the second pass.

```powershell
$env:SEMBLANCE_BACKEND = "python"
foreach ($n in 10, 100, 1000, 10000) {
    python benchmarks/benchmark.py --npcs $n --ticks 31
}
python benchmarks/benchmark.py --npcs 100 --ticks 31 --batch
Remove-Item Env:SEMBLANCE_BACKEND
```

Replace `--batch` with the option for any other workload you want to time.
In a POSIX shell, this loop runs the listed workloads on both backends.

```sh
for backend in python native; do
    export SEMBLANCE_BACKEND=$backend
    for n in 10 100 1000 10000; do
        python benchmarks/benchmark.py --npcs "$n" --ticks 31
    done
    for mode in --batch --actions --goals --learning "--runtime 8" \
        "--relationships 4" "--relationships 64" "--adaptation 4"; do
        python benchmarks/benchmark.py --npcs 100 --ticks 31 $mode
    done
done
unset SEMBLANCE_BACKEND
```

The benchmark discards 32 warmup ticks, then reports the median and nearest-rank p95
for the whole population per tick. With 31 measured ticks, p95 is the second slowest tick.

To get µs/NPC, divide the median batch time in microseconds by the number of NPCs.
This average hides differences between NPCs, including how long the slowest one took.

## Reproduce the standalone C++ measurements

Configure a Release build with testing enabled. CMake needs Python 3.12+ during configuration.

```sh
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/bench --target semblance_benchmark --config Release
build/bench/semblance_benchmark --runtime
```

With Visual Studio, run `build/bench/Release/semblance_benchmark.exe --runtime`.
The benchmark tests fixed population sizes from 1 to 10,000. Each character keeps up to
32 events.

Omit `--runtime` to measure learners. Pass `--actions` to time responses and action scoring.
Run `--goals` separately to measure goal handling. The `--relationships` and `--adaptation`
workloads also run separately. These switches take no counts.

Compare the two Python backends on the same workload. Standalone C++ restores the same
snapshot into existing characters named `guard`. Python creates a new object from each
character's own snapshot, then discards it. That difference affects restore timings.

## What the memory figures include

The default Python benchmark uses `tracemalloc` to sample up to 100 characters.
It measures retained Python allocations after 64 responses per character. The C++ heap
is outside its scope.

In workloads that report allocations, the standalone benchmark replaces `operator new` to
count the bytes requested by allocations still in use. That count excludes allocator
bookkeeping. Neither benchmark measures total process memory. The serialized size is the
length of the save in bytes.

## Recorded builds

Both sets of results were reported as Semblance 0.9.2. The [original commit][results]
declares 0.9.1 in `pyproject.toml`. The exact benchmark revision is unconfirmed.

[results]: https://github.com/Tome-ml/Semblance/commit/f6b5eb3f05c6eec92d59c871d8d84935e8b3332b

## Windows 11 measurements

The Windows run used an Intel Core i5-13400F under Windows 11 x86-64 (build 26300)
with CPython 3.12.4 and the default Windows scheduler. Both the native extension and
the standalone SDK were Release builds compiled with MSVC 19.50. Each result comes from
a single run with 32 warmup ticks and 31 measured ticks.

### How much time does one experience per NPC take?

With recall enabled, each pair gives the median and p95 in milliseconds for the whole
population. The per-NPC figures use the median tick time and are in microseconds.

| NPCs | Python ms | Native via Python ms | Python µs/NPC | Native via Python µs/NPC |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.079 / 0.085 | 0.036 / 0.045 | 7.890 | 3.590 |
| 100 | 0.793 / 0.814 | 0.352 / 0.472 | 7.927 | 3.518 |
| 1,000 | 8.330 / 8.644 | 3.673 / 3.799 | 8.330 | 3.673 |
| 10,000 | 83.256 / 197.980 | 38.576 / 40.129 | 8.326 | 3.858 |

For 1,000 NPCs, the median tick took about 50% of a 16.67 ms frame in Python and 22% with
the native extension. Those timings exclude action scoring and game logic. At 10,000 NPCs,
the Python p95 was more than twice the median. Run the workload on your target hardware
before deciding how many NPCs to update together.

### How much does action scoring cost for 100 NPCs?

Each pair gives the median and p95 in milliseconds for a single operation across 100 NPCs.
The scoring runs use four candidate actions. In the goals run, each action links to three
goals and prediction is off. Batch timings exclude request preparation.

| Operation | Python | Native via Python |
| --- | ---: | ---: |
| Advance time with demand | 0.236 / 0.243 | 0.017 / 0.018 |
| Respond without recall | 0.794 / 0.813 | 0.353 / 0.455 |
| Individual calls, all scores | 0.363 / 0.457 | 0.249 / 0.254 |
| Batch, all scores | 0.403 / 0.488 | 0.249 / 0.257 |
| Batch, names only | 0.415 / 0.519 | 0.131 / 0.132 |
| Evaluate actions and read best | 0.391 / 0.397 | 0.277 / 0.283 |
| Same actions with prediction enabled | 1.125 / 1.235 | 0.355 / 0.383 |
| Score against four goals | 0.642 / 0.654 | 0.325 / 0.430 |
| Social scoring, four contacts | 0.579 / 0.794 | 0.278 / 0.336 |
| Social scoring, 64 contacts | 0.631 / 0.682 | 0.304 / 0.449 |
| Outcome learner, predict and record | 0.873 / 0.898 | 0.292 / 0.372 |
| Resolve a safe cue, four adaptation contexts | 0.158 / 0.164 | 0.023 / 0.023 |

Returning only the winning names nearly halved the median batch time with the native
extension. In pure Python, returning all scores was slightly faster. The median cost of
preparing requests was another 0.020 ms in Python and 0.019 ms with the extension.

### What does saving a game cost?

Run Python with `--runtime 8` and use the eight-event results from C++ `--runtime`.
Each pair gives the median and p95 in milliseconds for 100 characters. The standalone
C++ run reuses existing characters when restoring snapshots.

| Operation | Python | Native via Python | Standalone C++ |
| --- | ---: | ---: | ---: |
| Inspect | 0.303 / 0.319 | 0.704 / 0.745 | 0.0067 / 0.0067 |
| Save | 14.164 / 14.923 | 0.275 / 0.280 | 0.2628 / 0.2684 |
| Restore | 19.641 / 20.304 | 0.721 / 0.729 | 0.4757 / 0.4930 |

The first snapshot took 1,436 bytes on both Python backends. The standalone C++ run used
a longer character ID, which brought the snapshot to 1,440 bytes.

With a 32-event history, retained Python allocations averaged 11.5 KiB per character in
pure Python and 1.2 KiB with the extension. The sample included 100 characters.

The standalone C++ learner benchmark measured an average of 4,840.39 bytes in live
allocations per outcome learner across 100 learners. One learner save took 1,529 bytes.

## Debian 13 measurements

<details>
<summary>AMD EPYC 9V74</summary>

The shared Debian 13 x86-64 VM used an AMD EPYC 9V74 and CPython 3.12.14.
Both the extension and the standalone SDK used GCC 14.2 with CMake's Release flags
(`-O3 -DNDEBUG`). Each process ran on one logical CPU (`taskset -c 2`).
The Python columns correspond to `python` and `native` as reported by `semblance.backend`.

### Processing one experience per NPC

These runs include recall. Times are in milliseconds per tick (median / p95) and
microseconds per NPC, calculated from the median.

| NPCs | Python ms | Native via Python ms | Python µs/NPC | Native via Python µs/NPC |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.088 / 0.299 | 0.038 / 0.065 | 8.794 | 3.803 |
| 100 | 1.467 / 3.559 | 0.395 / 0.554 | 14.674 | 3.945 |
| 1,000 | 14.826 / 35.213 | 5.783 / 8.667 | 14.826 | 5.783 |
| 10,000 | 150.993 / 225.259 | 67.736 / 87.788 | 15.099 | 6.774 |

### Scheduling 100 active characters

The first three rows time the same four candidates in `--batch`. The other rows come from
independent workloads. Each pair gives the median and p95 in milliseconds for all 100 NPCs.

| Operation | Python | Native via Python |
| --- | ---: | ---: |
| Individual calls, collect all scores | 0.448 / 1.882 | 0.314 / 0.933 |
| Batch, all scores | 0.539 / 0.819 | 0.327 / 2.914 |
| Batch, names only | 0.559 / 0.868 | 0.146 / 0.367 |
| Evaluate four actions, read best | 0.602 / 2.216 | 0.314 / 0.522 |
| Same actions with outcome prediction | 1.708 / 3.537 | 0.634 / 1.714 |
| Four goals, three links per action | 0.841 / 1.778 | 0.326 / 0.489 |
| Social scoring, four relationships | 1.052 / 2.984 | 0.435 / 1.388 |
| Social scoring, 64 relationships | 0.893 / 2.540 | 0.571 / 1.842 |
| Outcome learner, predict and record | 1.349 / 4.264 | 0.480 / 1.560 |
| Resolve a safe cue, four adaptation contexts | 0.160 / 0.283 | 0.027 / 0.151 |
| Inspect after eight events | 0.297 / 0.371 | 1.299 / 2.124 |
| Save after eight events | 22.915 / 43.410 | 0.450 / 0.974 |
| Restore eight-event snapshots | 27.235 / 34.959 | 1.132 / 2.538 |

At the median, scoring a full batch of four actions per NPC took 3.2% of a 16.67 ms frame
in Python and 2.0% with the extension. The benchmark starts with prepared decisions, so
allow extra time for perception and response generation in your game.

With the extension, returning only names took less time than returning all scores.
Pure Python was faster at inspecting the full character state.

The VM's p95 varied between runs. In a repeat of `--batch` with `--ticks 101`, the full
batch took 0.526 ms at the median in Python and 0.289 ms with the extension. The p95
times were 2.045 ms and 0.920 ms respectively.

### Memory and storage

After 64 responses with a 32-event limit, retained Python allocations averaged
11.5 KiB per character in Python and 1.4 KiB with the extension. In the separate
eight-event workload, the first character's snapshot occupied 1,436 bytes on both backends.

### Standalone C++

Each of the 100 characters had eight events in memory. A snapshot took 1,440 bytes.
Timings are in milliseconds for the full batch.

| Operation | Median | p95 |
| --- | ---: | ---: |
| Inspect | 0.0033 | 0.0035 |
| Save | 0.314 | 0.995 |
| Restore | 0.340 | 0.655 |

</details>
