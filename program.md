# autoresearch-ane

This is an experiment to have the LLM autonomously optimize Apple Neural Engine utilization. The model is fixed (Stories110M). The goal is to minimize `ms_per_step` by pushing more compute onto the ANE and reducing CPU bottlenecks.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar9`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `program.md` — this file. Experiment rules and ANE constraints.
   - `prepare.py` — fixed constants, bridge compilation, ANE verification, evaluation. Do not modify.
   - `train.py` — the main file you modify. ANE config knobs, training loop, data layout.
   - `ane/mil.py` — MIL kernel generators. You can add new fused kernels or modify existing ones.
   - `ane/bridge.py` — Python ctypes wrapper. You can modify this (carefully).
   - `test_ane.py` — ANE kernel test suite. Run with `uv run test_ane.py` to verify kernels work after changes.
4. **Initialize results.tsv**: Create `results.tsv` with header row. Run `uv run train.py` once to establish YOUR baseline on this hardware.
5. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on Apple Silicon. The training script runs for a **fixed time budget of 5 minutes** (wall clock). You launch it simply as: `uv run train.py`.

**What you CAN modify:**
- `train.py` — ANE/CPU work split, kernel fusion, data layout, attention implementation, sequence handling, anything in the training loop.
- `ane/mil.py` — MIL kernel generators. Add new fused kernels, try new MIL ops (softmax, elementwise, etc.), change kernel structure.
- `ane/bridge.py` — Python bridge wrapper. Add helpers, optimize I/O path, change compilation flow.

**What you CANNOT modify:**
- `prepare.py` — read-only. Fixed evaluation and constants.
- `bridge/ane_bridge.h`, `bridge/ane_bridge.m`, `bridge/Makefile` — the C bridge to ANE private APIs. These work and are fragile. Do not touch.
- Do not install new packages or add dependencies beyond what's in `pyproject.toml`.

**The goal is simple: get the lowest ms_per_step.** The model dimensions are fixed (Stories110M: 768d, 2048h, 12 heads, 12 layers). The training is forward-only with random data — we are benchmarking throughput, not model quality. Everything else is fair game.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Removing something and getting equal or better results is a great outcome.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## ANE constraints you must know

These were discovered through extensive debugging. Violating them causes silent failures or `InvalidMILProgram` errors:

1. **fp32 I/O**: ANE MIL programs MUST have fp32 input/output tensors with explicit `cast` to/from fp16 inside the kernel. fp16 I/O is rejected.
2. **4D tensors only**: ANE rejects 3D tensors. All tensors must be `[1, C, 1, S]` (channel-first, 4D).
3. **BLOBFILE offset**: Must be `uint64(64)` — points to the 64-byte chunk header, not the raw fp16 data at 128.
4. **Named conv params**: Conv operations require named const variables (`c_pad_type`, `c_strides`, `c_pad`, `c_dilations`, `c_groups`). Inline params fail.
5. **Single output**: Multi-output via separate IOSurfaces doesn't work. Use `concat` to pack into one output tensor, split on CPU.
6. **Weight baking**: ANE bakes weights at compile time. Changing weights requires full recompilation. Weight reload (unload→write→load) does not change the computation.
7. **No dynamic matmul**: `slice_by_size`, `reshape`, `transpose` ops are rejected. Stick to conv-based patterns.
8. **No identity op**: Not valid MIL.

## Experiment ideas

The current breakdown (~53ms/step) is:
- **Attention: 28ms (39%)** — CPU matmul + softmax, cache-thrashing with ANE
- **Cross entropy: 21ms (28%)** — softmax over [32000, 255]
- **ANE FFN: 10ms (13%)** — includes Python/IOSurface overhead
- **ANE QKV+Wo: 8ms (11%)** — includes overhead
- **RMSNorm: 3ms (5%)** — CPU element-wise
- **LM head: 3ms (4%)** — ANE

Possible directions (not exhaustive):
- Move attention softmax to ANE (MIL supports `reduce_max`, `exp`, `reduce_sum` ops)
- Fuse RMSNorm into ANE kernels
- Reduce ANE I/O overhead (fewer kernel invocations, bigger fused kernels)
- Fuse attention QK^T matmul with masking and softmax
- Optimize cross-entropy computation
- Change data layouts to reduce CPU reshaping overhead
- Pipeline ANE and CPU work (overlap computation)
- Tile or batch operations differently

## Output format

The script prints a summary like this:

```
ms_per_step:      53.200
p50_ms:           52.800
p99_ms:           55.100
std_ms:           1.200
steps_per_sec:    18.80
num_steps:        1400
total_seconds:    300.1
compile_count:    37
ane_qkv:          True
ane_ffn:          True
ane_wo:           True
ane_lm_head:      True
fuse_ffn:         True
fuse_qkv:         True
```

Extract key metrics:

```
grep "^ms_per_step:\|^compile_count:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 5 columns:

```
commit	ms_per_step	kernels	status	description
```

1. git commit hash (short, 7 chars)
2. ms_per_step achieved (e.g. 53.200) — use 0.000 for crashes
3. compile_count (number of ANE kernels compiled)
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	ms_per_step	kernels	status	description
b6c9184	53.200	37	keep	baseline
a2b3c4d	48.100	38	keep	fused RMSNorm+QKV kernel
c4d5e6f	55.900	37	discard	unfused FFN (more overhead)
d5e6f7g	0.000	0	crash	softmax kernel compile failed
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar9`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` (and optionally `ane/mil.py`, `ane/bridge.py`) with an experimental idea.
3. `git add train.py ane/mil.py ane/bridge.py && git commit -m "experiment: <description>"` (only add files you changed; never `git add -A`)
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^ms_per_step:\|^compile_count:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv
8. If ms_per_step improved (lower), `git add results.tsv && git commit --amend --no-edit` to include the log, advancing the branch
9. If ms_per_step is equal or worse, record the discard commit hash, then `git reset --hard <previous kept commit>` to discard it cleanly

**Timeout**: Each experiment should take ~6 minutes total (5 min training + ~1 min compile/startup). If a run exceeds 10 minutes, kill it and treat it as a failure.

**Crashes**: If a run crashes (e.g. ANE compilation failure, a bug), use your judgment: If it's something easy to fix (typo, shape mismatch), fix and re-run. If the idea itself is broken, skip it, log "crash", and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read the ANE constraints, try combining previous near-misses, try new MIL op combinations, try more radical kernel designs. The loop runs until the human interrupts you, period.
