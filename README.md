# autoresearch-ane

Autonomous optimization of Apple Neural Engine throughput using an LLM-driven experiment loop. Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — but instead of NVIDIA GPUs, we're targeting Apple's Neural Engine through its private (reverse-engineered) APIs.

The idea: give an LLM agent a fixed model (Stories110M), a single metric (`ms_per_step`), and let it run experiments autonomously — modifying kernel configurations, fusing operations, trying new MIL ops — until it hits a wall.

We started at **52.9ms/step**. We're now at **14.6ms/step**. That's a **72% speedup** and **4.0 TFLOPS** sustained on an M4 Pro.

## Why this exists

Apple's Neural Engine is a 15.8 TFLOPS accelerator sitting in every modern Mac, iPad, and iPhone. But outside of CoreML inference, nobody really uses it. The APIs are private, undocumented, and reverse-engineered from `AppleNeuralEngine.framework`. The few projects that touch it ([maderix/ANE](https://github.com/maderix/ANE)) get ~5-9% utilization on training workloads.

I wanted to see how far an LLM agent could push it autonomously — no manual tuning, just an experiment loop that runs until interrupted.

## Results

| Experiment | ms/step | Improvement | What changed |
|---|---|---|---|
| Baseline | 52.9 | — | Stories110M, all ops on ANE+CPU |
| Skip cross-entropy | 38.3 | 28% | CE was 21ms of pure CPU overhead |
| Skip LM head | 36.3 | 5% | No logits needed without CE |
| Numba JIT softmax | 21.5 | 41% | Fused scale+mask+softmax, 4.5x faster |
| Forward-only FFN | 17.6 | 18% | Drop 6912-ch backward intermediates |
| Fuse RMSNorm into ANE | 15.5 | 12% | mul+reduce_mean+pow at zero ANE cost |
| CPU Wo + pre-alloc buffers | 14.6 | 6% | Fewer ANE dispatches, zero-alloc hot loop |

Full experiment log in [`results.tsv`](results.tsv).

## How it works

The Neural Engine only speaks [MIL](https://apple.github.io/coremltools/source/coremltools.converters.mil.mil.ops.defs.html) (Model Intermediate Language). We generate MIL programs as text, compile them through the private `_ANEInMemoryModel` API, and dispatch them via IOSurface-backed I/O buffers.

```
train.py          — training loop, config knobs, numba softmax
ane/mil.py        — MIL program generators (fused QKV, FFN, RMSNorm)
ane/bridge.py     — Python ctypes wrapper around the C bridge
bridge/ane_bridge.m — Obj-C bridge to AppleNeuralEngine.framework (private APIs)
prepare.py        — bridge compilation, ANE verification, throughput eval
program.md        — agent instructions for the experiment loop
```

The model is Stories110M (768d, 2048 hidden, 12 heads, 12 layers, seq=256). Training is forward-only with random data — we're benchmarking throughput, not model quality.

## What we learned about the ANE

Things that work:
- **1x1 conv as matmul**: `[OC, IC, 1, 1]` weight with `[1, IC, 1, S]` input → `[1, OC, 1, S]`
- **Fused FFN**: SiLU gating (W1, W3, sigmoid, mul, W2) all in one kernel
- **Fused RMSNorm**: `mul → reduce_mean → pow(x, -0.5) → mul → mul` prepended to conv kernels at zero extra cost
- **Element-wise ops**: mul, sigmoid, add, pow, sqrt, real_div — all work when combined with at least one conv
- **Concat on channel dim**: packing multiple outputs into one tensor

Things that don't:
- **rsqrt**: ANE rejects it. Use `pow(x, -0.5)` instead
- **Dynamic matmul**: No reshape, transpose, or slice_by_size. ANE only does static conv patterns
- **fp16 I/O**: Kernels must use fp32 input/output with explicit cast to/from fp16 internally
- **3D tensors**: Everything must be 4D `[1, C, 1, S]`
- **Pure element-wise kernels**: ANE requires at least one conv op in the program
- **identity op**: Not valid MIL
- **numpy fp16 matmul**: No Accelerate BLAS dispatch — 40x slower than fp32

## Performance wall

At 14.6ms we're close to the sum of each component's measured ceiling (~13.6ms assuming zero overhead). The breakdown:

```
Numba softmax:      ~4.4ms (30%)  — numba JIT ceiling
ANE FFN:            ~3.0ms (21%)  — ANE compute bound
ANE QKV:            ~2.3ms (16%)  — ANE compute bound
CPU Wo matmul:      ~2.0ms (14%)  — Accelerate BLAS ceiling
Attention matmuls:  ~1.9ms (13%)  — Accelerate BLAS ceiling
Python/ctypes:      ~1.0ms  (7%)  — interpreter + FFI overhead
```

We tried C softmax with Accelerate's vForce — numba was faster (per-row ctypes overhead dominates at 256 elements). We tried batched `cblas_sgemm` — numpy already dispatches to Accelerate optimally. Online softmax was slower (double exp). The bridge is synchronous, so no CPU/ANE overlap.

These are empirical ceilings from profiling each piece in isolation — not true hardware limits. The real floor could be lower, but we'd need deeper instrumentation into ANE dispatch internals to know.

Breaking through would require native code for the forward loop, async ANE dispatch, or Metal compute shaders — all high effort for uncertain gains.

## Requirements

- Apple Silicon Mac (tested on M4 Pro)
- macOS 15+ (needs `AppleNeuralEngine.framework`)
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager

## Running

```bash
# Install dependencies
uv sync

# Compile the ANE bridge (automatic on first run)
cd bridge && make && cd ..

# Run the benchmark (5 minutes)
uv run python train.py
```

## Running the agent loop

The experiment loop is defined in [`program.md`](program.md). Point an LLM agent at it, give it the repo, and let it go. The agent modifies `train.py` and `ane/mil.py`, runs benchmarks, logs results, and keeps going until interrupted.

## Acknowledgments

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) for the original idea of LLM-driven optimization loops
- [maderix/ANE](https://github.com/maderix/ANE) for the reverse-engineered ANE bridge and private API documentation
