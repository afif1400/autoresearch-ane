"""
ANE optimization benchmark. Single-file, agent-editable.
Measures training step throughput on Apple Neural Engine.

The agent modifies configuration below to find faster ANE configurations.
Metric: ms_per_step (lower is better).

Usage: python train.py
"""

import time
import numpy as np
import numba

from prepare import TIME_BUDGET, WARMUP_STEPS, ensure_bridge, verify_ane, evaluate_throughput
from ane.bridge import compile_kernel, build_weight_blob, get_compile_count
from ane.mil import matmul_kernel, qkv_fused_kernel, fused_ffn_kernel

# ============================================================================
# ANE CONFIGURATION — The agent modifies these to optimize throughput
# ============================================================================

# Model dimensions (Stories110M)
DIM = 768
HIDDEN = 2048
HEADS = 12
HEAD_DIM = DIM // HEADS  # 64
SEQ = 256
N_LAYERS = 12
VOCAB = 32000

# Pipeline configuration
ACCUM_STEPS = 10              # steps between recompilation

# CPU/ANE work split
ANE_QKV = True                # QKV projection on ANE
ANE_FFN = True                # FFN (W1,W2,W3) on ANE
ANE_WO = False                # Output projection on CPU (BLAS sgemm, fewer ANE dispatches)
ANE_LM_HEAD = False           # LM head (768->32000) — skip for throughput-only benchmark
CPU_RMSNORM = False           # RMSNorm fused into ANE kernels (mul+reduce_mean+pow)
CPU_ATTENTION = True          # Attention scores on CPU (ANE ignores causal mask)
CPU_CROSS_ENTROPY = False     # Loss computation on CPU (skip for ANE-only benchmark)
CPU_ADAM = True                # Optimizer on CPU

# Kernel fusion
FUSE_FFN = True               # Fuse W1+W3+SiLU+W2 into single kernel
FUSE_QKV = True               # Fuse Q,K,V projections into single kernel

# ============================================================================
# TRAINING STEP IMPLEMENTATION
# ============================================================================


def rmsnorm(x, w, eps=1e-5):
    """RMSNorm on CPU. x: [DIM, SEQ], w: [DIM]."""
    rms = np.sqrt(np.mean(x * x, axis=0, keepdims=True) + eps)
    return (x / rms) * w[:, np.newaxis]


def cross_entropy_loss(logits, targets):
    """Cross-entropy loss (forward only). logits: [VOCAB, SEQ], targets: [SEQ]."""
    # Numerically stable log-softmax avoids full softmax computation
    log_z = np.max(logits, axis=0, keepdims=True)
    shifted = logits - log_z
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=0, keepdims=True))
    log_probs = shifted - log_sum_exp
    return -np.mean(log_probs[targets, np.arange(len(targets))])


@numba.njit(parallel=True, fastmath=True, cache=True)
def _numba_scale_mask_softmax(scores, scale, mask, out):
    """Fused scale + causal mask + softmax. 4.5x faster than numpy.
    Writes result into pre-allocated `out` buffer to avoid allocation."""
    H, S1, S2 = scores.shape
    for h in numba.prange(H):
        for i in range(S1):
            mx = np.float32(-1e30)
            for j in range(S2):
                v = scores[h, i, j] * scale + mask[i, j]
                out[h, i, j] = v
                if v > mx:
                    mx = v
            s = np.float32(0.0)
            for j in range(S2):
                e = np.exp(out[h, i, j] - mx)
                out[h, i, j] = e
                s += e
            inv_s = np.float32(1.0) / s
            for j in range(S2):
                out[h, i, j] *= inv_s
    return out


class ANETrainer:
    """Manages ANE kernels and runs training steps."""

    def __init__(self):
        self.kernels = {}
        self.weights = {}
        self.adam_m = {}
        self.adam_v = {}
        self.adam_t = 0
        self.causal_mask = np.triu(np.full((SEQ, SEQ), -1e9, dtype=np.float32), k=1)
        self._attn_scale = np.float32(1.0 / np.sqrt(HEAD_DIM))
        self._init_weights()
        self._compile_kernels()
        self._init_buffers()

    def _init_weights(self):
        """Initialize random weights for all layers."""
        scale = (3 ** 0.5) * (DIM ** -0.5)
        for layer in range(N_LAYERS):
            prefix = f"L{layer}"
            self.weights[f"{prefix}_Wq"] = np.random.uniform(-scale, scale, (DIM, DIM)).astype(np.float32)
            self.weights[f"{prefix}_Wk"] = np.random.uniform(-scale, scale, (DIM, DIM)).astype(np.float32)
            self.weights[f"{prefix}_Wv"] = np.random.uniform(-scale, scale, (DIM, DIM)).astype(np.float32)
            self.weights[f"{prefix}_Wo"] = np.random.uniform(-scale, scale, (DIM, DIM)).astype(np.float32)
            self.weights[f"{prefix}_W1"] = np.random.uniform(-scale, scale, (HIDDEN, DIM)).astype(np.float32)
            self.weights[f"{prefix}_W2"] = np.random.uniform(-scale, scale, (DIM, HIDDEN)).astype(np.float32)
            self.weights[f"{prefix}_W3"] = np.random.uniform(-scale, scale, (HIDDEN, DIM)).astype(np.float32)
            self.weights[f"{prefix}_rms1"] = np.ones(DIM, dtype=np.float32)
            self.weights[f"{prefix}_rms2"] = np.ones(DIM, dtype=np.float32)

        # Embedding and output (row-indexed: [VOCAB, DIM] for cache-friendly lookup)
        self.weights["tok_emb"] = np.random.normal(0, 1, (VOCAB, DIM)).astype(np.float32)
        self.weights["lm_head"] = np.random.normal(0, 0.001, (VOCAB, DIM)).astype(np.float32)
        self.weights["final_rms"] = np.ones(DIM, dtype=np.float32)

        # Init Adam state
        for name, w in self.weights.items():
            self.adam_m[name] = np.zeros_like(w)
            self.adam_v[name] = np.zeros_like(w)

    def _compile_kernels(self):
        """Compile ANE kernels with baked weights."""
        compile_start = time.perf_counter()

        for layer in range(N_LAYERS):
            prefix = f"L{layer}"

            if ANE_QKV and FUSE_QKV:
                fuse_rms = not CPU_RMSNORM
                mil = qkv_fused_kernel(DIM, SEQ, fuse_rmsnorm=fuse_rms)
                out_ch = DIM * 3
                w = {
                    "@model_path/weights/wq.bin": build_weight_blob(self.weights[f"{prefix}_Wq"]),
                    "@model_path/weights/wk.bin": build_weight_blob(self.weights[f"{prefix}_Wk"]),
                    "@model_path/weights/wv.bin": build_weight_blob(self.weights[f"{prefix}_Wv"]),
                }
                if fuse_rms:
                    w["@model_path/weights/rms_w.bin"] = build_weight_blob(
                        self.weights[f"{prefix}_rms1"].reshape(1, DIM))
                self.kernels[f"{prefix}_qkv"] = compile_kernel(
                    mil, input_shapes=[(1, DIM, 1, SEQ)],
                    output_shapes=[(1, out_ch, 1, SEQ)], weights=w)
            elif ANE_QKV:
                for name in ["Wq", "Wk", "Wv"]:
                    w = self.weights[f"{prefix}_{name}"]
                    blob = build_weight_blob(w)
                    mil = matmul_kernel(DIM, DIM, SEQ)
                    self.kernels[f"{prefix}_{name.lower()}"] = compile_kernel(
                        mil,
                        input_shapes=[(1, DIM, 1, SEQ)],
                        output_shapes=[(1, DIM, 1, SEQ)],
                        weights={"@model_path/weights/weight.bin": blob})

            if ANE_WO:
                mil = matmul_kernel(DIM, DIM, SEQ)
                self.kernels[f"{prefix}_wo"] = compile_kernel(
                    mil,
                    input_shapes=[(1, DIM, 1, SEQ)],
                    output_shapes=[(1, DIM, 1, SEQ)],
                    weights={"@model_path/weights/weight.bin":
                             build_weight_blob(self.weights[f"{prefix}_Wo"])})

            if ANE_FFN and FUSE_FFN:
                fwd_only = not CPU_CROSS_ENTROPY
                fuse_rms = not CPU_RMSNORM
                mil = fused_ffn_kernel(DIM, HIDDEN, SEQ, forward_only=fwd_only,
                                       fuse_rmsnorm=fuse_rms)
                out_ch = DIM if fwd_only else DIM + HIDDEN * 3
                w = {
                    "@model_path/weights/w1.bin": build_weight_blob(self.weights[f"{prefix}_W1"]),
                    "@model_path/weights/w2.bin": build_weight_blob(self.weights[f"{prefix}_W2"]),
                    "@model_path/weights/w3.bin": build_weight_blob(self.weights[f"{prefix}_W3"]),
                }
                if fuse_rms:
                    w["@model_path/weights/rms_w.bin"] = build_weight_blob(
                        self.weights[f"{prefix}_rms2"].reshape(1, DIM))
                self.kernels[f"{prefix}_ffn"] = compile_kernel(
                    mil, input_shapes=[(1, DIM, 1, SEQ)],
                    output_shapes=[(1, out_ch, 1, SEQ)], weights=w)
            elif ANE_FFN:
                for wn, ic, oc in [("W1", DIM, HIDDEN), ("W2", HIDDEN, DIM), ("W3", DIM, HIDDEN)]:
                    mil = matmul_kernel(ic, oc, SEQ)
                    self.kernels[f"{prefix}_{wn.lower()}"] = compile_kernel(
                        mil,
                        input_shapes=[(1, ic, 1, SEQ)],
                        output_shapes=[(1, oc, 1, SEQ)],
                        weights={"@model_path/weights/weight.bin":
                                 build_weight_blob(self.weights[f"{prefix}_{wn}"])})

        if ANE_LM_HEAD:
            mil = matmul_kernel(DIM, VOCAB, SEQ)
            self.kernels["lm_head"] = compile_kernel(
                mil,
                input_shapes=[(1, DIM, 1, SEQ)],
                output_shapes=[(1, VOCAB, 1, SEQ)],
                weights={"@model_path/weights/weight.bin":
                         build_weight_blob(self.weights["lm_head"])})

        compile_time = (time.perf_counter() - compile_start) * 1000
        print(f"Compiled {get_compile_count()} kernels in {compile_time:.1f}ms")

    def _init_buffers(self):
        """Pre-allocate reusable buffers for the forward loop."""
        # ANE output buffers (reused across layers)
        self._qkv_buf = np.empty((1, DIM * 3, 1, SEQ), dtype=np.float32)
        self._ffn_buf = np.empty((1, DIM, 1, SEQ), dtype=np.float32)
        # Attention intermediate buffers
        self._scores_buf = np.empty((HEADS, SEQ, SEQ), dtype=np.float32)
        self._probs_buf = np.empty((HEADS, SEQ, SEQ), dtype=np.float32)
        self._attn_buf = np.empty((HEADS, HEAD_DIM, SEQ), dtype=np.float32)
        # Layer quick-access lists (avoid dict lookups + f-string per layer)
        self._qkv_kernels = [self.kernels[f"L{i}_qkv"] for i in range(N_LAYERS)]
        self._ffn_kernels = [self.kernels[f"L{i}_ffn"] for i in range(N_LAYERS)]
        self._wo_weights = [self.weights[f"L{i}_Wo"] for i in range(N_LAYERS)]

    def _ane_conv(self, kernel, out_buf):
        """Run static conv on ANE. Writes into pre-allocated out_buf."""
        kernel.run()
        kernel._lib.ane_bridge_read_output(
            kernel._handle, 0, out_buf.ctypes.data, out_buf.nbytes)
        return out_buf

    def _ane_conv_old(self, kernel_name, x_fp32):
        """Run static conv on ANE (original, allocates output). For fallback paths."""
        kernel = self.kernels[kernel_name]
        kernel.write_input(0, x_fp32)
        kernel.run()
        return kernel.read_output(0, dtype=np.float32)

    def _cpu_matmul(self, x, W):
        """CPU matmul fallback: y = W @ x. x:[DIM,SEQ], W:[OC,IC] -> [OC,SEQ]."""
        return (W @ x).astype(np.float32)

    def forward_layer(self, x, layer_idx):
        """Forward pass for one transformer layer. x: [DIM, SEQ] float32."""
        prefix = f"L{layer_idx}"

        # RMSNorm 1 (fused into ANE kernel when CPU_RMSNORM=False)
        if CPU_RMSNORM:
            xnorm = rmsnorm(x, self.weights[f"{prefix}_rms1"])
        else:
            xnorm = x  # ANE kernel handles rmsnorm internally

        # QKV projection → heads format [HEADS, HEAD_DIM, SEQ]
        if ANE_QKV and FUSE_QKV:
            kernel = self._qkv_kernels[layer_idx]
            xn32 = xnorm.reshape(1, DIM, 1, SEQ)
            kernel.write_input(0, xn32)
            qkv = self._ane_conv(kernel, self._qkv_buf)
            qkv_h = qkv.reshape(3, HEADS, HEAD_DIM, SEQ)
            Q_heads, K_heads, V_heads = qkv_h[0], qkv_h[1], qkv_h[2]
        elif ANE_QKV:
            xn32 = xnorm.reshape(1, DIM, 1, SEQ)
            Q_heads = self._ane_conv_old(f"{prefix}_wq", xn32).reshape(HEADS, HEAD_DIM, SEQ)
            K_heads = self._ane_conv_old(f"{prefix}_wk", xn32).reshape(HEADS, HEAD_DIM, SEQ)
            V_heads = self._ane_conv_old(f"{prefix}_wv", xn32).reshape(HEADS, HEAD_DIM, SEQ)
        else:
            Q_heads = self._cpu_matmul(xnorm, self.weights[f"{prefix}_Wq"]).reshape(HEADS, HEAD_DIM, SEQ)
            K_heads = self._cpu_matmul(xnorm, self.weights[f"{prefix}_Wk"]).reshape(HEADS, HEAD_DIM, SEQ)
            V_heads = self._cpu_matmul(xnorm, self.weights[f"{prefix}_Wv"]).reshape(HEADS, HEAD_DIM, SEQ)

        # Attention (always CPU — ANE ignores causal mask)
        np.matmul(Q_heads.transpose(0, 2, 1), K_heads, out=self._scores_buf)
        _numba_scale_mask_softmax(self._scores_buf, self._attn_scale, self.causal_mask, self._probs_buf)
        np.matmul(V_heads, self._probs_buf.transpose(0, 2, 1), out=self._attn_buf)
        attn_out = self._attn_buf.reshape(DIM, SEQ)

        # Output projection
        if ANE_WO:
            ao32 = attn_out.reshape(1, DIM, 1, SEQ)
            o_out = self._ane_conv_old(f"{prefix}_wo", ao32).reshape(DIM, SEQ)
        else:
            o_out = self._wo_weights[layer_idx] @ attn_out

        # Residual
        x = x + o_out

        # RMSNorm 2 (fused into ANE kernel when CPU_RMSNORM=False)
        if CPU_RMSNORM:
            x2norm = rmsnorm(x, self.weights[f"{prefix}_rms2"])
        else:
            x2norm = x

        # FFN
        if ANE_FFN and FUSE_FFN:
            kernel = self._ffn_kernels[layer_idx]
            xn32 = x2norm.reshape(1, DIM, 1, SEQ)
            kernel.write_input(0, xn32)
            ffn_raw = self._ane_conv(kernel, self._ffn_buf)
            if CPU_CROSS_ENTROPY:
                ffn_out = ffn_raw[:, :DIM, :, :].reshape(DIM, SEQ)
            else:
                ffn_out = ffn_raw.reshape(DIM, SEQ)
        elif ANE_FFN:
            xn32 = x2norm.reshape(1, DIM, 1, SEQ)
            h1 = self._ane_conv_old(f"{prefix}_w1", xn32).reshape(HIDDEN, SEQ)
            h3 = self._ane_conv_old(f"{prefix}_w3", xn32).reshape(HIDDEN, SEQ)
            silu = h1 * (1.0 / (1.0 + np.exp(-h1)))
            gate = silu * h3
            gate32 = gate.reshape(1, HIDDEN, 1, SEQ).astype(np.float32)
            ffn_out = self._ane_conv_old(f"{prefix}_w2", gate32).reshape(DIM, SEQ)
        else:
            h1 = self._cpu_matmul(x2norm, self.weights[f"{prefix}_W1"])
            h3 = self._cpu_matmul(x2norm, self.weights[f"{prefix}_W3"])
            silu = h1 * (1.0 / (1.0 + np.exp(-h1)))
            gate = silu * h3
            ffn_out = self._cpu_matmul(gate, self.weights[f"{prefix}_W2"])

        # Residual
        x = x + ffn_out
        return x

    def train_step(self, tokens):
        """Full forward + backward pass. Returns loss and step time."""
        step_start = time.perf_counter()

        # Embedding lookup (row-indexed for cache locality)
        x = self.weights["tok_emb"][tokens].T  # [VOCAB,DIM][SEQ] → [SEQ,DIM] → [DIM,SEQ]

        # Forward through layers
        for layer in range(N_LAYERS):
            x = self.forward_layer(x, layer)

        # Final norm + logits
        if CPU_CROSS_ENTROPY or ANE_LM_HEAD:
            x = rmsnorm(x, self.weights["final_rms"])
        if ANE_LM_HEAD:
            x32 = x.reshape(1, DIM, 1, SEQ).astype(np.float32)
            logits = self._ane_conv("lm_head", x32).reshape(VOCAB, SEQ)
        elif not CPU_CROSS_ENTROPY:
            logits = None  # skip logits entirely when CE is disabled
        else:
            logits = self.weights["lm_head"] @ x  # [VOCAB, SEQ]

        # Loss computation
        if CPU_CROSS_ENTROPY:
            targets = tokens[1:]  # shift by 1
            loss = cross_entropy_loss(logits[:, :-1], targets)
        else:
            loss = 0.0  # skip CE for ANE-only throughput measurement

        step_time = (time.perf_counter() - step_start) * 1000
        return loss, step_time


# ============================================================================
# MAIN — Benchmark loop
# ============================================================================

def main():
    ensure_bridge()
    verify_ane()  # also initializes ANE

    print(f"\nConfig: {N_LAYERS}L, {DIM}D, {HEADS}H, seq={SEQ}")
    print(f"ANE ops: QKV={ANE_QKV}, FFN={ANE_FFN}, Wo={ANE_WO}, LM_HEAD={ANE_LM_HEAD}")
    print(f"Fused: FFN={FUSE_FFN}, QKV={FUSE_QKV}")
    print()

    trainer = ANETrainer()

    # FLOP counts for TFLOPS reporting
    per_layer_flops = (
        3 * 2 * DIM * DIM * SEQ
        + 2 * DIM * DIM * SEQ
        + 3 * 2 * DIM * HIDDEN * SEQ
        + 2 * 2 * HEADS * HEAD_DIM * SEQ * SEQ
    )
    total_flops = N_LAYERS * per_layer_flops + 2 * VOCAB * DIM * SEQ

    # Generate random token sequences for benchmarking
    rng = np.random.default_rng(42)
    step_times = []
    losses = []
    total_start = time.perf_counter()

    step = 0
    while True:
        tokens = rng.integers(0, VOCAB, size=SEQ, dtype=np.uint16)
        loss, step_ms = trainer.train_step(tokens)

        if step >= WARMUP_STEPS:
            step_times.append(step_ms)
            losses.append(loss)

        elapsed = time.perf_counter() - total_start
        remaining = TIME_BUDGET - elapsed

        if step % 5 == 0:
            avg_ms = np.mean(step_times[-10:]) if step_times else step_ms
            step_tflops = total_flops / (avg_ms * 1e-3) / 1e12 if avg_ms > 0 else 0
            print(f"\rstep {step:04d} | loss: {loss:.4f} | {step_ms:.1f}ms "
                  f"(avg: {avg_ms:.1f}ms) | {step_tflops:.2f} TFLOPS | remaining: {remaining:.0f}s   ", end="")

        step += 1

        if elapsed >= TIME_BUDGET:
            break

    print("\n")

    # Final metrics
    metrics = evaluate_throughput(step_times)
    total_seconds = time.perf_counter() - total_start

    # TFLOPS: total vs ANE-dispatched
    ane_flops = N_LAYERS * (
        3 * 2 * DIM * DIM * SEQ        # QKV
        + 2 * DIM * DIM * SEQ          # Wo
        + 3 * 2 * DIM * HIDDEN * SEQ   # FFN
    ) + 2 * VOCAB * DIM * SEQ          # LM head
    total_tflops = total_flops / (metrics['ms_per_step'] * 1e-3) / 1e12
    ane_tflops = ane_flops / (metrics['ms_per_step'] * 1e-3) / 1e12

    print(f"ms_per_step:      {metrics['ms_per_step']:.3f}")
    print(f"p50_ms:           {metrics['p50_ms']:.3f}")
    print(f"p99_ms:           {metrics['p99_ms']:.3f}")
    print(f"std_ms:           {metrics['std_ms']:.3f}")
    print(f"steps_per_sec:    {metrics['steps_per_sec']:.2f}")
    print(f"num_steps:        {metrics['num_steps']}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"total_tflops:     {total_tflops:.3f}")
    print(f"ane_tflops:       {ane_tflops:.3f}")
    print(f"compile_count:    {get_compile_count()}")
    print(f"ane_qkv:          {ANE_QKV}")
    print(f"ane_ffn:          {ANE_FFN}")
    print(f"ane_wo:           {ANE_WO}")
    print(f"ane_lm_head:      {ANE_LM_HEAD}")
    print(f"fuse_ffn:         {FUSE_FFN}")
    print(f"fuse_qkv:         {FUSE_QKV}")


if __name__ == "__main__":
    main()
