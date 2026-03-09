"""ANE compile + eval tests."""

import time
import numpy as np
from ane.bridge import init as ane_init, compile_kernel, build_weight_blob, build_multi_weight_blob
from ane.mil import matmul_kernel, fused_ffn_kernel, qkv_fused_kernel


def test_conv_correctness():
    """Test: Conv output matches CPU matmul."""
    ch, sp = 64, 32
    print("=== Test 1: Conv correctness (64x64, sp=32) ===")

    # Identity-like weight for easy verification
    w = np.eye(ch, dtype=np.float32)
    blob = build_weight_blob(w)
    mil = matmul_kernel(ch, ch, sp)

    kernel = compile_kernel(
        mil,
        input_shapes=[(1, ch, 1, sp)],
        output_shapes=[(1, ch, 1, sp)],
        weights={"@model_path/weights/weight.bin": blob})

    x = np.random.randn(1, ch, 1, sp).astype(np.float32)
    kernel.write_input(0, x)
    kernel.run()
    y = kernel.read_output(0, dtype=np.float32)

    # With identity weights, output should ≈ input (through fp16 roundtrip)
    err = np.abs(y - x).max()
    print(f"  Identity weight max error: {err:.6f}")
    ok = err < 0.01
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def test_full_size_conv():
    """Test: Full Stories110M dimension 768x768 conv with benchmark."""
    ch, sp = 768, 256
    print("\n=== Test 2: Full-size conv (768x768, sp=256) ===")

    w = np.random.randn(ch, ch).astype(np.float32) * 0.01
    blob = build_weight_blob(w)
    mil = matmul_kernel(ch, ch, sp)

    t0 = time.perf_counter()
    kernel = compile_kernel(
        mil,
        input_shapes=[(1, ch, 1, sp)],
        output_shapes=[(1, ch, 1, sp)],
        weights={"@model_path/weights/weight.bin": blob})
    compile_ms = (time.perf_counter() - t0) * 1000
    print(f"  Compile: {compile_ms:.1f}ms")

    x = np.random.randn(1, ch, 1, sp).astype(np.float32)
    kernel.write_input(0, x)

    # Warmup
    for _ in range(5):
        kernel.run()

    # Benchmark
    t0 = time.perf_counter()
    N = 100
    for _ in range(N):
        kernel.run()
    eval_ms = (time.perf_counter() - t0) / N * 1000

    y = kernel.read_output(0, dtype=np.float32)
    gflops = 2 * ch * ch * sp / 1e9
    tflops = gflops / eval_ms
    print(f"  Eval: {eval_ms:.3f}ms/run ({tflops:.2f} TFLOPS)")
    print(f"  Output range: [{y.min():.4f}, {y.max():.4f}]")
    print(f"  PASS")
    return True


def test_weight_reload():
    """Test: Weight reload without recompilation."""
    ch, sp = 64, 32
    print("\n=== Test 3: Weight reload (no recompile) ===")

    # Compile with identity weights
    w_a = np.eye(ch, dtype=np.float32)
    blob_a = build_weight_blob(w_a)
    mil = matmul_kernel(ch, ch, sp)

    kernel = compile_kernel(
        mil,
        input_shapes=[(1, ch, 1, sp)],
        output_shapes=[(1, ch, 1, sp)],
        weights={"@model_path/weights/weight.bin": blob_a})

    x = np.random.randn(1, ch, 1, sp).astype(np.float32)
    kernel.write_input(0, x)
    kernel.run()
    y_a = kernel.read_output(0, dtype=np.float32).copy()

    # Reload with 3x identity weights
    w_b = np.eye(ch, dtype=np.float32) * 3.0
    blob_b = build_weight_blob(w_b)

    t0 = time.perf_counter()
    ok = kernel.reload_weights({"@model_path/weights/weight.bin": blob_b})
    reload_ms = (time.perf_counter() - t0) * 1000
    print(f"  Reload time: {reload_ms:.2f}ms")

    if not ok:
        print(f"  FAIL: reload_weights returned false")
        return False

    kernel.write_input(0, x)
    kernel.run()
    y_b = kernel.read_output(0, dtype=np.float32)

    # y_b should be ~ 3x y_a
    ratio = np.abs(y_b / (y_a + 1e-10)).mean()
    err = np.abs(y_b - 3.0 * y_a).max()
    print(f"  Mean ratio B/A: {ratio:.3f} (expected ~3.0)")
    print(f"  Max error vs 3x: {err:.6f}")

    passed = abs(ratio - 3.0) < 0.5 and err < 1.0
    print(f"  {'PASS' if passed else 'FAIL'}")
    return passed


def test_fused_ffn():
    """Test: Fused FFN kernel compiles and runs."""
    dim, hidden, seq = 64, 128, 16
    print(f"\n=== Test 4: Fused FFN ({dim}d, {hidden}h, seq={seq}) ===")

    w1 = np.random.randn(hidden, dim).astype(np.float32) * 0.01
    w2 = np.random.randn(dim, hidden).astype(np.float32) * 0.01
    w3 = np.random.randn(hidden, dim).astype(np.float32) * 0.01
    out_ch = dim + hidden * 3
    mil = fused_ffn_kernel(dim, hidden, seq)

    kernel = compile_kernel(
        mil,
        input_shapes=[(1, dim, 1, seq)],
        output_shapes=[(1, out_ch, 1, seq)],
        weights={
            "@model_path/weights/w1.bin": build_weight_blob(w1),
            "@model_path/weights/w2.bin": build_weight_blob(w2),
            "@model_path/weights/w3.bin": build_weight_blob(w3),
        })

    x = np.random.randn(1, dim, 1, seq).astype(np.float32)
    kernel.write_input(0, x)
    kernel.run()
    y = kernel.read_output(0, dtype=np.float32)
    print(f"  Output shape: {y.shape}, range: [{y.min():.4f}, {y.max():.4f}]")
    print(f"  PASS")
    return True


def test_qkv_fused():
    """Test: Fused QKV kernel with packed multi-chunk blob."""
    dim, seq = 64, 32
    print(f"\n=== Test 5: Fused QKV ({dim}d, seq={seq}) ===")

    wq = np.eye(dim, dtype=np.float32)  # identity for verification
    wk = np.eye(dim, dtype=np.float32) * 2.0
    wv = np.eye(dim, dtype=np.float32) * 3.0

    mil = qkv_fused_kernel(dim, seq)

    out_ch = dim * 3
    try:
        kernel = compile_kernel(
            mil,
            input_shapes=[(1, dim, 1, seq)],
            output_shapes=[(1, out_ch, 1, seq)],
            weights={
                "@model_path/weights/wq.bin": build_weight_blob(wq),
                "@model_path/weights/wk.bin": build_weight_blob(wk),
                "@model_path/weights/wv.bin": build_weight_blob(wv),
            })
        print(f"  Compiled OK")

        x = np.random.randn(1, dim, 1, seq).astype(np.float32)
        kernel.write_input(0, x)
        kernel.run()
        y = kernel.read_output(0, dtype=np.float32)

        # Split Q, K, V from concatenated output
        q = y[:, :dim, :, :]
        k = y[:, dim:2*dim, :, :]
        v = y[:, 2*dim:, :, :]

        # With identity weights: q≈x, k≈2x, v≈3x
        eq = np.abs(q - x).max()
        ek = np.abs(k - 2.0 * x).max()
        ev = np.abs(v - 3.0 * x).max()
        print(f"  Q error (1x): {eq:.6f}")
        print(f"  K error (2x): {ek:.6f}")
        print(f"  V error (3x): {ev:.6f}")
        passed = eq < 0.01 and ek < 0.05 and ev < 0.05
        print(f"  {'PASS' if passed else 'FAIL'}")
        return passed
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def test_full_size_ffn():
    """Test: Full Stories110M FFN dimensions."""
    dim, hidden, seq = 768, 2048, 256
    print(f"\n=== Test 5: Full-size FFN ({dim}d, {hidden}h, seq={seq}) ===")

    w1 = np.random.randn(hidden, dim).astype(np.float32) * 0.01
    w2 = np.random.randn(dim, hidden).astype(np.float32) * 0.01
    w3 = np.random.randn(hidden, dim).astype(np.float32) * 0.01
    out_ch = dim + hidden * 3
    mil = fused_ffn_kernel(dim, hidden, seq)

    t0 = time.perf_counter()
    kernel = compile_kernel(
        mil,
        input_shapes=[(1, dim, 1, seq)],
        output_shapes=[(1, out_ch, 1, seq)],
        weights={
            "@model_path/weights/w1.bin": build_weight_blob(w1),
            "@model_path/weights/w2.bin": build_weight_blob(w2),
            "@model_path/weights/w3.bin": build_weight_blob(w3),
        })
    compile_ms = (time.perf_counter() - t0) * 1000
    print(f"  Compile: {compile_ms:.1f}ms")

    x = np.random.randn(1, dim, 1, seq).astype(np.float32)
    kernel.write_input(0, x)

    # Warmup + benchmark
    for _ in range(3):
        kernel.run()
    t0 = time.perf_counter()
    N = 50
    for _ in range(N):
        kernel.run()
    eval_ms = (time.perf_counter() - t0) / N * 1000

    y = kernel.read_output(0, dtype=np.float32)
    print(f"  Eval: {eval_ms:.3f}ms/run")
    print(f"  Output shape: {y.shape}")
    print(f"  PASS")
    return True


if __name__ == "__main__":
    ane_init()
    print("ANE initialized.\n")

    results = {
        "Conv correctness": test_conv_correctness(),
        "Full-size conv (768x768)": test_full_size_conv(),
        "Weight reload": test_weight_reload(),
        "Fused FFN (small)": test_fused_ffn(),
        "Fused QKV": test_qkv_fused(),
        "Full-size FFN (768x2048)": test_full_size_ffn(),
    }

    print("\n" + "=" * 50)
    for name, passed in results.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")
    all_pass = all(results.values())
    print(f"\n{'All tests passed!' if all_pass else 'Some tests FAILED.'}")
