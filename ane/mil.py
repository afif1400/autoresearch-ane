"""MIL (Model Intermediate Language) code generation for ANE kernels.

Generates MIL program text that can be compiled to ANE via the bridge.
ANE expects tensors in [1, C, 1, S] channel-first layout.
I/O is fp32 with internal fp16 casts (ANE requires this pattern).
"""

MIL_HEADER = (
    'program(1.3)\n'
    '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
    '{"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, '
    '{"coremltools-version", "9.0"}})]\n{\n'
)

# Conv parameter boilerplate — must be declared as named consts
_CONV_PARAMS = (
    '        string c_pad_type = const()[name = string("c_pad_type"), val = string("valid")];\n'
    '        tensor<int32, [2]> c_strides = const()[name = string("c_strides"), val = tensor<int32, [2]>([1, 1])];\n'
    '        tensor<int32, [4]> c_pad = const()[name = string("c_pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
    '        tensor<int32, [2]> c_dilations = const()[name = string("c_dilations"), val = tensor<int32, [2]>([1, 1])];\n'
    '        int32 c_groups = const()[name = string("c_groups"), val = int32(1)];\n'
)

_CAST_TO_FP16 = '        string to_fp16 = const()[name = string("to_fp16"), val = string("fp16")];\n'
_CAST_TO_FP32 = '        string to_fp32 = const()[name = string("to_fp32"), val = string("fp32")];\n'


def _rmsnorm_ops(dim: int, seq: int, x_name: str, w_path: str, out_name: str) -> str:
    """Generate MIL ops for RMSNorm: x / sqrt(mean(x²) + eps) * w.
    Input x_name must be fp16 [1, DIM, 1, SEQ]. Output out_name is same shape."""
    return (
        f'        tensor<fp16, [1, {dim}, 1, {seq}]> {out_name}_sq = mul(x = {x_name}, y = {x_name})'
        f'[name = string("{out_name}_sq")];\n'
        f'        tensor<int32, [1]> {out_name}_ax = const()[name = string("{out_name}_ax"), val = tensor<int32, [1]>([1])];\n'
        f'        bool {out_name}_kd = const()[name = string("{out_name}_kd"), val = bool(true)];\n'
        f'        tensor<fp16, [1, 1, 1, {seq}]> {out_name}_mean = reduce_mean(axes = {out_name}_ax, '
        f'keep_dims = {out_name}_kd, x = {out_name}_sq)[name = string("{out_name}_mean")];\n'
        f'        tensor<fp16, []> {out_name}_eps = const()[name = string("{out_name}_eps"), val = tensor<fp16, []>(0.001)];\n'
        f'        tensor<fp16, [1, 1, 1, {seq}]> {out_name}_me = add(x = {out_name}_mean, y = {out_name}_eps)'
        f'[name = string("{out_name}_me")];\n'
        f'        tensor<fp16, []> {out_name}_nh = const()[name = string("{out_name}_nh"), val = tensor<fp16, []>(-0.5)];\n'
        f'        tensor<fp16, [1, 1, 1, {seq}]> {out_name}_ir = pow(x = {out_name}_me, y = {out_name}_nh)'
        f'[name = string("{out_name}_ir")];\n'
        f'        tensor<fp16, [1, {dim}, 1, {seq}]> {out_name}_n = mul(x = {x_name}, y = {out_name}_ir)'
        f'[name = string("{out_name}_n")];\n'
        f'        tensor<fp16, [1, {dim}, 1, 1]> {out_name}_w = const()[name = string("{out_name}_w"), '
        f'val = tensor<fp16, [1, {dim}, 1, 1]>'
        f'(BLOBFILE(path = string("{w_path}"), offset = uint64(64)))];\n'
        f'        tensor<fp16, [1, {dim}, 1, {seq}]> {out_name} = mul(x = {out_name}_n, y = {out_name}_w)'
        f'[name = string("{out_name}")];\n'
    )


def _conv_call(out_type: str, out_name: str, w_name: str, x_name: str) -> str:
    """Generate a conv op call using named const params."""
    return (
        f'        {out_type} {out_name} = conv(dilations = c_dilations, groups = c_groups, '
        f'pad = c_pad, pad_type = c_pad_type, strides = c_strides, '
        f'weight = {w_name}, x = {x_name})[name = string("{out_name}")];\n'
    )


def matmul_kernel(ic: int, oc: int, seq: int) -> str:
    """Generate MIL for a matmul via 1x1 conv: y = W @ x.

    Input:  fp32 [1, IC, 1, SEQ]
    Weight: fp16 [OC, IC, 1, 1] baked as BLOBFILE
    Output: fp32 [1, OC, 1, SEQ]
    """
    return (
        f'{MIL_HEADER}'
        f'    func main<ios18>(tensor<fp32, [1, {ic}, 1, {seq}]> x) {{\n'
        f'{_CONV_PARAMS}'
        f'{_CAST_TO_FP16}'
        f'        tensor<fp16, [1, {ic}, 1, {seq}]> x16 = cast(dtype = to_fp16, x = x)'
        f'[name = string("cast_in")];\n'
        f'        tensor<fp16, [{oc}, {ic}, 1, 1]> W = const()[name = string("W"), '
        f'val = tensor<fp16, [{oc}, {ic}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)))];\n'
        f'{_conv_call(f"tensor<fp16, [1, {oc}, 1, {seq}]>", "y16", "W", "x16")}'
        f'{_CAST_TO_FP32}'
        f'        tensor<fp32, [1, {oc}, 1, {seq}]> y = cast(dtype = to_fp32, x = y16)'
        f'[name = string("cast_out")];\n'
        f'    }} -> (y);\n'
        f'}}\n'
    )


def qkv_fused_kernel(dim: int, seq: int, fuse_rmsnorm: bool = False) -> str:
    """Generate MIL for fused QKV: 3 parallel convs from same input.

    Input:  fp32 [1, DIM, 1, SEQ]
    Weights: Separate files for Wq, Wk, Wv each [DIM, DIM, 1, 1]
             If fuse_rmsnorm: also rms_w.bin [1, DIM, 1, 1]
    Output: fp32 [1, 3*DIM, 1, SEQ] (Q, K, V concatenated on channel dim)
    """
    out_ch = dim * 3
    conv_input = "xrms" if fuse_rmsnorm else "x16"
    rmsnorm_mil = _rmsnorm_ops(dim, seq, "x16", "@model_path/weights/rms_w.bin", "xrms") if fuse_rmsnorm else ""
    return (
        f'{MIL_HEADER}'
        f'    func main<ios18>(tensor<fp32, [1, {dim}, 1, {seq}]> x) {{\n'
        f'{_CONV_PARAMS}'
        f'{_CAST_TO_FP16}'
        f'        tensor<fp16, [1, {dim}, 1, {seq}]> x16 = cast(dtype = to_fp16, x = x)'
        f'[name = string("cast_in")];\n'
        f'{rmsnorm_mil}'
        f'        tensor<fp16, [{dim}, {dim}, 1, 1]> Wq = const()[name = string("Wq"), '
        f'val = tensor<fp16, [{dim}, {dim}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/wq.bin"), offset = uint64(64)))];\n'
        f'        tensor<fp16, [{dim}, {dim}, 1, 1]> Wk = const()[name = string("Wk"), '
        f'val = tensor<fp16, [{dim}, {dim}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/wk.bin"), offset = uint64(64)))];\n'
        f'        tensor<fp16, [{dim}, {dim}, 1, 1]> Wv = const()[name = string("Wv"), '
        f'val = tensor<fp16, [{dim}, {dim}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/wv.bin"), offset = uint64(64)))];\n'
        f'{_conv_call(f"tensor<fp16, [1, {dim}, 1, {seq}]>", "q16", "Wq", conv_input)}'
        f'{_conv_call(f"tensor<fp16, [1, {dim}, 1, {seq}]>", "k16", "Wk", conv_input)}'
        f'{_conv_call(f"tensor<fp16, [1, {dim}, 1, {seq}]>", "v16", "Wv", conv_input)}'
        # Concat Q, K, V on channel dim
        f'        int32 ax = const()[name = string("ax"), val = int32(1)];\n'
        f'        bool il = const()[name = string("il"), val = bool(false)];\n'
        f'        tensor<fp16, [1, {out_ch}, 1, {seq}]> qkv16 = concat(axis = ax, '
        f'interleave = il, values = (q16, k16, v16))[name = string("qkv16")];\n'
        f'{_CAST_TO_FP32}'
        f'        tensor<fp32, [1, {out_ch}, 1, {seq}]> y = cast(dtype = to_fp32, x = qkv16)'
        f'[name = string("cast_out")];\n'
        f'    }} -> (y);\n'
        f'}}\n'
    )


def conv_chain_kernel(channels: int, spatial: int, depth: int) -> str:
    """Generate MIL for a chain of N conv layers (for peak throughput benchmark).

    Each layer: y = conv(W, x) where W is identity-like.
    Input/Output: fp32 [1, C, 1, S]
    """
    lines = [MIL_HEADER]
    lines.append(
        f'    func main<ios18>(tensor<fp32, [1, {channels}, 1, {spatial}]> x0) {{\n')
    lines.append(_CONV_PARAMS)
    lines.append(_CAST_TO_FP16)
    lines.append(
        f'        tensor<fp16, [1, {channels}, 1, {spatial}]> x0_16 = cast(dtype = to_fp16, x = x0)'
        f'[name = string("cast_in")];\n')

    prev = "x0_16"
    for i in range(depth):
        w_name = f"W{i}"
        out_name = f"x{i+1}"
        lines.append(
            f'        tensor<fp16, [{channels}, {channels}, 1, 1]> {w_name} = const()'
            f'[name = string("{w_name}"), val = tensor<fp16, [{channels}, {channels}, 1, 1]>'
            f'(BLOBFILE(path = string("@model_path/weights/{w_name}.bin"), '
            f'offset = uint64(64)))];\n'
        )
        lines.append(_conv_call(
            f'tensor<fp16, [1, {channels}, 1, {spatial}]>', out_name, w_name, prev))
        prev = out_name

    lines.append(_CAST_TO_FP32)
    lines.append(
        f'        tensor<fp32, [1, {channels}, 1, {spatial}]> out = cast(dtype = to_fp32, x = {prev})'
        f'[name = string("cast_out")];\n')
    lines.append(f'    }} -> (out);\n')
    lines.append('}\n')
    return ''.join(lines)


def fused_ffn_kernel(dim: int, hidden: int, seq: int, forward_only: bool = False,
                     fuse_rmsnorm: bool = False) -> str:
    """Generate MIL for fused FFN: SiLU(W1@x) * (W3@x), then W2@result.

    Input:  fp32 [1, DIM, 1, SEQ]
    Weights: W1[HIDDEN,DIM], W3[HIDDEN,DIM], W2[DIM,HIDDEN] as BLOBFILE
             If fuse_rmsnorm: also rms_w.bin [1, DIM, 1, 1]
    Output: forward_only=True:  fp32 [1, DIM, 1, SEQ] (just ffn_out)
            forward_only=False: fp32 [1, DIM+3*HIDDEN, 1, SEQ] (ffn_out + intermediates)
    """
    conv_input = "xrms" if fuse_rmsnorm else "x16"
    rmsnorm_mil = _rmsnorm_ops(dim, seq, "x16", "@model_path/weights/rms_w.bin", "xrms") if fuse_rmsnorm else ""
    core = (
        f'{MIL_HEADER}'
        f'    func main<ios18>(tensor<fp32, [1, {dim}, 1, {seq}]> x) {{\n'
        f'{_CONV_PARAMS}'
        f'{_CAST_TO_FP16}'
        f'        tensor<fp16, [1, {dim}, 1, {seq}]> x16 = cast(dtype = to_fp16, x = x)'
        f'[name = string("cast_in")];\n'
        f'{rmsnorm_mil}'
        # W1 conv: [HIDDEN, DIM, 1, 1]
        f'        tensor<fp16, [{hidden}, {dim}, 1, 1]> W1 = const()[name = string("W1"), '
        f'val = tensor<fp16, [{hidden}, {dim}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/w1.bin"), offset = uint64(64)))];\n'
        f'{_conv_call(f"tensor<fp16, [1, {hidden}, 1, {seq}]>", "h1", "W1", conv_input)}'
        # W3 conv: [HIDDEN, DIM, 1, 1]
        f'        tensor<fp16, [{hidden}, {dim}, 1, 1]> W3 = const()[name = string("W3"), '
        f'val = tensor<fp16, [{hidden}, {dim}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/w3.bin"), offset = uint64(64)))];\n'
        f'{_conv_call(f"tensor<fp16, [1, {hidden}, 1, {seq}]>", "h3", "W3", conv_input)}'
        # SiLU(h1) = h1 * sigmoid(h1)
        f'        tensor<fp16, [1, {hidden}, 1, {seq}]> sig = sigmoid(x = h1)'
        f'[name = string("sig")];\n'
        f'        tensor<fp16, [1, {hidden}, 1, {seq}]> silu = mul(x = h1, y = sig)'
        f'[name = string("silu")];\n'
        # silu * h3
        f'        tensor<fp16, [1, {hidden}, 1, {seq}]> gate = mul(x = silu, y = h3)'
        f'[name = string("gate")];\n'
        # W2 conv: [DIM, HIDDEN, 1, 1]
        f'        tensor<fp16, [{dim}, {hidden}, 1, 1]> W2 = const()[name = string("W2"), '
        f'val = tensor<fp16, [{dim}, {hidden}, 1, 1]>'
        f'(BLOBFILE(path = string("@model_path/weights/w2.bin"), offset = uint64(64)))];\n'
        f'{_conv_call(f"tensor<fp16, [1, {dim}, 1, {seq}]>", "ffn16", "W2", "gate")}'
    )

    if forward_only:
        return (
            f'{core}'
            f'{_CAST_TO_FP32}'
            f'        tensor<fp32, [1, {dim}, 1, {seq}]> y = cast(dtype = to_fp32, x = ffn16)'
            f'[name = string("cast_out")];\n'
            f'    }} -> (y);\n'
            f'}}\n'
        )
    else:
        out_ch = dim + hidden + hidden + hidden
        return (
            f'{core}'
            # Concat outputs for backward pass: [ffn_out, h1, h3, silu]
            f'        int32 ax = const()[name = string("ax"), val = int32(1)];\n'
            f'        bool il = const()[name = string("il"), val = bool(false)];\n'
            f'        tensor<fp16, [1, {out_ch}, 1, {seq}]> out16 = concat(axis = ax, '
            f'interleave = il, values = (ffn16, h1, h3, silu))[name = string("out16")];\n'
            f'{_CAST_TO_FP32}'
            f'        tensor<fp32, [1, {out_ch}, 1, {seq}]> y = cast(dtype = to_fp32, x = out16)'
            f'[name = string("cast_out")];\n'
            f'    }} -> (y);\n'
            f'}}\n'
        )
