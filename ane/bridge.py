"""Python ctypes wrapper around libane_bridge.dylib for ANE access."""

import ctypes
import numpy as np
from pathlib import Path

# Bridge library location (relative to this file)
_BRIDGE_DIR = Path(__file__).parent.parent / "bridge"
_LIB_PATH = _BRIDGE_DIR / "libane_bridge.dylib"

# Lazy-loaded library handle
_lib = None


def _load_lib():
    global _lib
    if _lib is not None:
        return _lib

    if not _LIB_PATH.exists():
        raise FileNotFoundError(
            f"Bridge not compiled. Run: cd {_BRIDGE_DIR} && make"
        )

    _lib = ctypes.CDLL(str(_LIB_PATH))

    # ane_bridge_init() -> int
    _lib.ane_bridge_init.restype = ctypes.c_int
    _lib.ane_bridge_init.argtypes = []

    # ane_bridge_compile(...) -> ANEKernelHandle*
    _lib.ane_bridge_compile.restype = ctypes.c_void_p
    _lib.ane_bridge_compile.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,  # mil_text, mil_len
        ctypes.c_void_p, ctypes.c_size_t,  # weight_data, weight_len
        ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),  # n_inputs, input_sizes
        ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),  # n_outputs, output_sizes
    ]

    # ane_bridge_compile_multi_weights(...) -> ANEKernelHandle*
    _lib.ane_bridge_compile_multi_weights.restype = ctypes.c_void_p
    _lib.ane_bridge_compile_multi_weights.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,  # mil_text, mil_len
        ctypes.POINTER(ctypes.c_char_p),  # weight_names
        ctypes.POINTER(ctypes.c_void_p),  # weight_datas
        ctypes.POINTER(ctypes.c_size_t),  # weight_lens
        ctypes.c_int,  # n_weights
        ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),  # n_inputs, input_sizes
        ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),  # n_outputs, output_sizes
    ]

    # ane_bridge_eval(kernel) -> bool
    _lib.ane_bridge_eval.restype = ctypes.c_bool
    _lib.ane_bridge_eval.argtypes = [ctypes.c_void_p]

    # ane_bridge_write_input(kernel, idx, data, bytes)
    _lib.ane_bridge_write_input.restype = None
    _lib.ane_bridge_write_input.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
    ]

    # ane_bridge_read_output(kernel, idx, data, bytes)
    _lib.ane_bridge_read_output.restype = None
    _lib.ane_bridge_read_output.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
    ]

    # ane_bridge_free(kernel)
    _lib.ane_bridge_free.restype = None
    _lib.ane_bridge_free.argtypes = [ctypes.c_void_p]

    # ane_bridge_get_compile_count() -> int
    _lib.ane_bridge_get_compile_count.restype = ctypes.c_int
    _lib.ane_bridge_get_compile_count.argtypes = []

    # ane_bridge_reset_compile_count()
    _lib.ane_bridge_reset_compile_count.restype = None
    _lib.ane_bridge_reset_compile_count.argtypes = []

    # ane_bridge_build_weight_blob(src, rows, cols, out_len) -> uint8_t*
    _lib.ane_bridge_build_weight_blob.restype = ctypes.c_void_p
    _lib.ane_bridge_build_weight_blob.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)
    ]

    # ane_bridge_build_weight_blob_transposed(src, rows, cols, out_len) -> uint8_t*
    _lib.ane_bridge_build_weight_blob_transposed.restype = ctypes.c_void_p
    _lib.ane_bridge_build_weight_blob_transposed.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)
    ]

    # ane_bridge_reload_weights(kernel, names, datas, lens, n) -> bool
    _lib.ane_bridge_reload_weights.restype = ctypes.c_bool
    _lib.ane_bridge_reload_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
    ]

    return _lib


# Use libc free for blobs (bridge allocates with calloc)
_libc = ctypes.CDLL(None)
_libc.free.restype = None
_libc.free.argtypes = [ctypes.c_void_p]


def init():
    """Initialize the ANE runtime. Must be called before any other function."""
    lib = _load_lib()
    ret = lib.ane_bridge_init()
    if ret != 0:
        raise RuntimeError("Failed to initialize ANE runtime")


def get_compile_count():
    """Get the number of kernels compiled in this process."""
    return _load_lib().ane_bridge_get_compile_count()


def reset_compile_count():
    """Reset the compile count."""
    _load_lib().ane_bridge_reset_compile_count()


def build_weight_blob(weights: np.ndarray, transpose: bool = False) -> bytes:
    """Convert float32 numpy weights to ANE blob format (128-byte header + fp16).

    Args:
        weights: float32 array, shape (rows, cols)
        transpose: if True, transpose the weights before conversion
    Returns:
        bytes: ANE-format weight blob
    """
    lib = _load_lib()
    w = np.ascontiguousarray(weights, dtype=np.float32)
    rows, cols = w.shape
    out_len = ctypes.c_size_t()

    if transpose:
        ptr = lib.ane_bridge_build_weight_blob_transposed(
            w.ctypes.data, rows, cols, ctypes.byref(out_len))
    else:
        ptr = lib.ane_bridge_build_weight_blob(
            w.ctypes.data, rows, cols, ctypes.byref(out_len))

    if not ptr:
        raise RuntimeError("Failed to build weight blob")

    blob = ctypes.string_at(ptr, out_len.value)
    _libc.free(ptr)
    return blob


def build_multi_weight_blob(weight_list: list[np.ndarray]) -> bytes:
    """Build a multi-chunk weight blob for fused kernels (e.g. QKV).

    Each weight gets its own 64-byte chunk header + fp16 data.
    Layout: 64-byte global header + N * (64-byte chunk + fp16 data)

    Args:
        weight_list: list of float32 arrays, each (rows, cols)
    Returns:
        bytes: Single blob with all weights packed sequentially
    """
    chunks = []
    for w in weight_list:
        w = np.ascontiguousarray(w, dtype=np.float32)
        rows, cols = w.shape
        fp16_data = w.flatten().astype(np.float16).tobytes()
        wsize = len(fp16_data)

        # 64-byte chunk header
        chunk_header = bytearray(64)
        chunk_header[0:4] = b'\xEF\xBE\xAD\xDE'  # magic
        chunk_header[4] = 0x01  # version
        # data_size at offset 8 (uint32)
        chunk_header[8:12] = wsize.to_bytes(4, 'little')
        # data_offset will be set after we know absolute position
        chunks.append((chunk_header, fp16_data, wsize))

    # Global header (64 bytes)
    global_header = bytearray(64)
    global_header[0] = 0x01
    global_header[4] = 0x02

    # Compute absolute data offsets and assemble
    parts = [bytes(global_header)]
    offset = 64  # current position after global header
    for chunk_header, fp16_data, wsize in chunks:
        # data_offset = absolute position of fp16 data
        data_offset = offset + 64  # 64 = chunk header size
        chunk_header[16:20] = data_offset.to_bytes(4, 'little')
        parts.append(bytes(chunk_header))
        parts.append(fp16_data)
        offset += 64 + wsize

    return b''.join(parts)


class ANEKernel:
    """A compiled ANE kernel that can be evaluated."""

    def __init__(self, handle, input_shapes, output_shapes):
        self._handle = handle
        self._input_shapes = input_shapes
        self._output_shapes = output_shapes
        self._lib = _load_lib()

    def __del__(self):
        if self._handle and self._lib:
            self._lib.ane_bridge_free(self._handle)
            self._handle = None

    def write_input(self, idx: int, data: np.ndarray):
        """Write data to input tensor at index idx."""
        buf = np.ascontiguousarray(data)
        self._lib.ane_bridge_write_input(
            self._handle, idx, buf.ctypes.data, buf.nbytes)

    def read_output(self, idx: int, dtype=np.float16) -> np.ndarray:
        """Read output tensor at index idx."""
        shape = self._output_shapes[idx]
        out = np.empty(shape, dtype=dtype)
        self._lib.ane_bridge_read_output(
            self._handle, idx, out.ctypes.data, out.nbytes)
        return out

    def run(self) -> bool:
        """Run the kernel on ANE. Returns True on success."""
        return self._lib.ane_bridge_eval(self._handle)

    def reload_weights(self, weights: dict[str, bytes]) -> bool:
        """Update baked weights without recompiling (unload → write → load).

        Args:
            weights: dict of {name: blob_bytes} matching original weight names
        Returns:
            True on success
        """
        n_w = len(weights)
        names = list(weights.keys())
        blobs = list(weights.values())
        c_names = (ctypes.c_char_p * n_w)(*[n.encode() for n in names])
        c_datas = (ctypes.c_void_p * n_w)(
            *[ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p) for b in blobs])
        c_lens = (ctypes.c_size_t * n_w)(*[len(b) for b in blobs])
        return self._lib.ane_bridge_reload_weights(
            self._handle, c_names, c_datas, c_lens, n_w)

    @property
    def input_shapes(self):
        return self._input_shapes

    @property
    def output_shapes(self):
        return self._output_shapes


def compile_kernel(mil_text: str,
                   input_shapes: list[tuple],
                   output_shapes: list[tuple],
                   weights: dict[str, bytes] | None = None) -> ANEKernel:
    """Compile a MIL program into an ANE kernel.

    Args:
        mil_text: MIL program source text
        input_shapes: list of (B, C, H, W) tuples for fp16 inputs
        output_shapes: list of (B, C, H, W) tuples for fp16 outputs
        weights: optional dict of {name: blob_bytes} for named weight files
    Returns:
        ANEKernel ready for use
    """
    lib = _load_lib()
    mil_bytes = mil_text.encode("utf-8")

    n_in = len(input_shapes)
    n_out = len(output_shapes)

    # Compute byte sizes from shapes (fp32 = 4 bytes per element for I/O)
    in_sizes = (ctypes.c_size_t * n_in)(
        *[4 * int(np.prod(s)) for s in input_shapes])
    out_sizes = (ctypes.c_size_t * n_out)(
        *[4 * int(np.prod(s)) for s in output_shapes])

    if weights:
        n_w = len(weights)
        names = list(weights.keys())
        blobs = list(weights.values())

        c_names = (ctypes.c_char_p * n_w)(*[n.encode() for n in names])
        c_datas = (ctypes.c_void_p * n_w)(
            *[ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p) for b in blobs])
        c_lens = (ctypes.c_size_t * n_w)(*[len(b) for b in blobs])

        handle = lib.ane_bridge_compile_multi_weights(
            mil_bytes, len(mil_bytes),
            c_names, c_datas, c_lens, n_w,
            n_in, in_sizes, n_out, out_sizes)
    else:
        handle = lib.ane_bridge_compile(
            mil_bytes, len(mil_bytes),
            None, 0,
            n_in, in_sizes, n_out, out_sizes)

    if not handle:
        raise RuntimeError("ANE kernel compilation failed")

    return ANEKernel(handle, input_shapes, output_shapes)
