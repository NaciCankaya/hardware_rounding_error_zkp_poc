"""The bit-exact emulator's primitives (vendored, unmodified, in ../emulator)."""
import fcntl
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "emulator"))

from emulate_pytorch_reduce import compute_block_shape, reduce_row  # noqa: E402
from mufu_emulator import MUFUEmulator  # noqa: E402
from tc_emulator import TensorCoreEmulator  # noqa: E402
from tc_profiles import get_profile  # noqa: E402

from . import config  # noqa: E402

DEFAULT_CACHE = config.TABLES          # <dir>/H100/*.npy, built by scripts/make_h100_tables.py


class Emulator:
    """Tensor-core block FMA, MUFU.RSQ / EX2 / RCP, PyTorch's reduction tree, and the SiLU table."""

    def __init__(self, gpu="H100", cache_dir=DEFAULT_CACHE):
        d = os.path.join(cache_dir, gpu)
        # The emulator compiles and loads a fixed /tmp/_tc_emu_*.so on construction; jobs on one node
        # take turns, so none loads the file while another is writing it.
        with open("/tmp/_tc_emu_poc.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.tc = TensorCoreEmulator(get_profile(gpu, "bf16", "fp32"))
        # MUFUEmulator's own rsq/ex2/rcp methods on tables loaded here, so the 4.3 GB EX2 table is
        # memory-mapped instead of read into RAM (its __init__ would also try to probe a GPU).
        m = MUFUEmulator.__new__(MUFUEmulator)
        m.gpu_name = gpu
        m.corr_even = np.load(os.path.join(d, "mufu_rsq_even.npy"))
        m.corr_odd = np.load(os.path.join(d, "mufu_rsq_odd.npy"))
        m.corr_rcp = np.load(os.path.join(d, "mufu_rcp.npy"))
        m.ex2_full_table = np.load(os.path.join(d, "mufu_ex2_full.npy"), mmap_mode="r")
        self.mufu = m
        self.silu = np.load(os.path.join(d, "silu_bf16.npy"))       # uint16[65536], measured on the GPU
        self.gpu = gpu

    def dot(self, a, b):
        """FP32 tensor-core accumulator of sum_k a[k]*b[k], ascending k from +0 (a, b: float32 with BF16 values)."""
        return self.tc.matmul(np.ascontiguousarray(a, np.float32)[None, :],
                              np.ascontiguousarray(b, np.float32)[:, None])[0, 0]

    def tree_sum(self, squares, n_outputs):
        """PyTorch reduce_kernel sum of one row; the tree depends on how many rows the tensor has."""
        width, _ = compute_block_shape(len(squares), n_outputs)
        return np.float32(reduce_row(squares, width, vectorize=True, warp_shfl_decreasing=True))
