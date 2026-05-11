#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright ME

import argparse
from pathlib import Path

import numpy as np

import aie.utils.test as test_utils
import aie.iron as iron
from aie.utils import DefaultNPURuntime, HostRuntime, NPUKernel, TraceConfig

VECTOR_SIZE = 16


def _load_input(path, expected_len):
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")
    raw = in_path.read_text(encoding="utf-8").split()
    if not raw:
        raise ValueError(f"Input file is empty: {in_path}")
    if len(raw) != expected_len:
        raise ValueError(
            "Input length mismatch: "
            f"expected {expected_len} values, got {len(raw)}"
        )
    data = np.array([int(x) for x in raw], dtype=np.int32)
    return data


def _write_output(path, data):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for value in data:
            f.write(f"{int(value)}\n")


def main(opts):
    T = int(opts.T)
    C = int(opts.C)
    H = int(opts.H)
    W = int(opts.W)
    
    line_width = C * H * W
    num_lines = T
    if line_width % VECTOR_SIZE != 0:
        raise ValueError(
            f"line_width (C*W) must be a multiple of {VECTOR_SIZE}, got {line_width}"
        )

    expected_len = line_width * num_lines
    input_data = _load_input(opts.input_file, expected_len)

    iters = int(getattr(opts, "iters", 1))
    warmup_iters = int(getattr(opts, "warmup_iters", 0))
    if iters < 1:
        raise ValueError("iters must be >= 1")

    npu_kernel = NPUKernel(opts.xclbin, opts.instr, kernel_name=opts.kernel)
    kernel_handle = DefaultNPURuntime.load(npu_kernel)

    in_tensor = iron.tensor(input_data, dtype=np.dtype("int32"))
    out_tensor = iron.zeros(expected_len, dtype=np.dtype("int32"))

    buffers = [in_tensor, out_tensor]

    trace_config = None
    if opts.trace_size > 0:
        Path(opts.trace_file).parent.mkdir(parents=True, exist_ok=True)
        trace_config = TraceConfig(
            trace_size=opts.trace_size,
            trace_file=opts.trace_file,
            trace_after_last_tensor=True,
            enable_ctrl_pkts=False,
            last_tensor_shape=out_tensor.shape,
            last_tensor_dtype=out_tensor.dtype,
        )
        HostRuntime.prepare_args_for_trace(buffers, trace_config)

    for _ in range(warmup_iters):
        DefaultNPURuntime.run(kernel_handle, buffers)

    npu_time_total = 0
    npu_time_min = None
    npu_time_max = None
    trace_written = False
    for _ in range(iters):
        ret = DefaultNPURuntime.run(kernel_handle, buffers)
        npu_time_total += ret.npu_time
        npu_time_min = ret.npu_time if npu_time_min is None else min(npu_time_min, ret.npu_time)
        npu_time_max = ret.npu_time if npu_time_max is None else max(npu_time_max, ret.npu_time)

        if trace_config is not None and not trace_written:
            trace_buffer, _ = HostRuntime.extract_trace_from_args(buffers, trace_config)
            trace_buffer = trace_buffer.view(np.uint32)
            trace_config.write_trace(trace_buffer)
            trace_written = True

    output_data = buffers[-1]
    if not isinstance(output_data, np.ndarray):
        output_data = output_data.numpy()
    output_data = output_data.astype(np.int32).reshape(-1)

    _write_output(opts.output_file, output_data)

    avg_runtime_us = int((npu_time_total / iters) / 1000)
    min_runtime_us = int(npu_time_min / 1000) if npu_time_min is not None else 0
    max_runtime_us = int(npu_time_max / 1000) if npu_time_max is not None else 0
    print("=== LIF Run Summary ===")
    print(f"Input file         : {opts.input_file}")
    print(f"Output file        : {opts.output_file}")
    print(f"(T, C, H, W)       : ({T}, {C}, {H}, {W})")
    print(f"Threshold          : {opts.threshold}")
    print(f"Decay factor       : {opts.decay_factor}")
    print(f"Reset              : {opts.reset}")
    print(f"Hard reset         : {opts.hard_reset}")
    print(f"Avg runtime (us)   : {avg_runtime_us}")
    print(f"Min runtime (us)   : {min_runtime_us}")
    print(f"Max runtime (us)   : {max_runtime_us}")

    return 0


if __name__ == "__main__":
    p = test_utils.create_default_argparser()
    p.add_argument("--T", required=True, help="Time steps")
    p.add_argument("--C", required=True, help="Channels")
    p.add_argument("--H", required=True, help="Height")
    p.add_argument("--W", required=True, help="Width")
    p.add_argument("--threshold", required=True, help="Neuron threshold")
    p.add_argument("--decay_factor", required=True, help="Decay factor")
    p.add_argument("--reset", required=True, help="Reset value")
    p.add_argument("--hard_reset", required=True, help="1 for hard reset")
    p.add_argument(
        "--input-file",
        dest="input_file",
        default="input.txt",
        help="Path to input text file",
    )
    p.add_argument(
        "--output-file",
        dest="output_file",
        default="output.txt",
        help="Path to output text file",
    )
    p.add_argument(
        "--input_file",
        dest="input_file",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--output_file",
        dest="output_file",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--trace_file",
        dest="trace_file",
        help=argparse.SUPPRESS,
    )

    opts = p.parse_args()
    raise SystemExit(main(opts))
