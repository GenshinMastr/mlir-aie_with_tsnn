#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2026, Advanced Micro Devices, Inc. && ME
import numpy as np
import sys

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_
import aie.utils.trace as trace_utils

VECTOR_SIZE = 16


def lif_line(
    dev,
    T: int,
    C: int,
    H: int,
    W: int,
    threshold: float,
    decay_factor: float,
    reset: float,
    hard_reset: int,
    vectorized: int,
    trace_size: int = 0,
):
    with mlir_mod_ctx() as ctx:
        line_width = C * H * W
        num_lines = T

        actIn = line_width
        bufIn = actIn  # one-line object; ping-pong comes from depth=2

        actOut = line_width
        bufOut = actOut  # one-line object; ping-pong comes from depth=2

        tensorInSize = line_width * num_lines
        tensorOutSize = line_width * num_lines

        bytes_per_elem = 4  # int32 output
        N_in_bytes = tensorOutSize * bytes_per_elem

        @device(dev)
        def device_body():

            actIn_ty = np.ndarray[(actIn,), np.dtype[np.int32]]
            bufIn_ty = np.ndarray[(bufIn,), np.dtype[np.int32]]

            out_ty = np.ndarray[(actOut,), np.dtype[np.int32]]
            bufOut_ty = np.ndarray[(bufOut,), np.dtype[np.int32]]
            tensorIn_ty = np.ndarray[(tensorInSize,), np.dtype[np.int32]]
            tensorOut_ty = np.ndarray[(tensorOutSize,), np.dtype[np.int32]]

            membrane_ty = np.ndarray[(line_width,), np.dtype[np.float32]]

            # AIE Core Function declarations
            kernel_name = "snnNeuronLineSimd" if vectorized else "snnNeuronLineScalar"
            lif_neuron = external_func(
                kernel_name,
                inputs=[
                    actIn_ty,
                    out_ty,
                    membrane_ty,
                    membrane_ty,
                    np.float32,
                    np.float32,
                    np.float32,
                    np.int32,
                    np.int32,
                ],
                link_with="snn_neuron.o",
            )

            # Tile declarations
            ShimTile = tile(0, 0)
            MemTile = tile(0, 1)
            ComputeTile2 = tile(0, 2)

            lock2 = lock(ComputeTile2, init=0)

            # AIE-array data movement with object fifos
            # Input
            of_inOF_act_L3L2 = object_fifo(
                "inOF_act_L3L2", ShimTile, MemTile, 2, bufIn_ty
            )
            of_act_L2_02 = object_fifo("act_L2_02", MemTile, ComputeTile2, 2, actIn_ty)
            object_fifo_link(of_inOF_act_L3L2, of_act_L2_02)

            # Output
            of_out_02_L2 = object_fifo("out_02_L2", ComputeTile2, [MemTile], 2, out_ty)
            of_outOFL2L3 = object_fifo("outOFL2L3", MemTile, [ShimTile], 2, bufOut_ty)
            object_fifo_link(of_out_02_L2, of_outOFL2L3)

            # Set up a packet-switched flow from core to shim for tracing information
            tiles_to_trace = [ComputeTile2]
            if trace_size > 0:
                trace_utils.configure_packet_tracing_flow(tiles_to_trace, ShimTile)

            # Set up compute tiles

            membrane = buffer(ComputeTile2, membrane_ty, "membrane")

            # Compute tile 2
            @core(ComputeTile2, stack_size=0x600)
            def core_body():
                for _ in range_(0xFFFFFFFF):
                    use_lock(lock2, LockAction.Acquire, value=1)
                    for i in range_(line_width):
                        membrane[i] = 0.0

                    for _ in range_(num_lines):
                        elemIn = of_act_L2_02.acquire(ObjectFifoPort.Consume, 1)
                        elemOut0 = of_out_02_L2.acquire(ObjectFifoPort.Produce, 1)

                        lif_neuron(
                            elemIn,
                            elemOut0,
                            membrane,
                            membrane,
                            threshold,
                            decay_factor,
                            reset,
                            hard_reset,
                            line_width,
                        )
                        of_act_L2_02.release(ObjectFifoPort.Consume, 1)
                        of_out_02_L2.release(ObjectFifoPort.Produce, 1)

            # To/from AIE-array data movement
            @runtime_sequence(tensorIn_ty, tensorOut_ty)
            def sequence(I, O):

                if trace_size > 0:
                    trace_utils.configure_packet_tracing_aie2(
                        tiles_to_trace, ShimTile, trace_size, N_in_bytes, ddr_id=1
                    )

                set_lock_value(lock2, 1)

                in_act_task = shim_dma_single_bd_task(
                    of_inOF_act_L3L2,
                    I,
                    sizes=[1, 1, 1, tensorInSize],
                    issue_token=True,
                )
                out_task = shim_dma_single_bd_task(
                    of_outOFL2L3,
                    O,
                    sizes=[1, 1, 1, tensorOutSize],
                    issue_token=True,
                )

                dma_start_task(in_act_task, out_task)
                dma_await_task(in_act_task, out_task)

                trace_utils.gen_trace_done_aie2(ShimTile)

    #    print(ctx.module.operation.verify())
    print(ctx.module)


def parse_cli_args(argv):
    if len(argv) not in (10, 11, 12):
        raise SystemExit(
            "Usage: lif_placed.py <npu|npu2> <T> <C> <H> <W> "
            "<threshold> <decay_factor> <reset> <hard_reset> [vectorized] [trace_size]"
        )

    device_lookup = {
        "npu": AIEDevice.npu1_1col,
        "npu2": AIEDevice.npu2_1col,
    }
    if argv[1] not in device_lookup:
        raise SystemExit(
            f"[ERROR] Device name {argv[1]} is unknown. Expected one of: npu, npu2"
        )

    dev = device_lookup[argv[1]]
    T = int(argv[2])
    C = int(argv[3])
    H = int(argv[4])
    W = int(argv[5])
    threshold = float(argv[6])
    decay_factor = float(argv[7])
    reset = float(argv[8])
    hard_reset = int(argv[9])
    if len(argv) == 10:
        vectorized = 1
        trace_size = 0
    elif len(argv) == 11:
        vectorized = int(argv[10])
        trace_size = 0
    else:
        vectorized = int(argv[10])
        trace_size = int(argv[11])
        
    line_width = C * W
    if line_width % VECTOR_SIZE != 0:
        raise SystemExit(
            f"[ERROR] line_width (C*W) must be a multiple of {VECTOR_SIZE}, got {line_width}"
        )
    if vectorized not in (0, 1):
        raise SystemExit("[ERROR] vectorized must be 0 or 1")
    return (
        dev,
        T,
        C,
        H,
        W,
        threshold,
        decay_factor,
        reset,
        hard_reset,
        vectorized,
        trace_size,
    )


if __name__ == "__main__":
    lif_line(*parse_cli_args(sys.argv))
