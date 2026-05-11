#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#

import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

import aie.iron as iron
import aie.utils.test as test_utils
from aie.utils import DefaultNPURuntime, HostRuntime, NPUKernel, TraceConfig
from aie.utils.ml import DataShaper


def _stats(name, pred, ref):
    diff = pred.astype(np.float32) - ref.astype(np.float32)
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    print(f"[{name}] MAE={mae:.6f}, MaxAbs={max_abs:.6f}")


def _symmetric_int8_quant(x, user_scale=None):
    if user_scale is not None:
        scale = float(user_scale)
        if scale <= 0:
            raise ValueError("Scale must be > 0")
    else:
        max_abs = float(np.max(np.abs(x)))
        scale = max_abs / 127.0 if max_abs > 0 else 1.0

    q = np.clip(np.round(x / scale), -128, 127).astype(np.int8)
    return q, scale


def _load_manifest(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_tensor_record(manifest, tensor_name):
    for rec in manifest.get("intermediate_tensors", []):
        if rec.get("name") == tensor_name:
            return rec
    return None


def _normalize_output_tensor_name(layer_name):
    if layer_name.endswith("_output_0"):
        return layer_name
    return f"{layer_name}_output_0"


def _find_onnx_node(graph, layer_name, layer_output_name):
    alias = layer_name.lstrip("/")
    for node in graph.node:
        if node.name in (layer_name, alias):
            return node
        if layer_output_name in node.output:
            return node
    return None


def _get_initializer_tensor(graph, name):
    for init in graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None


def _recover_output_from_runtime(raw_out, height, width, out_channels):
    ds = DataShaper()
    co8 = out_channels // 8
    temp_out = raw_out.reshape(height, co8, width, 8)
    temp_out = ds.reorder_mat(temp_out, "CDYX", "YCXD")
    ofm_mem_fmt = temp_out.reshape(out_channels, height, width)
    return ofm_mem_fmt[np.newaxis, ...]


def _save_npy(path, arr):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr)


def _save_meta(path, meta):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main(opts):
    model_dir = Path(opts.model_dir).resolve()
    manifest_path = model_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)

    model_path = model_dir.parent / manifest["model_path"]
    output_tensor_name = _normalize_output_tensor_name(opts.layer_name)
    output_rec = _get_tensor_record(manifest, output_tensor_name)
    if output_rec is None:
        raise RuntimeError(f"Cannot find output tensor in manifest: {output_tensor_name}")

    model = onnx.load(str(model_path))
    graph = model.graph
    node = _find_onnx_node(graph, opts.layer_name, output_tensor_name)
    if node is None:
        raise RuntimeError(f"Cannot find ONNX node: {opts.layer_name}")

    if len(node.input) < 2:
        raise RuntimeError("Conv node does not have enough inputs")

    input_tensor_name = node.input[0]
    weight_name = node.input[1]

    input_rec = _get_tensor_record(manifest, input_tensor_name)
    if input_rec is None:
        raise RuntimeError(
            f"Cannot map Conv input tensor to manifest intermediate: {input_tensor_name}"
        )

    x_f = np.load(model_dir / input_rec["file"]).astype(np.float32)
    y_ref_f = np.load(model_dir / output_rec["file"]).astype(np.float32)

    w_f = _get_initializer_tensor(graph, weight_name)
    if w_f is None:
        raise RuntimeError(f"Cannot find weight initializer in ONNX: {weight_name}")
    w_f = w_f.astype(np.float32)

    n, in_channels, height, width = x_f.shape
    out_channels = w_f.shape[0]
    if n != 1:
        raise RuntimeError(f"Only batch=1 is supported, got N={n}")
    if in_channels % 8 != 0 or out_channels % 8 != 0:
        raise RuntimeError(
            f"Channel counts must be multiples of 8, got ci={in_channels}, co={out_channels}"
        )

    if int(opts.width) != width or int(opts.height) != height:
        raise RuntimeError(
            "Runtime shape mismatch with build-time arguments: "
            f"got width/height={opts.width}/{opts.height}, expected {width}/{height}"
        )
    if int(opts.in_channels) != in_channels or int(opts.out_channels) != out_channels:
        raise RuntimeError(
            "Runtime channel mismatch with build-time arguments: "
            f"got in/out={opts.in_channels}/{opts.out_channels}, "
            f"expected {in_channels}/{out_channels}"
        )

    x_q, x_scale = _symmetric_int8_quant(x_f, opts.input_scale)
    w_q, w_scale = _symmetric_int8_quant(w_f, opts.weight_scale)

    ds = DataShaper()
    ifm_mem_fmt = ds.reorder_mat(x_q[0], "YCXC8", "CYX")
    wts_mem_fmt = ds.reorder_mat(w_q, "OIYXI8O8", "OIYX")
    total_wts = np.concatenate((wts_mem_fmt), axis=None)

    _save_npy("log/input_q_nchw.npy", x_q)
    _save_npy("log/weights_q_oihw.npy", w_q)

    npu_kernel = NPUKernel(opts.xclbin, opts.instr, kernel_name=opts.kernel)
    kernel_handle = DefaultNPURuntime.load(npu_kernel)

    in_tensor = iron.tensor(ifm_mem_fmt, dtype=np.dtype("int8"))
    w_tensor = iron.tensor(total_wts, dtype=np.dtype("int8"))
    out_tensor = iron.zeros(height * width * out_channels, dtype=np.dtype("int8"))

    buffers = [in_tensor, w_tensor, out_tensor]

    trace_config = None
    if opts.trace_size:
        trace_config = TraceConfig(
            trace_size=opts.trace_size,
            trace_file="log/trace_conv2d.txt",
            trace_after_last_tensor=True,
            enable_ctrl_pkts=False,
            last_tensor_shape=out_tensor.shape,
            last_tensor_dtype=out_tensor.dtype,
        )
        HostRuntime.prepare_args_for_trace(buffers, trace_config)

    ret = DefaultNPURuntime.run(kernel_handle, buffers)

    if trace_config is not None:
        trace_buffer, _ = HostRuntime.extract_trace_from_args(buffers, trace_config)
        trace_buffer = trace_buffer.view(np.uint32)
        trace_config.write_trace(trace_buffer)

    y_aie_q = buffers[-1]
    if not isinstance(y_aie_q, np.ndarray):
        y_aie_q = y_aie_q.numpy()
    y_aie_q = _recover_output_from_runtime(
        y_aie_q.astype(np.int8), height, width, out_channels
    )

    out_dequant_scale = x_scale * w_scale * (1 << int(opts.shift))
    y_aie_f = y_aie_q.astype(np.float32) * out_dequant_scale

    _save_npy(opts.save_output, y_aie_q)
    _save_npy(opts.save_output_float, y_aie_f)

    meta = {
        "model_dir": str(model_dir),
        "model_path": str(model_path),
        "layer_name": opts.layer_name,
        "input_tensor_name": input_tensor_name,
        "output_tensor_name": output_tensor_name,
        "input_file": str(model_dir / input_rec["file"]),
        "output_ref_file": str(model_dir / output_rec["file"]),
        "saved_output_int8": str(Path(opts.save_output).resolve()),
        "saved_output_float": str(Path(opts.save_output_float).resolve()),
        "saved_input_int8": str(Path("log/input_q_nchw.npy").resolve()),
        "saved_weight_int8": str(Path("log/weights_q_oihw.npy").resolve()),
        "width": int(width),
        "height": int(height),
        "in_channels": int(in_channels),
        "out_channels": int(out_channels),
        "shift": int(opts.shift),
        "input_scale": float(x_scale),
        "weight_scale": float(w_scale),
        "output_dequant_scale": float(out_dequant_scale),
        "runtime_us": int(ret.npu_time / 1000),
    }
    _save_meta(opts.save_meta, meta)

    print("=== OCR Layer Run Summary ===")
    print(f"Layer              : {opts.layer_name}")
    print(f"Input tensor       : {input_tensor_name}")
    print(f"Output tensor      : {output_tensor_name}")
    print(f"Input shape (NCHW) : {tuple(x_f.shape)}")
    print(f"Weight shape       : {tuple(w_f.shape)}")
    print(f"Shift              : {opts.shift}")
    print(f"Input scale        : {x_scale:.10f}")
    print(f"Weight scale       : {w_scale:.10f}")
    print(f"Run time (us)      : {int(ret.npu_time / 1000)}")
    print(f"Saved int8 output  : {opts.save_output}")
    print(f"Saved float output : {opts.save_output_float}")
    print(f"Saved metadata     : {opts.save_meta}")

    if opts.ref_check:
        _stats("AIE-float(dequant) vs CPU-float", y_aie_f, y_ref_f)
        if np.allclose(y_aie_f, y_ref_f, rtol=0, atol=float(opts.ref_atol)):
            print("\nPASS!\n")
            return 0
        print("\nFailed.\n")
        return 1

    return 0


if __name__ == "__main__":
    p = test_utils.create_default_argparser()
    p.add_argument(
        "--mode",
        dest="mode",
        choices=["ocr"],
        default="ocr",
        help="Host runtime mode.",
    )
    p.add_argument(
        "-wd",
        "--width",
        dest="width",
        default=480,
        help="Width of convolution tile",
    )
    p.add_argument(
        "-ht",
        "--height",
        dest="height",
        default=96,
        help="Height of convolution tile",
    )
    p.add_argument(
        "-ic",
        "--in_channels",
        dest="in_channels",
        default=16,
        help="Number of input channels for convolution tile",
    )
    p.add_argument(
        "-oc",
        "--out_channels",
        dest="out_channels",
        default=32,
        help="Number of output channels for convolution tile",
    )
    p.add_argument(
        "--model_dir",
        default="ocr_tensors_output/det_model",
        help="Folder containing manifest.json and intermediate .npy files",
    )
    p.add_argument(
        "--layer_name",
        default="/backbone/blocks2/blocks2.0/pw_conv/reparam_conv/Conv",
        help="ONNX node name (or output tensor prefix without _output_0)",
    )
    p.add_argument(
        "--shift",
        type=int,
        default=10,
        help="Right shift used by conv2dk1_i8 kernel",
    )
    p.add_argument(
        "--input_scale",
        type=float,
        default=None,
        help="Optional fixed input quant scale",
    )
    p.add_argument(
        "--weight_scale",
        type=float,
        default=None,
        help="Optional fixed weight quant scale",
    )
    p.add_argument(
        "--save_output",
        default="log/aie_output_int8.npy",
        help="Path to save output int8 tensor in NCHW",
    )
    p.add_argument(
        "--save_output_float",
        default="log/aie_output_float.npy",
        help="Path to save dequantized output float tensor in NCHW",
    )
    p.add_argument(
        "--save_meta",
        default="log/aie_output_meta.json",
        help="Path to save run metadata json",
    )
    p.add_argument(
        "--ref_check",
        action="store_true",
        help="If set, compare dequantized AIE output against CPU float reference",
    )
    p.add_argument(
        "--ref_atol",
        type=float,
        default=0.1,
        help="Absolute tolerance used for ref_check",
    )

    opts = p.parse_args(sys.argv[1:])
    sys.exit(main(opts))
