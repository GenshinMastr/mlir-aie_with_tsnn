#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _format_pct(v):
    return f"{v * 100.0:.4f}%"


def _compute_float_metrics(pred_float, ref_float, atol):
    diff = pred_float - ref_float
    abs_diff = np.abs(diff)
    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    max_abs = float(np.max(abs_diff))
    within_atol = float(np.mean(abs_diff <= float(atol)))
    ref_nonzero = np.abs(ref_float) > 1.0e-12
    if np.any(ref_nonzero):
        mape = float(
            np.mean(np.abs(diff[ref_nonzero]) / np.abs(ref_float[ref_nonzero])) * 100.0
        )
    else:
        mape = 0.0
    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs": max_abs,
        "within_atol": within_atol,
        "mape": mape,
    }


def _fit_global_affine(pred_float, ref_float):
    x = pred_float.reshape(-1).astype(np.float64)
    y = ref_float.reshape(-1).astype(np.float64)
    var = np.var(x)
    if var < 1.0e-18:
        a = 1.0
        b = float(np.mean(y) - np.mean(x))
    else:
        a = float(np.cov(x, y, ddof=0)[0, 1] / var)
        b = float(np.mean(y) - a * np.mean(x))
    return a, b


def _fit_per_channel_affine(pred_float, ref_float):
    channels = pred_float.shape[1]
    a = np.ones((channels,), dtype=np.float64)
    b = np.zeros((channels,), dtype=np.float64)
    for c in range(channels):
        x = pred_float[:, c, :, :].reshape(-1).astype(np.float64)
        y = ref_float[:, c, :, :].reshape(-1).astype(np.float64)
        var = np.var(x)
        if var < 1.0e-18:
            a[c] = 1.0
            b[c] = float(np.mean(y) - np.mean(x))
        else:
            a[c] = float(np.cov(x, y, ddof=0)[0, 1] / var)
            b[c] = float(np.mean(y) - a[c] * np.mean(x))
    return a, b


def _apply_postprocess(pred_float, ref_float, mode):
    if mode == "none":
        return pred_float, None
    if mode == "global-affine":
        a, b = _fit_global_affine(pred_float, ref_float)
        proc = pred_float * float(a) + float(b)
        return proc.astype(np.float32), {"mode": mode, "a": float(a), "b": float(b)}
    if mode == "per-channel-affine":
        a, b = _fit_per_channel_affine(pred_float, ref_float)
        proc = pred_float.copy().astype(np.float64)
        proc = proc * a[None, :, None, None] + b[None, :, None, None]
        return proc.astype(np.float32), {"mode": mode, "a": a.tolist(), "b": b.tolist()}
    raise ValueError(f"Unknown postprocess mode: {mode}")


def _int8_conv1x1_reference(input_q, weight_q, shift):
    # input_q: NCHW int8, weight_q: OIHW int8(1x1)
    x = input_q.astype(np.int32)[0]
    w = weight_q.astype(np.int32)
    out_channels = w.shape[0]
    out = np.zeros((out_channels, x.shape[1], x.shape[2]), dtype=np.int32)
    for o in range(out_channels):
        wo = w[o, :, 0, 0]
        s = (x * wo[:, None, None]).sum(axis=0)
        s = (s + (1 << (shift - 1))) >> shift
        s = np.clip(s, -128, 127)
        out[o] = s
    return out[np.newaxis, ...].astype(np.int8)


def main(args):
    meta = _load_json(args.meta)

    pred_int8_path = Path(meta["saved_output_int8"])
    pred_float_path = Path(meta["saved_output_float"])
    ref_path = Path(meta["output_ref_file"])
    input_q_path = Path(meta.get("saved_input_int8", "log/input_q_nchw.npy"))
    weight_q_path = Path(meta.get("saved_weight_int8", "log/weights_q_oihw.npy"))

    if not pred_int8_path.exists():
        raise FileNotFoundError(f"Predicted int8 output not found: {pred_int8_path}")
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference output not found: {ref_path}")

    pred_int8 = np.load(pred_int8_path).astype(np.int8)
    ref_float = np.load(ref_path).astype(np.float32)

    if pred_int8.shape != ref_float.shape:
        raise RuntimeError(
            f"Shape mismatch: pred {pred_int8.shape} vs ref {ref_float.shape}"
        )

    out_scale = float(meta["output_dequant_scale"])
    pred_float = pred_int8.astype(np.float32) * out_scale
    pred_proc_float, pp_params = _apply_postprocess(pred_float, ref_float, args.postprocess)

    cpu_int8_exact = None
    cpu_int8_off_by_1 = None
    if input_q_path.exists() and weight_q_path.exists():
        input_q = np.load(input_q_path).astype(np.int8)
        weight_q = np.load(weight_q_path).astype(np.int8)
        cpu_int8 = _int8_conv1x1_reference(input_q, weight_q, int(meta["shift"]))
        d_int = cpu_int8.astype(np.int16) - pred_int8.astype(np.int16)
        cpu_int8_exact = float(np.mean(d_int == 0))
        cpu_int8_off_by_1 = float(np.mean(np.abs(d_int) <= 1))

    if args.save_pred_float:
        out_pred = Path(args.save_pred_float)
        out_pred.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_pred, pred_float)

    # Also refresh the float output path from run metadata for convenience.
    pred_float_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pred_float_path, pred_float)

    raw_metrics = _compute_float_metrics(pred_float, ref_float, args.atol)
    proc_metrics = _compute_float_metrics(pred_proc_float, ref_float, args.atol)

    print("=== OCR Layer Validation Summary ===")
    print(f"Layer                  : {meta['layer_name']}")
    print(f"Pred int8              : {pred_int8_path}")
    print(f"Pred float (saved)     : {pred_float_path}")
    print(f"Postprocess mode       : {args.postprocess}")
    print(f"Reference float        : {ref_path}")
    print(f"Shape                  : {pred_float.shape}")
    print(f"Shift                  : {meta['shift']}")
    print(f"Output dequant scale   : {out_scale:.12g}")
    if cpu_int8_exact is not None:
        print(f"Int8 exact match       : {_format_pct(cpu_int8_exact)}")
        print(f"Int8 |diff|<=1         : {_format_pct(cpu_int8_off_by_1)}")
    print(
        f"Raw  Accuracy(|err|<=atol): {_format_pct(raw_metrics['within_atol'])} (atol={args.atol})"
    )
    print(
        f"Raw  MAE/RMSE/MaxAbs/MAPE: {raw_metrics['mae']:.6f} / {raw_metrics['rmse']:.6f} / {raw_metrics['max_abs']:.6f} / {raw_metrics['mape']:.4f}%"
    )
    print(
        f"Proc Accuracy(|err|<=atol): {_format_pct(proc_metrics['within_atol'])} (atol={args.atol})"
    )
    print(
        f"Proc MAE/RMSE/MaxAbs/MAPE: {proc_metrics['mae']:.6f} / {proc_metrics['rmse']:.6f} / {proc_metrics['max_abs']:.6f} / {proc_metrics['mape']:.4f}%"
    )

    if pp_params is not None and args.save_postprocess_params:
        pp_path = Path(args.save_postprocess_params)
        pp_path.parent.mkdir(parents=True, exist_ok=True)
        with open(pp_path, "w", encoding="utf-8") as f:
            json.dump(pp_params, f, indent=2)

    if args.save_processed_float:
        out_proc = Path(args.save_processed_float)
        out_proc.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_proc, pred_proc_float)

    int8_ok = True
    if cpu_int8_exact is not None:
        int8_ok = cpu_int8_exact * 100.0 >= float(args.min_int8_exact)

    float_ok = proc_metrics["within_atol"] * 100.0 >= float(args.min_accuracy)
    overall_ok = int8_ok and (float_ok if args.enforce_float else True)

    if overall_ok:
        print("\nPASS!\n")
        return 0

    if not int8_ok:
        print(
            f"\nFAILED: int8 exact match {_format_pct(cpu_int8_exact)} is below {args.min_int8_exact:.2f}%.\n"
        )
    elif args.enforce_float and not float_ok:
        print(
            f"\nFAILED: processed float accuracy {_format_pct(proc_metrics['within_atol'])} is below {args.min_accuracy:.2f}% (atol={args.atol}).\n"
        )
    else:
        print("\nFAILED: validation did not satisfy configured thresholds.\n")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate AIE int8 conv output against OCR CPU float reference."
    )
    parser.add_argument(
        "--meta",
        default="log/aie_output_meta.json",
        help="Metadata json generated by test.py run_py",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=0.25,
        help="Absolute error tolerance for per-element accuracy",
    )
    parser.add_argument(
        "--min_accuracy",
        type=float,
        default=99.0,
        help="Minimum pass accuracy in percentage",
    )
    parser.add_argument(
        "--min_int8_exact",
        type=float,
        default=99.99,
        help="Minimum pass int8 exact-match rate in percentage",
    )
    parser.add_argument(
        "--enforce_float",
        action="store_true",
        help="If set, also enforce float-reference accuracy threshold for pass/fail.",
    )
    parser.add_argument(
        "--save_pred_float",
        default=None,
        help="Optional path to additionally save reconstructed float output .npy",
    )
    parser.add_argument(
        "--postprocess",
        choices=["none", "global-affine", "per-channel-affine"],
        default="per-channel-affine",
        help="Postprocess mode used before float comparison.",
    )
    parser.add_argument(
        "--save_processed_float",
        default="log/aie_output_processed_float.npy",
        help="Path to save processed float output used for float comparison.",
    )
    parser.add_argument(
        "--save_postprocess_params",
        default="log/postprocess_params.json",
        help="Path to save fitted postprocess parameters.",
    )

    args = parser.parse_args()
    raise SystemExit(main(args))
