import torch
import json
import numpy as np
import argparse
import sys
import os
import hashlib

import spikingjelly.clock_driven.neuron as sj_neuron
sj_neuron.check_backend = lambda x: None
from models import metaspikformer_8_512, MS_Block, MS_ConvBlock, MS_Attention_RepConv_qkv_id
from models import BNAndPadLayer
import torch.nn as nn
import torch.nn.functional as F

def main():
    pth_path = "weights/55M_kd_T4.pth"
    print(f"Loading {pth_path}...")
    torch.serialization.add_safe_globals([argparse.Namespace])
    checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint.get('state_dict', checkpoint)
    
    model = metaspikformer_8_512(kd=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    graph_schedule = []
    weight_map = {}

    def get_conv(c):
        if hasattr(c, 'kernel_size'):
            return {"k": c.kernel_size, "s": c.stride, "p": c.padding, "g": c.groups, "in": c.in_channels, "out": c.out_channels, "bias": getattr(c, 'bias', None) is not None}
        return {}
        
    def get_bn(b):
        if hasattr(b, 'eps'):
            return {"eps": b.eps, "num_features": b.num_features, "affine": b.affine}
        return {}

    def map_weight(op_name, state_dict_prefix, module):
        wm = {}
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv1d):
            wm["weight"] = f"{state_dict_prefix}.weight"
            if getattr(module, 'bias', None) is not None:
                wm["bias"] = f"{state_dict_prefix}.bias"
            else:
                wm["bias"] = None
        elif isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
            wm["weight"] = f"{state_dict_prefix}.weight"
            wm["bias"] = f"{state_dict_prefix}.bias"
            wm["running_mean"] = f"{state_dict_prefix}.running_mean"
            wm["running_var"] = f"{state_dict_prefix}.running_var"
            wm["eps"] = module.eps
        elif hasattr(module, 'bn'):
            wm["weight"] = f"{state_dict_prefix}.bn.weight"
            wm["bias"] = f"{state_dict_prefix}.bn.bias"
            wm["running_mean"] = f"{state_dict_prefix}.bn.running_mean"
            wm["running_var"] = f"{state_dict_prefix}.bn.running_var"
            wm["eps"] = module.bn.eps
        elif isinstance(module, nn.Linear):
            wm["weight"] = f"{state_dict_prefix}.weight"
            if getattr(module, 'bias', None) is not None:
                wm["bias"] = f"{state_dict_prefix}.bias"
            else:
                wm["bias"] = None
        weight_map[op_name] = wm

    def add_op(name, op_type, inputs, out_shape, params=None, details=None):
        op = {"op": name, "type": op_type, "in": inputs, "out_shape": out_shape}
        if params: op["params"] = params
        if details: op["details"] = details
        graph_schedule.append(op)

    def unroll_downsample(name, module, in_name, in_shape, out_shape):
        curr = in_name
        if hasattr(module, 'encode_lif'):
            add_op(f"{name}.encode_lif", "LIF", [curr], in_shape, {"tau": module.encode_lif.tau, "v_threshold": getattr(module.encode_lif, 'v_threshold', 1.0), "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
            curr = f"{name}.encode_lif_out"
        
        add_op(f"{name}.flatten", "Flatten", [curr], "flatten(0,1)")
        curr = f"{name}.flatten_out"
        
        add_op(f"{name}.encode_conv", "Conv2d", [curr], "TB_merged", get_conv(module.encode_conv))
        map_weight(f"{name}.encode_conv", f"{name}.encode_conv", module.encode_conv)
        curr = f"{name}.encode_conv_out"
        
        add_op(f"{name}.encode_bn", "BatchNorm2d", [curr], "TB_merged", get_bn(module.encode_bn))
        map_weight(f"{name}.encode_bn", f"{name}.encode_bn", module.encode_bn)
        curr = f"{name}.encode_bn_out"
        
        add_op(f"{name}.reshape", "Reshape", [curr], out_shape)
        return f"{name}.reshape_out"

    def unroll_sepconv(name, module, in_name, in_shape, med_shape):
        curr = in_name
        add_op(f"{name}.lif1", "LIF", [curr], in_shape, {"tau": module.lif1.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        curr = f"{name}.lif1_out"
        
        add_op(f"{name}.pwconv1", "Conv2d", [f"{curr}.flatten(0,1)"], "TB_merged", get_conv(module.pwconv1))
        map_weight(f"{name}.pwconv1", f"{name}.pwconv1", module.pwconv1)
        add_op(f"{name}.bn1", "BatchNorm2d", [f"{name}.pwconv1_out"], "TB_merged", get_bn(module.bn1))
        map_weight(f"{name}.bn1", f"{name}.bn1", module.bn1)
        add_op(f"{name}.reshape1", "Reshape", [f"{name}.bn1_out"], med_shape)
        curr = f"{name}.reshape1_out"
        
        add_op(f"{name}.lif2", "LIF", [curr], med_shape, {"tau": module.lif2.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        curr = f"{name}.lif2_out"
        
        add_op(f"{name}.dwconv", "Conv2d", [f"{curr}.flatten(0,1)"], "TB_merged", get_conv(module.dwconv))
        map_weight(f"{name}.dwconv", f"{name}.dwconv", module.dwconv)
        add_op(f"{name}.pwconv2", "Conv2d", [f"{name}.dwconv_out"], "TB_merged", get_conv(module.pwconv2))
        map_weight(f"{name}.pwconv2", f"{name}.pwconv2", module.pwconv2)
        add_op(f"{name}.bn2", "BatchNorm2d", [f"{name}.pwconv2_out"], "TB_merged", get_bn(module.bn2))
        map_weight(f"{name}.bn2", f"{name}.bn2", module.bn2)
        add_op(f"{name}.reshape2", "Reshape", [f"{name}.bn2_out"], in_shape)
        return f"{name}.reshape2_out"

    def unroll_ms_convblock(name, module, in_name, in_shape):
        T, B, C, H, W = eval(in_shape)
        sep_med_shape = f"[{T}, {B}, {C*2}, {H}, {W}]"
        conv_med_shape = f"[{T}, {B}, {C*4}, {H}, {W}]"
        
        curr = in_name
        sep_out = unroll_sepconv(f"{name}.Conv", module.Conv, curr, in_shape, sep_med_shape)
        add_op(f"{name}.add1", "Add", [curr, sep_out], in_shape)
        x_feat = f"{name}.add1_out"
        curr = x_feat
        
        add_op(f"{name}.lif1", "LIF", [curr], in_shape, {"tau": module.lif1.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        curr = f"{name}.lif1_out"
        
        add_op(f"{name}.conv1", "Conv2d", [f"{curr}.flatten(0,1)"], "TB_merged", get_conv(module.conv1))
        map_weight(f"{name}.conv1", f"{name}.conv1", module.conv1)
        add_op(f"{name}.bn1", "BatchNorm2d", [f"{name}.conv1_out"], "TB_merged", get_bn(module.bn1))
        map_weight(f"{name}.bn1", f"{name}.bn1", module.bn1)
        add_op(f"{name}.reshape1", "Reshape", [f"{name}.bn1_out"], conv_med_shape)
        curr = f"{name}.reshape1_out"
        
        add_op(f"{name}.lif2", "LIF", [curr], conv_med_shape, {"tau": module.lif2.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        curr = f"{name}.lif2_out"
        
        add_op(f"{name}.conv2", "Conv2d", [f"{curr}.flatten(0,1)"], "TB_merged", get_conv(module.conv2))
        map_weight(f"{name}.conv2", f"{name}.conv2", module.conv2)
        add_op(f"{name}.bn2", "BatchNorm2d", [f"{name}.conv2_out"], "TB_merged", get_bn(module.bn2))
        map_weight(f"{name}.bn2", f"{name}.bn2", module.bn2)
        add_op(f"{name}.reshape2", "Reshape", [f"{name}.bn2_out"], in_shape)
        
        add_op(f"{name}.add2", "Add", [x_feat, f"{name}.reshape2_out"], in_shape)
        return f"{name}.add2_out"

    def unroll_repconv(name, module, in_name, in_shape):
        T, B, C, H, W = eval(in_shape)
        curr = f"{in_name}.flatten(0,1)"
        body = module.body if hasattr(module, 'body') else module[0].body
        
        add_op(f"{name}.body.0", "Conv2d", [curr], "TB_merged", get_conv(body[0]))
        map_weight(f"{name}.body.0", f"{name}.0.body.0" if isinstance(module, nn.Sequential) else f"{name}.body.0", body[0])
        curr = f"{name}.body.0_out"
        
        pad_params = get_bn(body[1].bn)
        pad_params["pad_pixels"] = 1
        pad_params["bn_padding_formula"] = "pad_value = beta - running_mean * gamma / sqrt(running_var + eps)"
        add_op(f"{name}.body.1", "BNAndPadLayer", [curr], f"[{T*B}, {body[1].bn.num_features}, {H+2}, {W+2}]", pad_params)
        map_weight(f"{name}.body.1", f"{name}.0.body.1" if isinstance(module, nn.Sequential) else f"{name}.body.1", body[1])
        curr = f"{name}.body.1_out"
        
        add_op(f"{name}.body.2.0", "Conv2d_DW", [curr], "TB_merged", get_conv(body[2][0]))
        map_weight(f"{name}.body.2.0", f"{name}.0.body.2.0" if isinstance(module, nn.Sequential) else f"{name}.body.2.0", body[2][0])
        curr = f"{name}.body.2.0_out"
        
        add_op(f"{name}.body.2.1", "Conv2d", [curr], "TB_merged", get_conv(body[2][1]))
        map_weight(f"{name}.body.2.1", f"{name}.0.body.2.1" if isinstance(module, nn.Sequential) else f"{name}.body.2.1", body[2][1])
        curr = f"{name}.body.2.1_out"
        
        add_op(f"{name}.body.2.2", "BatchNorm2d", [curr], "TB_merged", get_bn(body[2][2]))
        map_weight(f"{name}.body.2.2", f"{name}.0.body.2.2" if isinstance(module, nn.Sequential) else f"{name}.body.2.2", body[2][2])
        curr = f"{name}.body.2.2_out"
        
        if isinstance(module, nn.Sequential):
            add_op(f"{name}.outer_bn", "BatchNorm2d", [curr], "TB_merged", get_bn(module[1]))
            map_weight(f"{name}.outer_bn", f"{name}.1", module[1])
            curr = f"{name}.outer_bn_out"
            
        add_op(f"{name}.reshape", "Reshape", [curr], in_shape)
        return f"{name}.reshape_out"

    def unroll_ms_attention(name, module, in_name, in_shape):
        T, B, C, H, W = eval(in_shape)
        curr = in_name
        add_op(f"{name}.head_lif", "LIF", [curr], in_shape, {"tau": module.head_lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        x1 = f"{name}.head_lif_out"
        
        q_out = unroll_repconv(f"{name}.q_conv", module.q_conv, x1, in_shape)
        k_out = unroll_repconv(f"{name}.k_conv", module.k_conv, x1, in_shape)
        v_out = unroll_repconv(f"{name}.v_conv", module.v_conv, x1, in_shape)
        
        add_op(f"{name}.q_lif", "LIF", [q_out], in_shape, {"tau": module.q_lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        add_op(f"{name}.k_lif", "LIF", [k_out], in_shape, {"tau": module.k_lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        add_op(f"{name}.v_lif", "LIF", [v_out], in_shape, {"tau": module.v_lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        
        N = H * W
        num_heads = module.num_heads
        head_dim = C // num_heads
        
        def unfold_qkv(prefix, in_node):
            add_op(f"{prefix}_flatten_spatial", "Flatten", [in_node], f"[{T}, {B}, {C}, {N}]")
            add_op(f"{prefix}_transpose_CN_to_NC", "Transpose", [f"{prefix}_flatten_spatial_out"], f"[{T}, {B}, {N}, {C}]")
            add_op(f"{prefix}_split_heads", "Reshape", [f"{prefix}_transpose_CN_to_NC_out"], f"[{T}, {B}, {N}, {num_heads}, {head_dim}]")
            add_op(f"{prefix}_permute_heads", "Transpose", [f"{prefix}_split_heads_out"], f"[{T}, {B}, {num_heads}, {N}, {head_dim}]")
            return f"{prefix}_permute_heads_out"

        q_final = unfold_qkv(f"{name}.q", f"{name}.q_lif_out")
        k_final = unfold_qkv(f"{name}.k", f"{name}.k_lif_out")
        v_final = unfold_qkv(f"{name}.v", f"{name}.v_lif_out")
        
        add_op(f"{name}.k_transpose", "Transpose", [k_final], f"[{T}, {B}, {num_heads}, {head_dim}, {N}]")
        add_op(f"{name}.kv_matmul", "MatMul", [f"{name}.k_transpose_out", v_final], f"[{T}, {B}, {num_heads}, {head_dim}, {head_dim}]")
        add_op(f"{name}.q_matmul", "MatMul", [q_final, f"{name}.kv_matmul_out"], f"[{T}, {B}, {num_heads}, {N}, {head_dim}]")
        
        add_op(f"{name}.scale", "Mul", [f"{name}.q_matmul_out"], f"[{T}, {B}, {num_heads}, {N}, {head_dim}]", {"value": module.scale})
        
        add_op(f"{name}.out_transpose", "Transpose", [f"{name}.scale_out"], f"[{T}, {B}, {num_heads}, {head_dim}, {N}]")
        add_op(f"{name}.out_reshape", "Reshape", [f"{name}.out_transpose_out"], f"[{T}, {B}, {C}, {N}]")
        
        add_op(f"{name}.attn_lif", "LIF", [f"{name}.out_reshape_out"], f"[{T}, {B}, {C}, {N}]", {"tau": module.attn_lif.tau, "v_threshold": module.attn_lif.v_threshold, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        
        add_op(f"{name}.final_reshape", "Reshape", [f"{name}.attn_lif_out"], in_shape)
        
        proj_out = unroll_repconv(f"{name}.proj_conv", module.proj_conv, f"{name}.final_reshape_out", in_shape)
        return proj_out

    def unroll_ms_mlp(name, module, in_name, in_shape):
        T, B, C, H, W = eval(in_shape)
        N = H * W
        curr = in_name
        
        flatten_shape = f"[{T}, {B}, {C}, {N}]"
        add_op(f"{name}.flatten", "Flatten", [curr], flatten_shape)
        curr = f"{name}.flatten_out"
        
        add_op(f"{name}.fc1_lif", "LIF", [curr], flatten_shape, {"tau": module.fc1_lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        curr = f"{name}.fc1_lif_out"
        
        add_op(f"{name}.fc1_conv", "Conv1d", [f"{curr}.flatten(0,1)"], "TB_merged", get_conv(module.fc1_conv))
        map_weight(f"{name}.fc1_conv", f"{name}.fc1_conv", module.fc1_conv)
        add_op(f"{name}.fc1_bn", "BatchNorm1d", [f"{name}.fc1_conv_out"], "TB_merged", get_bn(module.fc1_bn))
        map_weight(f"{name}.fc1_bn", f"{name}.fc1_bn", module.fc1_bn)
        
        fc1_shape = f"[{T}, {B}, {module.c_hidden}, {N}]"
        add_op(f"{name}.reshape1", "Reshape", [f"{name}.fc1_bn_out"], fc1_shape)
        curr = f"{name}.reshape1_out"
        
        add_op(f"{name}.fc2_lif", "LIF", [curr], fc1_shape, {"tau": module.fc2_lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
        curr = f"{name}.fc2_lif_out"
        
        add_op(f"{name}.fc2_conv", "Conv1d", [f"{curr}.flatten(0,1)"], "TB_merged", get_conv(module.fc2_conv))
        map_weight(f"{name}.fc2_conv", f"{name}.fc2_conv", module.fc2_conv)
        add_op(f"{name}.fc2_bn", "BatchNorm1d", [f"{name}.fc2_conv_out"], "TB_merged", get_bn(module.fc2_bn))
        map_weight(f"{name}.fc2_bn", f"{name}.fc2_bn", module.fc2_bn)
        
        add_op(f"{name}.reshape2", "Reshape", [f"{name}.fc2_bn_out"], in_shape)
        return f"{name}.reshape2_out"

    def unroll_ms_block(name, module, in_name, in_shape):
        curr = in_name
        attn_out = unroll_ms_attention(f"{name}.attn", module.attn, curr, in_shape)
        add_op(f"{name}.add1", "Add", [curr, attn_out], in_shape)
        curr = f"{name}.add1_out"
        
        mlp_out = unroll_ms_mlp(f"{name}.mlp", module.mlp, curr, in_shape)
        
        add_op(f"{name}.add2", "Add", [curr, mlp_out], in_shape)
        return f"{name}.add2_out"

    T_str = "4"
    B_str = "1"
    
    add_op("repeat", "Repeat", ["input"], f"[{T_str}, {B_str}, 3, 224, 224]")
    curr = "repeat_out"
    
    curr = unroll_downsample("downsample1_1", model.downsample1_1, curr, f"[{T_str}, {B_str}, 3, 224, 224]", f"[{T_str}, {B_str}, 64, 112, 112]")
    curr = unroll_ms_convblock("ConvBlock1_1.0", model.ConvBlock1_1[0], curr, f"[{T_str}, {B_str}, 64, 112, 112]")
    
    curr = unroll_downsample("downsample1_2", model.downsample1_2, curr, f"[{T_str}, {B_str}, 64, 112, 112]", f"[{T_str}, {B_str}, 128, 56, 56]")
    curr = unroll_ms_convblock("ConvBlock1_2.0", model.ConvBlock1_2[0], curr, f"[{T_str}, {B_str}, 128, 56, 56]")
    
    curr = unroll_downsample("downsample2", model.downsample2, curr, f"[{T_str}, {B_str}, 128, 56, 56]", f"[{T_str}, {B_str}, 256, 28, 28]")
    curr = unroll_ms_convblock("ConvBlock2_1.0", model.ConvBlock2_1[0], curr, f"[{T_str}, {B_str}, 256, 28, 28]")
    curr = unroll_ms_convblock("ConvBlock2_2.0", model.ConvBlock2_2[0], curr, f"[{T_str}, {B_str}, 256, 28, 28]")
    
    curr = unroll_downsample("downsample3", model.downsample3, curr, f"[{T_str}, {B_str}, 256, 28, 28]", f"[{T_str}, {B_str}, 512, 14, 14]")
    for i in range(6):
        curr = unroll_ms_block(f"block3.{i}", model.block3[i], curr, f"[{T_str}, {B_str}, 512, 14, 14]")
        
    curr = unroll_downsample("downsample4", model.downsample4, curr, f"[{T_str}, {B_str}, 512, 14, 14]", f"[{T_str}, {B_str}, 640, 14, 14]")
    for i in range(2):
        curr = unroll_ms_block(f"block4.{i}", model.block4[i], curr, f"[{T_str}, {B_str}, 640, 14, 14]")
        
    add_op("spatial_mean", "Mean", [curr], f"[{T_str}, {B_str}, 640]", details="flatten(3).mean(3)")
    curr = "spatial_mean_out"
    
    add_op("final_lif", "LIF", [curr], f"[{T_str}, {B_str}, 640]", {"tau": model.lif.tau, "v_threshold": 1.0, "v_reset": 0.0, "detach_reset": True, "per_batch_reset": True})
    curr = "final_lif_out"
    
    add_op("head", "Linear", [curr], f"[{T_str}, {B_str}, 1000]")
    map_weight("head", "head", model.head)
    
    add_op("head_kd", "Linear", [curr], f"[{T_str}, {B_str}, 1000]")
    map_weight("head_kd", "head_kd", model.head_kd)
    
    add_op("time_mean_and_average", "MeanAddScale", ["head_out", "head_kd_out"], f"[{B_str}, 1000]", details="logits = (head_out.mean(0) + head_kd_out.mean(0)) / 2")

    with open("weights/graph_schedule_T4_op_level.json", "w") as f:
        json.dump(graph_schedule, f, indent=4)
    print("Saved weights/graph_schedule_T4_op_level.json")
    
    with open("weights/weight_map_T4.json", "w") as f:
        json.dump(weight_map, f, indent=4)
    print("Saved weights/weight_map_T4.json")

    # Activation trace
    print("Running fine-grained activation trace with monkey patches...")
    activation_trace = {}
    
    def log_tensor(name, out):
        out = out.detach().float()
        activation_trace[name] = {
            "shape": list(out.shape),
            "mean": float(out.mean().item()),
            "std": float(out.std().item()),
            "min": float(out.min().item()),
            "max": float(out.max().item()),
            "sum": float(out.sum().item()),
            "first_16_values": out.flatten()[:16].tolist()
        }

    def get_hook(name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                log_tensor(name, output)
            elif isinstance(output, tuple):
                activation_trace[name] = {
                    "shape": [list(o.shape) if isinstance(o, torch.Tensor) else type(o).__name__ for o in output]
                }
        return hook

    # Hook all operators
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Conv1d, nn.BatchNorm1d, nn.Linear, sj_neuron.MultiStepLIFNode)):
            module.register_forward_hook(get_hook(name))

    # Monkey patch MS_ConvBlock, MS_Block, BNAndPadLayer, MS_Attention_RepConv_qkv_id to log intermediates
    # 1. MS_ConvBlock Add
    orig_convblock_forward = MS_ConvBlock.forward
    def patched_convblock_forward(self, x):
        name = [n for n, m in model.named_modules() if m is self][0]
        x_feat = self.Conv(x) + x
        log_tensor(f"{name}.add1", x_feat)
        
        y = self.lif1(x_feat)
        y = y.flatten(0, 1)
        y = self.bn1(self.conv1(y))
        y = y.reshape(x.shape[0], x.shape[1], -1, x.shape[3], x.shape[4])
        
        y = self.lif2(y)
        y = y.flatten(0, 1)
        y = self.bn2(self.conv2(y))
        y = y.reshape(x.shape[0], x.shape[1], -1, x.shape[3], x.shape[4])
        
        out = y + x_feat
        log_tensor(f"{name}.add2", out)
        return out
    MS_ConvBlock.forward = patched_convblock_forward

    # 2. MS_Block Add
    orig_msblock_forward = MS_Block.forward
    def patched_msblock_forward(self, x):
        name = [n for n, m in model.named_modules() if m is self][0]
        attn_out = self.attn(x)
        x = x + self.drop_path(attn_out)
        log_tensor(f"{name}.add1", x)
        mlp_out = self.mlp(x)
        x = x + self.drop_path(mlp_out)
        log_tensor(f"{name}.add2", x)
        return x
    MS_Block.forward = patched_msblock_forward

    # 3. BNAndPadLayer
    orig_bn_pad_forward = BNAndPadLayer.forward
    def patched_bn_pad_forward(self, x):
        name = [n for n, m in model.named_modules() if m is self][0]
        x = self.bn(x)
        pad_values = (self.bn.bias - self.bn.running_mean * self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)).view(1, -1, 1, 1)
        x = F.pad(x, [self.pad_pixels, self.pad_pixels, self.pad_pixels, self.pad_pixels])
        mask = torch.zeros_like(x)
        mask[:, :, self.pad_pixels:-self.pad_pixels, self.pad_pixels:-self.pad_pixels] = 1
        x = torch.where(mask == 1, x, pad_values)
        log_tensor(f"{name}.padded", x)
        return x
    BNAndPadLayer.forward = patched_bn_pad_forward

    # 4. MS_Attention_RepConv_qkv_id matmul
    orig_attn_forward = MS_Attention_RepConv_qkv_id.forward
    def patched_attn_forward(self, x):
        name = [n for n, m in model.named_modules() if m is self][0]
        x = self.head_lif(x)
        
        T, B, C, H, W = x.shape
        N = H * W

        q = self.q_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)
        k = self.k_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)
        v = self.v_conv(x.flatten(0, 1)).reshape(T, B, C, H, W)

        q = self.q_lif(q)
        k = self.k_lif(k)
        v = self.v_lif(v)
        
        def process_qkv(tensor, prefix):
            t = tensor.flatten(3)
            log_tensor(f"{prefix}_flatten_spatial", t)
            t = t.transpose(-1, -2)
            log_tensor(f"{prefix}_transpose_CN_to_NC", t)
            t = t.reshape(T, B, N, self.num_heads, C // self.num_heads)
            log_tensor(f"{prefix}_split_heads", t)
            t = t.permute(0, 1, 3, 2, 4)
            log_tensor(f"{prefix}_permute_heads", t)
            return t

        if name in ["block3.0.attn", "block4.0.attn"]:
            q_proc = process_qkv(q, f"{name}.q")
            k_proc = process_qkv(k, f"{name}.k")
            v_proc = process_qkv(v, f"{name}.v")
        else:
            q_proc = q.flatten(3).transpose(-1, -2).reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()
            k_proc = k.flatten(3).transpose(-1, -2).reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()
            v_proc = v.flatten(3).transpose(-1, -2).reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_trans = k_proc.transpose(-2, -1)
        if name in ["block3.0.attn", "block4.0.attn"]:
            log_tensor(f"{name}.k_transpose", k_trans)
            
        kv_matmul = k_trans @ v_proc
        if name in ["block3.0.attn", "block4.0.attn"]:
            log_tensor(f"{name}.kv_matmul", kv_matmul)
            
        q_matmul = q_proc @ kv_matmul
        if name in ["block3.0.attn", "block4.0.attn"]:
            log_tensor(f"{name}.q_matmul", q_matmul)
            
        x_att = q_matmul * self.scale
        if name in ["block3.0.attn", "block4.0.attn"]:
            log_tensor(f"{name}.scale", x_att)
            
        out_trans = x_att.transpose(3, 4)
        if name in ["block3.0.attn", "block4.0.attn"]:
            log_tensor(f"{name}.out_transpose", out_trans)
            
        out_reshape = out_trans.reshape(T, B, C, N).contiguous()
        if name in ["block3.0.attn", "block4.0.attn"]:
            log_tensor(f"{name}.out_reshape", out_reshape)

        x_att = self.attn_lif(out_reshape)
        x_att = x_att.reshape(T, B, C, H, W).contiguous()
        x_att = self.proj_conv(x_att.flatten(0, 1)).reshape(T, B, C, H, W)
        return x_att
    MS_Attention_RepConv_qkv_id.forward = patched_attn_forward


    model.T = 4
    for module in model.modules():
        if isinstance(module, sj_neuron.MultiStepLIFNode):
            module.backend = "torch"
            
    from spikingjelly.clock_driven import functional
    functional.reset_net(model)
    
    # Generate and save input
    torch.manual_seed(42)
    dummy_input = torch.randn(1, 3, 224, 224)
    np.save("weights/input.npy", dummy_input.numpy())
    print("Saved weights/input.npy")
    
    with open("weights/input.npy", "rb") as f:
        input_sha256 = hashlib.sha256(f.read()).hexdigest()
        
    with open(pth_path, "rb") as f:
        checkpoint_sha256 = hashlib.sha256(f.read()).hexdigest()
        
    import subprocess
    try:
        commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
    except Exception:
        commit_hash = "unknown"
        
    activation_trace["metadata"] = {
        "model": "metaspikformer_8_512",
        "time_steps": int(T_str),
        "batch_size": int(B_str),
        "kd": True,
        "dtype": "float32",
        "checkpoint_sha256": checkpoint_sha256,
        "code_commit": commit_hash,
        "input_sha256": input_sha256
    }
    
    activation_trace["input"] = {
        "shape": list(dummy_input.shape),
        "mean": float(dummy_input.mean().item()),
        "std": float(dummy_input.std().item()),
        "min": float(dummy_input.min().item()),
        "max": float(dummy_input.max().item()),
        "sum": float(dummy_input.sum().item()),
        "first_16_values": dummy_input.flatten()[:16].tolist(),
        "sha256": input_sha256
    }

    with torch.no_grad():
        out = model(dummy_input)
    
    if isinstance(out, tuple):
        out = sum(out) / len(out)
    activation_trace["final_output"] = {
        "shape": list(out.shape),
        "mean": float(out.mean().item()),
        "std": float(out.std().item()),
        "min": float(out.min().item()),
        "max": float(out.max().item()),
        "sum": float(out.sum().item()),
        "first_16_values": out.flatten()[:16].tolist()
    }

    with open("weights/activation_trace_T4_fine_grained.json", "w") as f:
        json.dump(activation_trace, f, indent=4)
    print("Saved weights/activation_trace_T4_fine_grained.json")

if __name__ == "__main__":
    main()
