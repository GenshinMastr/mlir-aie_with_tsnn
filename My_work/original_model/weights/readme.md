潜在冲突 1：你的 JSON 里有显式 scale = 0.125

论文在讲 SDSA 时强调：

no softmax and scale

并且说 SDSA-3 中原本用于归一化的 scale s 被并入 spiking neuron 的阈值 s · uth，从而避免显式乘法。

但你的 JSON 里有：

scale = 0.125
attn_lif threshold = 0.5

这从论文理论表述看，确实容易被认为是“显式 scale”。不过从仓库 PyTorch 实现和 checkpoint 对齐看，这是合理的，因为源码实际用了 scale 和 attn_lif 的阈值组合。

你可以这样处理：

若目标是完全复现 PyTorch checkpoint：
    保留 scale = 0.125，attn_lif threshold = 0.5

若目标是贴合论文硬件理论“无显式 scale”：
    可把 scale 折叠进阈值：
    raw_threshold = 0.5 / 0.125 = 4.0
    然后移除乘法 scale

也就是说，这不是功能性冲突，而是实现形式与论文能耗表述的差异。如果你写 NPU 文档，建议标注：

PyTorch-compatible form: out = 0.125 * QS(KS^T VS), threshold = 0.5
Paper-style hardware form: out = QS(KS^T VS), equivalent threshold = 4.0

潜在冲突 2：JSON 里写 MatMul，论文强调 sparse addition / AC

论文强调 Meta-SpikeFormer 的目标是 spike-driven，SDSA 的矩阵乘法可以通过地址化算法转为加法，整体强调 sparse addition / AC，而非普通 MAC。

你的 JSON 写的是：

kv_matmul
q_matmul

这在数学数据流上没问题，但如果 NPU 实现成普通 dense MAC，就会和论文的“低功耗 spike-driven”主张冲突。

建议你在 JSON 或 NPU 设计文档里把这两个算子标注为：

BinarySpikeMatMul / SparseACMatMul

而不是普通：

Dense MatMul / MAC MatMul

因为 q_lif/k_lif/v_lif 输出是 0/1 spike，理论上这些乘法可以退化为条件加法或地址化累加。



这三个 JSON 分别是什么
1. graph_schedule_T4_op_level

这是静态计算图 / 执行流程说明书。

它回答的问题是：

模型每一步做什么？
输入来自哪里？
输出到哪里？
每个算子的类型是什么？
Conv 的 kernel/stride/padding/groups 是什么？
LIF 的 tau/threshold 是什么？
attention 的 reshape / transpose / matmul 顺序是什么？

它不保存具体权重数值，也不保存某次运行的输出值。它相当于你给 NPU 编图时看的“施工图纸”。

例子：

{
  "op": "block3.0.attn.kv_matmul",
  "type": "MatMul",
  "in": [
    "block3.0.attn.k_transpose_out",
    "block3.0.attn.v_permute_heads_out"
  ],
  "out_shape": "[4, 1, 8, 64, 64]"
}

意思是：NPU 这里要执行一个矩阵乘法，输入是转置后的 K 和多头排列后的 V，输出形状是 [4,1,8,64,64]。

2. weight_map_T4

这是权重绑定表。

它回答的问题是：

graph_schedule 里的某个 op，应该使用 pth 里的哪个 tensor？
Conv 用哪个 weight？
有没有 bias？
BN 用哪个 gamma/beta/running_mean/running_var？
head 和 head_kd 分别用哪个 Linear 权重？

它本身也不存权重数值，只存 .pth state_dict 里的 key。真正的数值还在你导出的 .npy / .bin 或原始 .pth 里。

例子：

"block3.0.attn.q_conv.body.2.2": {
  "weight": "block3.0.attn.q_conv.0.body.2.2.weight",
  "bias": "block3.0.attn.q_conv.0.body.2.2.bias",
  "running_mean": "block3.0.attn.q_conv.0.body.2.2.running_mean",
  "running_var": "block3.0.attn.q_conv.0.body.2.2.running_var",
  "eps": 1e-05
}

意思是：图里的 block3.0.attn.q_conv.body.2.2 这个 BN 层，要从 checkpoint 里取这些 BN 参数。

3. activation_trace_T4_fine_grained

这是PyTorch Golden Reference 数值对齐表。

它回答的问题是：

给定固定 input 和固定 checkpoint，PyTorch 每个关键节点应该输出什么？
每个节点 shape 是多少？
mean/std/min/max/sum 是多少？
前 16 个值是什么？
最终 logits 是什么？

它不是模型定义，也不是权重表，而是用来调试 NPU 是否算对的参考结果。

例子：

"block3.0.attn.kv_matmul": {
  "shape": [4, 1, 8, 64, 64],
  "mean": 0.33174896240234375,
  "std": 3.9226598739624023,
  "sum": 43483.0
}

意思是：NPU 跑到这个节点时，如果输入、权重、layout、算子都对，输出的 shape 和统计值应该接近这些数值。

三者之间的关系

可以这样理解：

graph_schedule_T4_op_level
= 怎么算

weight_map_T4
= 用哪些权重算

activation_trace_T4_fine_grained
= 算出来应该长什么样

或者更工程化一点：

graph_schedule + weight_map + pth/npy 权重
        ↓
      NPU 实现
        ↓
和 activation_trace 对齐
你现在这版还要特别注意的几个实现点
1. LIF 不要每个时间步 reset

per_batch_reset: true 的含义是：

每个 input/batch 开始前清空膜电位

不是：

每个 t=0,1,2,3 都清空膜电位

T4 推理里，LIF 的状态必须在 4 个时间步之间延续。只在处理下一张图/下一 batch 前 reset。

2. BNAndPadLayer 不是 zero padding

你现在已经记录了 padded trace，这是非常关键的。NPU 实现时要按：

先 BN
再做 pad
pad 区域填 per-channel pad_value

不是普通 0 padding。

公式是：

pad_value[c] = beta[c] - running_mean[c] * gamma[c] / sqrt(running_var[c] + eps)

这个值是按 channel 广播到边界区域。

3. trace 里的 [4, C, H, W] 是因为 flatten 了 [T,B]

例如：

[4, 512, 14, 14]

在你的设置里实际是：

T = 4
B = 1
T * B = 4

如果以后 batch 变成 2，那这里会变成：

[8, 512, 14, 14]

所以 NPU 内部最好把这类 shape 理解为：

[T*B, C, H, W]
4. 你的 input 是随机 tensor，不是图像预处理结果

这没问题，随机输入非常适合做算子级对齐。但这套 trace 是针对这个随机 input 的，不代表真实图片的输出。

做真实推理时还要另外保证：

RGB
resize/crop
ToTensor
ImageNet normalize
NCHW
float32 或你的量化格式

如果只是验证 NPU 图，继续用这个固定 input 就很好。

最终判断

你现在手里的资料已经可以分成完整闭环：

1. graph_schedule_T4_op_level：NPU 编图依据
2. weight_map_T4：从 pth/npy 取参数的依据
3. activation_trace_T4_fine_grained：逐层对齐依据
4. input sha256：保证输入可复现

下一步就可以从最前面的 downsample1_1 开始，把 NPU 每个节点的输出和 activation_trace 对齐。建议每次只推进一个 block；如果某一层对不上，优先检查 layout、BN fold、BNAndPadLayer、LIF reset 这四类问题。