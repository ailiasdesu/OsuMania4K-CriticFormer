# CriticFormer 算法优化第一轮：让训练与评估可信

基线：`9bbbcefa47cb9775e59c8b2f6678c8dbffd27edc`。本补丁不改变模型参数形状，主要修正训练信号和评估方法；旧 checkpoint 可作为预热权重，但不能用来证明新划分上的独立泛化。

## 已落实

1. **去掉 Stage 1 遮盖重建的两条答案旁路。** 旧版虽然遮住 states，但 VPC novelty 根据真值计算后又进入重建头；运动学特征也来自完整谱，包含 IOI、LN 等跨帧信息。新版遮盖重建只读融合表示，不读真值条件 novelty；对发生遮盖的样本禁用预计算 kin（不尝试只把被遮盖帧置零，因为其他帧也可能编码遮盖区域）。VPC、正常评分和点评路径仍保留 novelty。主要代价是 Stage 1 遮盖样本不会利用手工运动学；后续可以改成从可见 token 重算特征。
2. **缺音频不再污染 Stage 1 对比学习和跨模态连续性。** 数据加载显式传递 `audio_missing`，不依赖是否返回文本 metadata。InfoNCE 跳过这类行及非有限 bar；评估不能写入训练负样本队列。缺音频仍可用于谱面遮盖建模；本补丁未把所有音频相关训练项改成可选模态。
3. **修正 VPC margin 方向。** 文档目标是 posterior CE 至少比 prior CE 好一个 margin。现在惩罚 `relu(posterior_ce - stopgrad(prior_ce) + margin)`，不让模型通过主动降低 prior 质量来达标。
4. **加按歌曲分组的划分工具。** 合并具有同一 beatmapset / beatmap ID、归一化艺人曲名或相同音频路径的记录，再将整组分配到同一集合，保留原行和标签顺序。只写新文件，不覆盖原清单。匹配是基于元数据的保守近似；尚未对不同路径的同一音频做内容指纹，也可能把同名版本合在一起。

在仓库的 14,703 行 `local_4k_ranked_loved_all_unique_weak_labels.jsonl` 上：
- 原清单 train/val/test = 13,314 / 668 / 721。分组后有 4,243 个连通组，其中 **136 个跨集合**；按单字段统计，88 个 beatmapset、134 个艺人曲名键跨集合（统计互有重叠）。
- 新划分 train/val/test = 13,233 / 735 / 735。按上述键审计，跨集合 136 → 0。这是数据隔离改善，不是质量指标提升。
- 该清单的 14,703 行全部标为 `weak_heuristic_v1`。新划分仍不能把弱标签变成人工评价。

## 验证与复现

在同一 Python 3.12、PyTorch 与 torchaudio 2.5.1 CPU 环境执行：

```sh
python -m pytest -q
python tools/regroup_splits.py data/manifests/local_4k_ranked_loved_all_unique_weak_labels.jsonl
python tools/regroup_splits.py data/manifests/local_4k_ranked_loved_all_unique_weak_labels.jsonl --output data/manifests/local_4k_song_disjoint.jsonl
```

第一条覆盖现有三阶段前向/反传，以及遮盖重建不读真值与原始 kinematics、缺音频行零梯度/不入队、评估不写队列、margin 的梯度方向和分组合并测试。第三条创建新切分；用该清单重新训练基线和改版，再比较。不要把旧划分训练出的 checkpoint 在新划分上跑一遍就视作公平对照。

## 建议的下一轮优先级

1. **做真正的 A/B。** 统一新切分、训练预算、裁剪方式和种子。Stage 1 比较非空音符 Macro-F1（分 Tap / LN 头 / LN 体 / LN 尾）、音频正确/错位/错曲三组的检索 Recall@K、VPC posterior 相对 prior 的真实改善。旧版与新版 loss 计算口径不同，不能直接比较 loss。
2. **验证 VPC 是否真的因果。** 现有 prior 内部虽然右移并用因果卷积，输入却是经过双向编码的 chart 表示，可能已经包含当前或未来信息。先做前缀不变性测试；若失败，从移位的原始可见状态与已知节拍输入另做严格因果支路。先不要把现在的 surprisal 当成严格的信息论评估。
3. **防止相同音频被当作负例。** 切分只修评估泄漏，不修训练队列内部误负例。对歌曲级 InfoNCE 给同一音频或谱集做多正例/负例排除；对小节级则区分同曲不同段的真实错位，保留这些难负例。两类目标不要一刀切。
4. **优化真实点评质量，再扩容。** 用作者没见过的人工标注作盲测。评分报每轴 MAE、Spearman、置信区间覆盖率；异常定位报时间容差下的 F1；点评核验时间戳和证据是否对应实际谱段。先分开弱标注预训练与人工评估；再决定是否调整注意力窗口、加大模型或更换文本解码器。

这里没有跑完整真实语料训练：仓库提供清单和历史报告，未随克隆提供实际谱音频/训练 checkpoint。以上未声称真实评估指标上涨。
