# 将 warm1 迁移为新版 CriticFormer 的初始权重

源文件：[GitHub Release v0.1-stage1](https://github.com/ailiasdesu/OsuMania4K-CriticFormer/releases/tag/v0.1-stage1) 的 stage1_best_warm1.pt。要先更新仓库到包含 PR #1 和 PR #2 的 main（4bfb818 或相同架构的后续版本）。在仓库根目录、装好该项目依赖的 Python 环境中运行：

    python tools/migrate_warm1.py stage1_best_warm1.pt warm1-vpc-warmstart.pt

脚本校验 Release SHA-256，只安全读取张量与基础 Python 数据。保留原有 587 个张量；用后验的音频部分初始化纯音频头缺失的 5 个张量，并补偿 RMSNorm 输入维度变化。输出是新的权重文件，原文件不改。无需 GPU，输出约 379 MiB。只使用参数和原始配置，不继承 Adam 动量、调度器、旧 loss 状态和训练步数。

实际验证：592/592 张量严格加载；合成输入前向有限，改动当前位置及之后的谱面不会影响该位置及之前的 prior/posterior 预测。纯音频头在合成特征上等价于把旧后验的谱面历史置零（最大 logit 误差约 4.8e-7）；这不是该头在真实音频上的准确率。

**训练配置:** 用迁移后的 checkpoint 自带的 `config` 建模型。当前默认 YAML 与 warm1 有 466 个共有张量的形状不同，不能直接用默认配置运行 `train.py --resume`。若走训练 CLI，先把 checkpoint 中结构配置原样导出成 YAML（例如用 `configs.save_config`），修改训练数据、缓存和输出路径，再显式传 `--config`。可以显式指定新清单与输出目录。应从新的优化器、epoch 0 / step 0 做 Stage 1 短适配；最先训练 VPC（prior / posterior / audio_only）、暂时隔离或重新校准 novelty 投影。之后再逐步解冻，测真实的音频错位/换曲对照和非空音符的 prior、posterior CE。

这不是从权重里追溯或消除旧训练数据泄漏。如果旧 warm1 已见过某些歌曲，即便重新切分，也不能把它们当作从未见过的测试歌曲。对外报告请用旧模型未见过的歌曲或用新隔离划分从头训练。

只实测了 warm1，没有转换 v1 或 structural；不要对它们跳过哈希或结构检查。
