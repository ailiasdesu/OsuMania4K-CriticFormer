# OsuMania4K-CriticFormer

Industrial multimodal Transformer for evaluating osu!mania 4K Ranked charts:
beat-synchronised audio/chart alignment, dump-aware gated cross-attention,
information-theoretic novelty estimation, calibrated five-axis scoring and
timestamped modding critique generation.

## Migrating the released Stage 1 checkpoint

For the official `stage1_best_warm1.pt`, use
[the warm1 migration tool](docs/warm1_migration.md) before adapting to the
current Stage 1 objectives and causal VPC. It preserves the original weights
and initializes the missing audio-only head. Use the checkpoint's architecture
configuration rather than the default YAML. The migrated file is a warm start,
not a new trained checkpoint.

## Quick start

    cd osu_mania_4k_critic
    python -m pip install -r requirements.txt
    python -m pytest tests/test_end_to_end.py -q

The included test suite builds synthetic charts/audio and exercises all three
training stages (forward, losses, backward, optimizer step) on CPU.

## Architecture

- **Beat grid**: every chart is resampled to a 1/48-beat grid. The grid keeps
  absolute milliseconds and per-step physical deltas, so 150 BPM and 260 BPM
  patterns are not confused. 48 = LCM(1,2,3,4,6,8,12,16,24), so 1/16 snaps to
  3 steps and triplets to 4 steps.
- **Dual-stream audio**: HPSS separates percussive and harmonic waveforms.
  Percussion uses 64 log-mels (max-pooled), 8-band onset envelopes and
  transient derivatives; harmonics use 64 log-mels (mean-pooled), 12 CQT chroma
  and 8 energy/break descriptors. Output: 164 dims per grid step.
- **Chart/kinematics**: 4-column state tokens, metrical phase, 24 hand-engineered
  kinematic features (IOI, jack tension, LN release risk, cross-hand load,
  chord/topology one-hots, BPM/SV/effective velocity).
- **Encoders**: depthwise-separable conv front-end + Conformer/Transformer
  blocks; chart encoder uses 6 layers, Sliding-Window SDPA (W=96), learned
  bar/phrase/section summary tokens, four dilated long-range offsets
  (-384,-192,192,384) and dual-scale RoPE (beat steps + ms). Audio encoders also
  receive learned per-bar summary keys.
- **Attention**: hierarchical sparse attention, complexity approximately
  O(T * (2W + 3 + D)) instead of O(T^2). A learnable per-head physical-ms bias
  reweights local keys by real time distance; W=96 grid steps is not assumed to
  have the same duration at different BPM.
- **TDS (dual-resolution)**: percussive audio stays at full 1/48 resolution;
  harmonic audio and the chart transformer trunk use 2x token downsampling with
  high-resolution conv skips, then upsample back to 1/48 before scoring and
  anomaly heads. This saves compute without moving event timestamps.
- **Recurrent depth**: audio uses 4 unique transformer blocks looped 2x (8
  effective layers); chart uses 6 unique blocks looped 2x (12 effective layers).
  Loop embeddings distinguish iterations; weights are shared. Parameter count is
  36.35M (the TDS patch/fuse projections add ~0.6M).
- **Parameters**: the default local model has 36.35M trainable parameters. The
  optional Qwen2.5-1.5B mode keeps a frozen ~1.5B base and trains only LoRA.
- **Dump-aware fusion**: per-dimension transient gate, onset-anchored
  percussion branch and groove/dump branch with a learned metrical-prior bias.
- **Novelty/VPC**: a chart-prefix prior p(S_t | chart_<t), and an
  audio-conditioned posterior using the same strict chart prefix plus contextual
  audio features. Their target-conditioned likelihood difference is an offline
  novelty diagnostic for Creativity_Gimmick scoring, not a streaming audio metric.
  See [VPC causality and checkpoint notes](docs/vpc_chart_causality.md).
- **Heads**: heteroscedastic attention-pooled scores (mu, log sigma^2) for five
  orthogonal axes, bar anomaly localisation, Perceiver Resampler prefix and a
  local causal/cross-attention critique decoder. Optional mode B swaps in
  Qwen2.5-1.5B-Instruct + LoRA (r=16, alpha=32).

## Corpus layout

    data/
      osu_files/<pack>/<chart>.osu
      audio/<referenced audio files>
      metadata/<chart>.json         # optional labels for stage 3
      cache/                        # auto-created audio feature cache

A metadata JSON may contain:

    {
      "scores": {"Rhythmic_Fidelity": 8.4, "Structural_Expressiveness": 7.9,
                 "Playability_Flow": 8.8, "Creativity_Gimmick": 7.2,
                 "Rankability": 8.1},
      "critique": "Overall text...",
      "modding": [{"time_ms": 75420, "text": "..."}]
    }

Missing audio or labels are handled softly (zero audio / unlabeled defaults) so
self-supervised Stage 1 can run on partially cached corpora.

## Training

    from configs import load_config
    from data.dataset import build_dataloader
    from models.critic_former import build_model
    from training.trainer import CriticFormerTrainer

    cfg = load_config()
    model = build_model(cfg)
    trainer = CriticFormerTrainer(model, cfg)
    for stage, loader in enumerate(
            [build_dataloader(cfg, stage=s) for s in (1, 2, 3)], start=1):
        trainer.train_stage(stage, loader)

Stages:

1. **Self-supervised** InfoNCE (bar audio/chart) + Focal Span-MCM (Poisson spans,
   class weights [0.1, 1.0, 1.2, 0.5, 1.2]) + VPC reconstruction / KL
   + cross-modal continuity regularisation.
2. **Accent & preference** accent hierarchy hinge (W_phys = chord + 0.5*LN-head
   + 0.8*max-jack) + SimPO + gate pseudo-label regularisation + continuity.
3. **Supervised** heteroscedastic Huber/Gaussian-NLL five-axis scores + binary
   focal anomaly detection + label-smoothed critique LM loss + continuity.

**Continuity signal**: for local frame pairs in the same bar, if the percussive/
harmonic audio tokens are similar, the chart tokens are required to be similar.
The loss weight is stage1 0.05, stage2 0.05, stage3 0.02. At inference,
'continuity_score' (0-1) is reported alongside the five scores; it is a
self-supervised diagnostic and does not change the five-axis score vector.

Optimizer is AdamW(beta1=0.9, beta2=0.98, wd=0.05), 5% linear warmup then cosine.
AMP bf16 (fp16 supported with GradScaler), gradient accumulation and gradient
checkpointing enable single 8-12 GB GPU training.

## Critique decoding modes

- Mode A (default): hand-written causal Transformer decoder in models/heads.py.
- Mode B: set model.heads.critique.mode to qwen2.5 and install the optional
  transformers / peft / accelerate packages. The backend lazy-loads
  Qwen2.5-1.5B-Instruct and injects the Perceiver prefix as soft prompts; LoRA
  is attached only to the language base.

## Notes

- All attention goes through torch.nn.functional.scaled_dot_product_attention.
- Long-sequence attention is hierarchical sparse: local W=96 + learned bar /
  phrase / section summaries + dilated phrase offsets, so the cost is linear in
  T and does not need a dense T x T matrix.
- Generated critiques are formatted as [mm:ss:mmm | Dimension] ... and are
  produced from the top-K anomaly windows.

## 大规模训练启动（推荐流程）

仓库新增了三阶段训练入口 train.py。它支持单卡 AMP bf16/fp16、梯度累积、
梯度检查点、断点续训、训练前特征缓存预热，以及分阶段接续训练。

### 1. 准备数据

    data/
      osu_files/          所有 4K Ranked / Loved 谱面，递归扫描
      audio/              谱面 AudioFilename 对应的音频
      metadata/           可选：每张谱面的评分、异常小节、Modding 评论文本
      cache/              自动生成的双流音频与谱面特征缓存

数据量大时建议使用 manifest.jsonl/CSV 显式控制 train/val/test 划分。每个
manifest 记录可以包含 osu_path 或内联 osu_text、audio_path、split，以及
scores / anomaly_labels / critique 标签（也可以放在 metadata 侧车 JSON）。

Stage 1/2 可以完全无标签；Stage 3 需要评分与评论文本（没有评论时 LM 项会被
安全跳过，但仍可训练评分和异常头）。

### 从本地 osu! Songs 构建语料

如果谱面和音频已经由 osu! 客户端下载到本机，不需要重新下载，也不会复制
受版权保护的音频。tools/build_local_corpus.py 会扫描本地 Songs、筛选 native
4K mania 谱面、解析 AudioFilename，并生成引用原文件的 manifest：

    python tools/build_local_corpus.py --songs-root "E:\osu!\Songs" \
        --max-charts 3000 --max-per-set 2

本次已生成：

- data/manifests/local_4k_full_index.jsonl
  - 18,145 张可用 native 4K 谱面，5,124 个 beatmapset，8,393 个唯一音频，
    引用音频约 33.1GB。
- data/manifests/local_4k_core.jsonl
  - 3,000 张训练子集，按音频分组切分：train=2706、val=145、test=149。
- data/manifests/official_mania_ranked_loved_index.json
  - 官方 API 的 8,661 个 Ranked/Loved mania beatmapset、21,702 张 4K 谱面，
    带 status / ranked_date / loved_date / community rating / favourites / playcount。
- data/manifests/local_4k_ranked_loved_full.jsonl
  - 本地库中全部官方确认 Ranked/Loved 谱面：14,931 张（12,881 Ranked +
    2,050 Loved），4,513 个 beatmapset，5,612 个唯一音频，引用音频约 22.4GB；
    train=13,516、val=679、test=736。
- data/manifests/local_4k_ranked_loved_core.jsonl
  - **推荐 6GB 3060 训练清单**：2,551 张 Ranked/Loved 子集，train=2312、
    val=114、test=125。
- data/manifests/local_4k_core_enriched.jsonl / local_4k_full_enriched.jsonl
  - 本地子集与官方状态的完整 join 结果，便于审计。
- data/manifests/README.md
- data/manifests/local_4k_build_report.json / local_4k_ranked_loved_report.json

音频仍指向 E:\osu!\Songs，不复制媒体文件。OAuth client secret 已删除；请在
osu! 账户设置中重置该应用的 secret，因为它在聊天中暴露过。

使用官方 Ranked/Loved 过滤后的训练命令：

    python train.py --precache-only --num-workers 2 \
        --manifest data/manifests/local_4k_ranked_loved_core.jsonl --cache-dir data/cache

    python train.py --stage 1 \
        --manifest data/manifests/local_4k_ranked_loved_core.jsonl --cache-dir data/cache

    python train.py --stage 2 --resume runs/stage1_final.pt \
        --manifest data/manifests/local_4k_ranked_loved_core.jsonl --cache-dir data/cache

注意：官方 API 补的是 Ranked/Loved 状态和社区统计，仍然没有五维人工评分、
逐小节异常真值、Modding 评论标签。Stage 3 需要额外标签源；没有标签时先训练
Stage 1/2，不要用弱标签冒充人工标注。

Stage-3 人工标注模板已生成：

- data/labeling/stage3_annotation_template.csv（2,551 行，五维分数/异常/评语列留空）
- data/labeling/README.md（字段、抽样预算、导入方式）

已按 weak_heuristic_v1 生成 Stage-3 warm-start 标签：

- data/manifests/local_4k_ranked_loved_core_weak_labels.jsonl
  - 2,551 张谱面的五维弱标签、逐小节异常弱标签和中文时间戳评语。
  - 来源：官方社区 rating、收藏/播放量 + 谱面运动学/密度/相位规则 + 规则型异常检测；
    **不是人工真值**，不能当作专家评分对外汇报。
- data/tokenizer_critic_weak/
  - 从弱评语训练的 1,581 词表 BPE tokenizer，供本地手写 Decoder 使用。
- data/manifests/local_4k_weak_labels_report.json
  - 标签均值/标准差和覆盖率。

Stage-3 warm-start 命令（需要先完成 Stage 1/2）：

    python train.py --stage 3 --resume runs/stage2_final.pt         --manifest data/manifests/local_4k_ranked_loved_core_weak_labels.jsonl         --cache-dir data/cache --tokenizer data/tokenizer_critic_weak

后续获得人工标签后，只需替换 manifest 中的 scores/anomaly_labels/critique，并重新训练
Stage 3。

全流程顺序训练入口：

    python tools/run_full_training.py

它会依次执行 Stage 1 -> Stage 2 -> Stage 3，日志写入
runs/full_training/pipeline.log，状态写入 runs/full_training/pipeline_status.json。
音频特征会在首个 epoch 按需提取并写入 data/cache，后续 epoch 直接命中缓存。

### 2. 先预热特征缓存

音频 HPSS、CQT 和 log-mel 是 CPU/GPU 混合计算，第一次遍历语料较慢。
在正式训练前执行一次：

    python train.py --precache-only --num-workers 2

它会遍历 train/val/test 并把 [T,164] 音频特征、[T,4] states、[T,24]
运动学写入 data/cache。训练阶段直接命中缓存，避免每个 epoch 重复提取。

### 3. 分阶段大语料训练

推荐一张 8GB~12GB 消费级显卡这样启动（Stage 1 无标签自监督）：

    python train.py --stage 1 --batch-size 1 --grad-accum-steps 16 \
        --num-workers 4 --amp bf16 --max-seq-len 4096

Stage 1 完成后接续 Stage 2（Accent + SimPO + GateReg，数据会按需生成五类
困难负样本）：

    python train.py --stage 2 --resume runs/stage1_final.pt \
        --batch-size 1 --grad-accum-steps 16 --num-workers 4 --amp bf16

Stage 3 需要标签与评论 tokenizer。本地自研 Decoder（模式 A）需要提供
tokenizer 路径；Qwen 模式会自动使用 Qwen tokenizer：

    python train.py --stage 3 --resume runs/stage2_final.pt \
        --batch-size 1 --grad-accum-steps 8 --max-seq-len 8192 \
        --tokenizer /path/to/tokenizer --amp bf16

一次性跑完三个阶段（适合中小语料或快速跑通）：

    python train.py --stage all --batch-size 1 --grad-accum-steps 16 \
        --num-workers 4 --amp bf16

### RTX 3060 专项优化

train.py 默认 --profile auto，会根据 CUDA 设备名和总显存自动选择：

- 6GB（RTX 3060 Laptop）：rtx3060_6gb，batch=1、grad_accum=16、
  max_seq_len=3584（双分辨率 TDS + 2x 循环 + 连续性损失）、num_workers=12、
  bf16、gradient checkpointing、fused AdamW、TF32、prefetch_factor=3。
- 8GB：rtx3060_8gb，batch=1、grad_accum=16、T=3072、workers=3。
- 12GB（桌面 3060）：rtx3060_12gb，batch=2、grad_accum=8、T=4096、workers=4。
- 可强制指定：--profile rtx3060_6gb / rtx3060_8gb / rtx3060_12gb。

本机实测（RTX 3060 Laptop GPU 6GB，默认 d_model=256 / 4 音频层 / 6 谱面层，
bf16，gradient checkpointing，stage-1）：

- T=2048、batch=1：约 2.0 秒 / micro-step，峰值显存分配约 1.4GB；
- T=4096、batch=1（当前 profile）：约 5–6 秒 / micro-step，实际训练 GPU 占用约
  4.4–5.1GB / 6GB，GPU 大多 90–100%。
- T=4096、batch=1：约 6.0 秒 / micro-step，峰值分配约 2.46GB，
  reserved 约 3.26GB。
- FP16 与 BF16 实测速度接近，BF16 不需要 GradScaler，作为 3060 默认。
- 6GB 上不建议 T=4096 且 batch>=2；用 grad_accum_steps 提升有效 batch。
- 显存有余量时可以尝试 --no-gradient-checkpointing 提速，但 6GB 默认保持开启。

RTX 3060 推荐的完整启动命令（自动 profile）：

    # 1) 预热缓存；只做一次
    python train.py --precache-only --num-workers 2

    # 2) 三阶段接续训练
    python train.py --stage 1
    python train.py --stage 2 --resume runs/stage1_final.pt
    python train.py --stage 3 --resume runs/stage2_final.pt --tokenizer /path/to/tokenizer

如果需要更长上下文（更慢，但 6GB 实测可跑）：

    python train.py --stage 1 --max-seq-len 4096

如果出现 OOM，按顺序降低 max_seq_len、num_workers，并关闭其他 GPU 程序；
不要先砍模型宽度或注意力层：

    python train.py --stage 1 --max-seq-len 1536 --grad-accum-steps 32 --num-workers 0

6GB 显卡建议 Stage 3 使用本地手写 Decoder（模式 A）。Qwen2.5-1.5B + LoRA
请只在量化/4bit 且实测显存足够时启用。整曲推理可以使用 max_seq_len=8192、
eval batch=1 并关闭梯度。6GB 训练当前使用 T=4096；如果 OOM 再回退到 3072/2048。

### 4. 显存与吞吐参数

显存主要由单条序列长度 T、模型宽度 d_model、音频/谱面层数决定。默认
d_model=256、音频 4 层、谱面 6 层、窗口 W=96，序列 attention 是局部的，
整曲 T≈8000 也不会做 O(T²) 全注意力。

- 8 GB：batch_size=1，grad_accum_steps=16，max_seq_len=4096，bf16，
  gradient_checkpointing 开；不要开 Qwen 1.5B 同时训练。
- 12 GB：batch_size=1~2，grad_accum_steps=8~16，max_seq_len=8192，bf16。
- 24 GB：batch_size=4，grad_accum_steps=4，max_seq_len=8192；Qwen 模式建议
  4bit LoRA 并确认显存。
- 有效 batch = batch_size × grad_accum_steps。调大 grad_accum_steps 比强行
  调大 batch_size 更稳。
- 训练中断后可用阶段 checkpoint 恢复：

    python train.py --stage 2 --resume runs/stage2_step500.pt \
        --start-epoch 3 --start-step 500

训练器会恢复 model / optimizer / scheduler / GradScaler / loss 模块 state；
中断时 train.py 也会自动写 stageN_interrupt.pt。

### 5. 输出与监控

    runs/
      stage1_final.pt
      stage1_history.json
      stage2_final.pt
      stage2_history.json
      ...

每个 stage 的 history JSON 含 loss、各子损失、infonce 温度、span mask 比例、
VPC CE/KL、score、anomaly、LM token 数等指标。日志每 log_every 步打印；
save_every_steps 控制中间 checkpoint 频率（默认 500）。

### 6. 适用范围

当前训练器是单进程单卡优先实现，符合原项目 8GB~12GB 单卡目标；多卡 DDP /
FSDP 尚未内置。大规模语料扩展优先通过：特征缓存、num_workers、
grad_accum_steps、bf16、gradient checkpointing、分段 curriculum 做扩展。
