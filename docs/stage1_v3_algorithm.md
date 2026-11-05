# Stage 1 v3 算法优化设计

目标：把 Stage 1 从“能收敛但表征不够判别”改成可验证的健康音画表示。

当前验证结论：

- bar retrieval top-1 约 5%
- chart retrieval top-1 约 8.7%
- VPC posterior 仅比 prior 好 0.002
- continuity matched 与 shuffled 基本无差
- MCM 稀有类 F1 只有 0.4–0.6

核心问题不是 epoch 不够，而是：

1. 对比学习缺少 projection head 和 hard negatives；
2. chart token 容易整体塌缩；
3. continuity 的目标只约束相似对，没有形成判别边界；
4. VPC 的音频信息太弱；
5. 稀有 LN 状态被空状态淹没。

---

# 1. 总体损失

    L = λ_info * L_info
      + λ_mcm  * L_mcm
      + λ_vpc  * L_vpc
      + λ_cont * L_cont

建议最终权重：

    λ_info = 1.0
    λ_mcm  = 1.0
    λ_vpc  = 0.35
    λ_cont = 0.20

但不要从第一个 step 就全部打开，按 curriculum 逐步加入。

---

# 2. 音画对比学习 L_info

## 2.1 双投影头

不要直接用 encoder 原始 token 算 InfoNCE。

增加：

    audio_proj: Linear(D, P) -> GELU -> Linear(P, P)
    chart_proj: Linear(D, P) -> GELU -> Linear(P, P)

P = 256。

原因：

- encoder 表示和对比空间解耦；
- 避免对比目标直接压扁 encoder；
- 提高 retrieval 判别性。

评估时仍使用原始 encoder 表示，避免 train/eval 不一致。

## 2.2 bar-level + chart-level 联合

bar-level：

    positive: 同一 bar 的 audio/chart
    negative: batch 内其他 bar

chart-level：

    audio_song = masked_mean(audio_bars)
    chart_song = masked_mean(chart_bars)
    positive: 同一首歌
    negative: batch 内其他歌

建议：

    L_info = L_bar + 0.5 * L_song

## 2.3 硬负样本队列

维护两个 detached queue：

    audio_queue: [Q, P]
    chart_queue: [Q, P]

Q = 2048。

每个 step：

1. 当前 batch 正样本照常计算；
2. 从 queue 取 256 个旧样本作为额外 negatives；
3. queue 按动量更新：

    queue = 0.9 * queue + 0.1 * current

这样即使 batch 只有 24，也能看到上千个负样本。

## 2.4 避免假负样本

同一首歌不同时间段不应该被强行当负样本。

队列记录：

    chart_id

同类样本：

- 不参与负样本；
- 或加低权重。

---

# 3. Continuity L_cont

## 3.1 局部连续性

原有：

    w_ij = relu(cos(a_i,a_j) - margin)
    L_pos = w_ij * (1 - cos(c_i,c_j))

保留。

## 3.2 音频不相似负约束

增加：

    w_neg = relu(margin - cos(a_i,a_j))
    L_neg = w_neg * cos(c_i,c_j)

    L_local = L_pos + β * L_neg

β = 0.5。

## 3.3 frame-level 对比

从 batch 中采样最多 256 个有效帧：

    A: [N,P]
    C: [N,P]
    logits = A @ C.T / τ
    L_frame = 0.5 * (CE(logits, labels) + CE(logits.T, labels))

权重 0.3。

## 3.4 VICReg 方差-协方差正则

只做相似性约束会导致 chart token 全部趋同。

增加：

    var_loss = mean(relu(1 - std(C, dim=0)))
    cov = (C_centered.T @ C_centered) / (N - 1)
    cov_loss = sum(off_diagonal(cov)^2) / P

    L_reg = 0.1 * var_loss + 0.01 * cov_loss

作用：

- 保持每个投影维度的方差；
- 降低不同维度的冗余；
- 防止 token collapse。

## 3.5 最终 continuity

    L_cont = L_local
           + 0.3 * L_frame
           + 0.1 * var_loss
           + 0.01 * cov_loss

---

# 4. VPC L_vpc

## 4.1 三个预测头

prior：

    p(S_t | chart(<t))

posterior：

    q(S_t | chart(<t), audio(t))

audio-only：

    r(S_t | audio(t))

## 4.2 损失

    L_vpc = CE_prior
          + CE_posterior
          + 0.5 * CE_audio_only
          + 0.2 * KL(q || p)
          + margin_weight * relu(CE_prior - CE_posterior + margin)

建议：

    margin = 0.02
    margin_weight = 0.5

作用：

- 强制 posterior 至少比 prior 好一个 margin；
- 防止 posterior 直接复制 prior；
- audio-only 头保证音频本身有预测能力。

## 4.3 训练时 prior dropout

训练时以 25% 概率清空 posterior 的 chart hidden：

    posterior = q(audio | no prior)

推理时不 dropout。

---

# 5. Span-MCM L_mcm

## 5.1 类别平衡

状态类别：

    0 empty
    1 tap
    2 LN head
    3 LN body
    4 LN tail

空状态占 95% 以上，必须降权：

    alpha = [0.05, 1.5, 2.5, 0.8, 3.0]

## 5.2 评分指标

不能只看 accuracy。

正式验收：

- macro F1
- 每类 F1
- LN head / tail recall
- empty false positive rate

目标：

    macro F1 >= 0.75
    LN head F1 >= 0.65
    LN tail F1 >= 0.60

---

# 6. Curriculum

## Phase A：对齐先稳定

Epoch 1–2：

    λ_info = 1.0
    λ_mcm  = 1.0
    λ_vpc  = 0.1
    λ_cont = 0.05

只让音画对齐和谱面语法先建立。

## Phase B：加入连续性和 VPC

Epoch 3–4：

    λ_info = 1.0
    λ_mcm  = 1.0
    λ_vpc  = 0.25
    λ_cont = 0.15

## Phase C：完整目标

Epoch 5–6：

    λ_info = 1.0
    λ_mcm  = 1.0
    λ_vpc  = 0.35
    λ_cont = 0.20

这样避免早期 VPC/continuity 把 encoder 带偏。

---

# 7. 训练参数

    d_model = 416
    params  ~99M
    T       = 2048
    batch   = 24
    accum   = 1
    lr      = 2e-4
    warmup  = 2%
    epochs  = 6 / 2 / 2
    grad checkpointing = true

优化器：

    AdamW betas=(0.9,0.98), wd=0.05
    grad clip = 1.0
    bf16
    EMA optional

---

# 8. 验证门槛

Stage 1 不达标就不进入 Stage 2。

硬门槛：

    chart top-1        >= 0.15
    chart top-5        >= 0.40
    bar top-1          >= 0.10
    bar top-5          >= 0.30
    VPC posterior gap  >= 0.01
    VPC KL             >= 0.05
    continuity AUC     >= 0.70
    MCM macro F1       >= 0.75

辅助指标：

    VPC audio-only CE
    matched vs shuffled mean difference
    per-class LN F1

---

# 9. 消融实验

至少做四组：

1. baseline：只有 InfoNCE + MCM
2. + projection head
3. + hard-negative queue
4. + continuity VICReg / frame contrastive
5. + VPC audio-only + margin

每组跑 2 epoch，比较 chart top-1、continuity AUC、VPC gap。

如果 +queue 和 +VICReg 没有提升，就不要进入 6 epoch 长跑。

---

# 10. 当前代码状态

已经实现：

- frame-level contrastive
- continuity negative pairs
- continuity projection heads
- VPC audio-only auxiliary head
- chart-level InfoNCE
- MCM 类别权重恢复

还需要实现：

- InfoNCE projection heads
- hard-negative queue
- VICReg covariance
- VPC posterior margin
- curriculum 权重调度
- chart-level attention pooling

当前最佳 checkpoint：

    stage1_best_warm1.pt

当前租期不再继续训练，下一轮从零跑 v3。
