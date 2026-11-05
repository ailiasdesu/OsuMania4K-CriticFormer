# 人工标注流程 v1.0

本流程用于给 CriticFormer Stage 3 构建人工评分、异常和评语数据，并为 SimPO / DPO 提供偏好对。

目标规模：

- 训练集：约 1,500–2,000 张
- 验证集：约 200 张
- 测试集：约 200 张
- 双标：训练集至少 10%
- 仲裁集：双标中分歧样本
- 金标：20–30 张专家共识样本
- 偏好对：3,000–5,000 对

---

## 0. 角色

- 数据负责人：冻结队列、划分 split、维护版本
- 标注员：独立打分、写评语、标异常
- 仲裁员：处理双标分歧
- 模型负责人：导出标签、SFT / DPO、评测

标注员不得查看模型分数、弱标签、其他标注员结果。

---

## 1. 准备环境

每台标注机需要：

- osu! 客户端或可稳定播放音频的播放器
- 本地谱面文件和音频文件
- 当前队列 CSV
- 标注规范 rubric
- 独立保存的标注结果文件，文件名格式：

    annotations_<annotator>_<batch>.csv

不要直接修改原始队列文件。每个标注员复制一份自己的队列。

---

## 2. 生成候选队列

从 weak-label manifest 生成候选：

    python tools/build_annotation_set.py

默认输出：

    annotation/queue.jsonl
    annotation/queue.csv
    annotation/queue_summary.json

默认抽样：

- 2,000 train
- 200 val
- 200 test
- 其中 50 张 pilot

脚本会做：

- 按 official_status、ranked/loved、community_rating 分层
- 使用弱标签不确定性和异常数量做主动学习排序
- 保留原始 osu_path 和 audio_path 供本地播放
- 固定随机种子，可复现

如果已有模型预测文件，可以传：

    python tools/build_annotation_set.py --predictions path/to/predictions.jsonl

预测文件至少包含：

    {"chart_id": "...", "uncertainty": 0.83}

---

## 3. Pilot 与校准

先从 train 名额中取 50 张做 pilot。pilot 用于校准流程和标注员，默认不进入最终 train，因此最终 train 约 1,950 张；如果希望严格保持 2,000 张 train，可以额外补抽 50 张。

流程：

1. 所有标注员独立标同一批 50 张
2. 开校准会，逐张对照 rubric
3. 计算各维度一致性
4. 对争议最大的 10 张做共识
5. 形成 20–30 张金标
6. 标注员通过后才进入正式批次

通过标准建议：

- 主评分维度平均绝对误差 <= 1.0
- Consistency 平均绝对误差 <= 1.2
- 异常小节重合率可接受
- 评语包含具体证据

未通过则重新校准，不要直接开始大规模标注。

---

## 4. 正式标注

按批次进行，每批约 100–200 张。

每张流程：

1. 打开音频，完整听一遍
2. 用 osu! 试玩或分段检查
3. 标 6 个分数
4. 标异常小节
5. 写 1–3 句评语
6. 填 confidence 和 notes
7. 保存并检查

节奏建议：

- 每张 3–5 分钟
- 每 60–90 分钟休息
- 每天 40–80 张，避免疲劳导致分数漂移
- 每批开始前先标 2 张金标自检

---

## 5. 双盲与仲裁

训练集的 10% 做双盲：

- 两个标注员独立标同一张
- 不互相讨论
- 分数差 <= 1.0 且异常基本一致：取平均
- 分数差 > 1.5 或异常分歧：进入仲裁
- 仲裁员看两份结果和 rubric，给出最终标签

测试集建议 20–30% 双盲，用于估计人工上限。

仲裁记录保留：

- 两份原始标注
- 仲裁结果
- 分歧原因
- 是否修改 rubric

---

## 6. 质量检查

每批完成后运行：

    python tools/validate_annotations.py --annotations annotation/annotations_<name>_<batch>.csv --queue annotation/queue.jsonl

检查：

- 分数范围
- 缺字段
- chart_id 是否存在
- 重复标注
- 异常小节格式
- 评语长度和空评语
- 每维分数分布异常

建议指标：

- 每维均值、标准差
- 标注员间平均绝对差
- 双标 ICC 或 Krippendorff alpha
- 异常小节重合率
- 评语平均长度

人工一致性目标：

- 主评分维度 alpha >= 0.60
- Consistency alpha >= 0.55
- 异常严重度重合率 >= 0.60

低于目标时先修 rubric / 再培训，不要直接喂模型。

---

## 7. 冻结数据

全部完成后：

1. 锁定 annotation 版本号，例如 human_v1
2. 确定 train / val / test，不再改动
3. 测试集不参与任何训练和调参
4. 导出训练格式
5. 保存 queue、原始标注、仲裁、金标、校验报告

目录建议：

    data/human_v1/
      queue.jsonl
      raw/
        annotations_alice_batch01.csv
        annotations_bob_batch01.csv
      adjudicated/
        annotations_adjudicated.jsonl
      gold/
        gold_set.jsonl
      reports/
        validation_report.json
        agreement_report.json
      train.jsonl
      val.jsonl
      test.jsonl

---

## 8. 接入模型训练

人工标签用于 Stage 3，不替代 Stage 1/2。

推荐顺序：

1. 6/2/2 自监督 + 弱标签预训练完成
2. 用人工 train 做 Stage 3 SFT
3. 用人工偏好对做 DPO / SimPO
4. 用人工 val 选 checkpoint
5. 用人工 test 做最终报告

训练时：

- 人工标签权重高于弱标签
- 没有人工标签的维度使用 mask，不要用弱标签硬补
- 一致性维度有真人标签后，训练第六评分头
- 测试集只用于最终评估

Stage 3 人工 SFT 预计只需要：

- 1,500–2,000 张
- 20–40 epoch
- 数小时到一天

不需要重新跑 10/4/6。

---

## 9. 偏好对标注

偏好对用于 SimPO / DPO。

每条样本包含：

    {
      "pair_id": "...",
      "chart_id_a": "...",
      "chart_id_b": "...",
      "winner": "A",
      "margin": 2,
      "reason": "A 的副歌重音和手位更匹配",
      "annotator_id": "..."
    }

构造方式：

- 同曲不同难度/版本
- 真实谱面 vs 合成负样本
- 同模型不同 checkpoint 输出
- 人工改写前后

要求：

- A/B 盲测，随机左右
- 至少 2 人独立判断
- 有明确胜负理由
- 平局单独标记 tie

---

## 10. 交付清单

- 规范：annotation/rubric_zh.md
- 流程：annotation/workflow_zh.md
- Schema：annotation/schema.json
- 队列表：annotation/queue.csv / queue.jsonl
- 标注模板：annotation/annotation_template.csv
- 校验脚本：tools/validate_annotations.py（见 README 实际文件名）
- 汇总报告：validation_report.json
- 仲裁记录
- 金标集
- train / val / test 人工标签

只有以上全部冻结，才进入正式 Stage 3 人工训练。
