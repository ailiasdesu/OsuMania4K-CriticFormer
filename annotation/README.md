# 人工标注包 v1.0

本目录包含 CriticFormer Stage 3 人工标注的规范、流程、队列、模板和校验工具。

## 文件

    annotation/
      README.md                 本文件
      rubric_zh.md              六维评分、异常、评语规范
      workflow_zh.md            标注、双盲、仲裁、质检、冻结流程
      schema.json               机器可读 JSON Schema
      annotation_template.csv   标注模板，适合 Excel
      annotation_template.jsonl 标注模板，机器格式
      preference_template.jsonl 人工偏好对模板
      queue.csv                 生成的待标注队列（需先生成）
      queue.jsonl               生成的待标注队列（需先生成）
    tools/
      build_annotation_set.py   生成分层/主动学习队列
      validate_annotations.py   校验、汇总、导出 JSONL
      summarize_agreement.py    双标一致性报告

## 快速开始

1. 生成队列：

    python tools/build_annotation_set.py

2. 将 annotation/queue.csv 复制给每个标注员，每人一份。

3. 标注员填写自己的 CSV，只改自己的副本：

    annotations_<annotator>_<batch>.csv

4. 校验一份标注：

    python tools/validate_annotations.py --annotations annotation/annotations_alice_batch01.csv --queue annotation/queue.jsonl

5. 校验并导出标准 JSONL：

    python tools/validate_annotations.py --annotations annotation/annotations_alice_batch01.csv --queue annotation/queue.jsonl --export-jsonl annotation/annotations_alice_batch01.jsonl

6. 双标一致性：

    python tools/summarize_agreement.py --annotations annotation/alice.jsonl annotation/bob.jsonl

## CSV 字段

以下列由标注员填写：

- annotator_id
- Rhythmic_Fidelity
- Structural_Expressiveness
- Playability_Flow
- Creativity_Gimmick
- Rankability
- Consistency
- anomaly_bars
- critique
- confidence
- notes
- flags
- started_at
- finished_at
- duration_sec

分数为 0–10，允许 0.5 分。

anomaly_bars 格式：

    bar_index:severity:tag:note;bar_index:severity:tag:note

示例：

    42:1:overmapped:局部密度略高;57:2:ln_issue:长条与普通 note 冲突

bar_index 从 1 开始。没有异常留空。

## 标注原则

- 只评谱面，不评歌曲和作者。
- 不看模型输出、弱标签或其他标注员结果。
- 每条分数要有证据。
- 不确定就降低 confidence。
- 测试集只用于最终评估，不参与训练。

详细规范见 rubric_zh.md，流程见 workflow_zh.md。

## 生成队列的参数

    python tools/build_annotation_set.py --help

默认：

- 2000 train（其中含 50 pilot；pilot 默认只做校准，最终有效 train 约 1950）
- 200 val
- 200 test
- 固定种子 42

输出会排除已经有完整人工标签的 chart_id（使用 --existing 指定）。
