# 五栏任务书 · A 线（数据工程 + 建模）

> 按「目标 / 上下文 / 约束 / 验证 / 输出」五栏编写。

## 目标

基于 `数据/raw data/` 的 10 张 CSMAR 原始表，构造"公司-年度"商誉减值预测面板（样本框=年初商誉>0），在严格时点对齐（预测 t 年只用 t−1 及更早）的前提下完成特征工程、按年切分、预处理、训练 LR/XGBoost/LightGBM 三个模型，并输出 AUC、PR-AUC、Recall@TopDecile 及 t−1 vs t−2 时间衰减、治理/并购特征增量等全部结果表与模型文件，供 B 做 SHAP、供 C 写报告与 PPT。

## 上下文

- **输入文件**（`小组论文/数据/raw data/`，10 张原始表 + 年报公告日期表 `IAR_Rept.xlsx` + CSMAR 字段说明 txt）：
  | 目录 | 表 | 用途 |
  |---|---|---|
  | 资产负债表 | `FS_Combas.csv`（A001220000 商誉净额、A001000000 资产总计、A002000000 负债合计） | 样本框、财务特征 |
  | 利润表 | `FS_Comins.csv`（B001101000 营业收入、B002000000 净利润） | 财务特征 |
  | 现金流量表 | `FS_Comscfi.csv`（D000100000 经营现金流净额） | 财务特征 |
  | 商誉(1) | `FN_FN015.xlsx`（Category=2 减值准备，FN_Fn01503 本期增加） | **标签** |
  | 审计意见类型 | `FIN_Audit.csv`（Audittyp） | 治理特征 `audit` |
  | 独立董事人数 | `CG_ManagerShareSalary.csv`（StatisticalCaliber、IndependentDirectorNumber） | 治理 `indep_dir` |
  | 第一大股东持股 | `BDT_ExcessiveDebt.csv`（LargestHolderRate） | 治理 `top1_hold` |
  | 董事会规模 | `OFDI_GOVERNINFO.csv`（BoardScale） | 治理 `board_size` |
  | 业绩承诺_对赌 | `VAM_PERFORMACT.csv`（Symbol、StockDeliveryDay、CommitPerform、ActPerform） | 并购 `has_vam` / `vam_count` |
  | 并购事件 | `VAM_MergerEvent.xlsx`（EventID、Symbol、FirstDeclareDate） | 并购 `merge_count` |
- **一行代表**：一家公司（6 位证券代码 `firm_id`）× 一个报告年度 `year`（12-31）。
- **标签定义**：`FN_FN015` 中 Category=2（减值准备）且 typrep=1（合并报表）的「本期增加额」，**只用 `FN_Fn01501=="合计"` 行构造**：**正=1**（合计金额>0）；**负=0**（合计金额≤0，或无减值记录=假设 A1）；**未知=剔除**（合计行为空，金额不可判定，不猜作 0、不再与明细行相加）。因原始金额字段空值率高达 59.6% 且 CSMAR 未说明空值=0，且明细行存在「核心/非核心」「其中」等父子重复呈现。潜在样本 16362 剔除合计行为空 3989 后建模样本 12373 / 正样本 5803（46.90%）。
- **数据时点与预测时点**：本文将决策日设定为**报告年度 t 的 12 月 31 日**，在 t 年年度报告披露前，使用截至决策日已披露的 t−1 年及更早年度信息，对 t 年商誉减值确认情况进行**年度风险识别**。区分四个时点：会计年度（t）、决策日（t-12-31）、财务信息公告日（t−1 年报，t 年 3–4 月披露）、标签披露日（t 年年报，t+1 年 2–4 月披露）。已用年报实际公告日逐条校验（`scripts/09_announce_date_check.py`）：可匹配样本中 t−1 年报公告日全部早于决策日、t 年年报公告日全部晚于决策日；少量因代码变更无法匹配公告日的样本标为未核实（见研究局限）。本设计不是"t 年初预测 t 年全年"，也不是"预测 t+1 年减值"。
- **已知数据事实**（来自队友面板 `数据/panel_clean.csv`，18956 行×67 列，3218 家，2015–2023，正样本 29.8%，逐年 14.4%→38.9%→34.9%）：仅作对照，**以原始表重跑为准**。
- 队友审计结论 12 条见 `CLAUDE.md` 第 3 节与 `docs/data_audit.md`。

## 约束

1. **样本框**：年初商誉 > 0（上年末商誉净额 > 0，合并报表、12-31、年报 A 类），修正"期末商誉>0"漏掉年初有商誉的正样本（潜在样本 16362 行，剔除合计行为空 3989 → 建模样本 12373 行 / 5803 正）。
2. **年份切分**：train 2016–2020 / val 2021 / test 2022–2023；2015 不参与训练；不随机切分。
3. **时点对齐**：预测 t 年，X 只用 t−1 及更早；滞后必须 `gap==1` 才有效；3 年滚动 = t−1..t−3（年度序列先 rolling(3, min_samples=3) 再 shift(k)）；增长率分母 > 0；决策日 = t 年 12 月 31 日。
4. **预处理**：1%/99% 缩尾与 z-score 标准化**只在训练年拟合**；缺失：树模型原生+缺失指示，LR 训练集中位数+指示（38 个缺失指示列对全部特征统一生成）；未披露 ≠ 0。
5. **模型**：LR（可解释基线）+ XGB + LGBM 都跑；`scale_pos_weight` 为主；SMOTE 仅作敏感性对照（面板/时序下有泄漏风险，仅作稳健性）；调参/选型只用 val；test 只用一次。
6. **方法与实现对应**：各步骤采用的方法与做法登记在 `docs/evidence_map.md`，脚本头注释写清做法与规则。
7. **数据保护**：`数据/` 下队友文件只读不改；改动/删除任何用户文件前先问。
8. **仓库**：仓库根 `小组论文/`，每步 commit，最终 push 到 https://github.com/xx-1535/goodwill-impairment-ml 。`.venv/`、`__pycache__/` 不入库；原始 10 张表已随仓库提供。
9. **环境**：`A-交付包/.venv` 独立环境，版本锁 `requirements.txt`。
10. **命名**：`firm_id` String 6 位、`year` Int32、面板键 `(firm_id, year)` 唯一、列名小写蛇形。

## 验证

- **键与行数**：`(firm_id, year)` 唯一；连接 `validate="m:1"`；连接前后行数守恒（左表行数不变）；每年样本数/正样本率有表。
- **无泄漏断言**（`tests/`）：
  - 测试数字特征中不存在 t 年及以后列（按列名后缀 `_t1`/`_t2`/`_3yr` 校验）；
  - 缩尾/标准化统计量只来自训练年（scaler 文件记录 train 年份范围）；
  - 切分后 train/val/test 年份集合无交集；
  - 滞后特征仅在 `gap==1` 时非空。
- **样本框**：年初商誉>0 的样本数与正样本数可复现（建模样本 12,373 行 / 正样本 5,803，46.90%；潜在样本 16,362 剔除合计行为空 3,989）；每年行数、正样本数、正样本率记录在 `outputs/tables/panel_by_year.csv` 与 `split_summary_t1.csv`。
- **模型**：每个模型保存后读回可预测；指标可由 `outputs/predictions/*.parquet` 复算；test 指标不由 val 结果推导。
- **可追溯**：每个数字对应 `outputs/tables/` 的文件与 `logs/` 的运行日志；`docs/evidence_map.md` 登记方法→实现脚本。

## 输出

- `A-交付包/data/interim/panel_base.parquet`：清洗后公司-年度面板（当年值 + 标签 + 来源标记）。
- `A-交付包/data/processed/features_t1.parquet`、`features_t2.parquet`：建模用特征表（X 为 t−1 / t−2 对齐）；切分标记 `split` 与 38 个缺失指示列在 `features_t*_tree/lr.parquet` 中。
- `A-交付包/outputs/tables/`：`sample_audit.csv`、`missing_report.csv`、`feature_list.csv`、`panel_by_year.csv`、`split_summary_t1/t2.csv`、`metrics_main.csv`、`metrics_decay.csv`、`metrics_ablation.csv`、`metrics_ablation_wide.csv`、`metrics_by_year.csv`、`metrics_bootstrap.csv`、`metrics_sensitivity_vam.csv`、`metrics_lgbm_lr_sensitivity.csv`、`metrics_unverified_sensitivity.csv`、`coef_lr.csv`、`coef_lr_unweighted.csv`、`feature_importance.csv`、`top1_dedup_audit.csv`、`announce_date_audit.csv`、`goodwill_label_amount_audit.csv`、`goodwill_label_sensitivity.csv`；以及 `data/interim/panel_announce_dates.parquet`、`data/processed/features_t*_tree/lr.parquet`。
- `A-交付包/outputs/figures/`：PR 曲线、ROC、十分位提升、时间衰减对比、分年度指标。
- `A-交付包/outputs/models/`：LR / XGB / LGBM 模型文件 + 预处理对象 + `model_card.json`。
- `A-交付包/outputs/predictions/test_predictions.parquet`：逐样本预测概率（供 B 做 SHAP、C 做表）。
- `A-交付包/reports/A_结果摘要.md`、`model_card.md`、`docs/handoff_to_BC.md`：给 B/C 的交接。
- `A-交付包/README.md`：复现命令与结果索引；Git 提交记录。
