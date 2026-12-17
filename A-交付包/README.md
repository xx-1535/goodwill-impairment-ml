# A-交付包：商誉减值风险预测 · 数据工程与建模

> 成员 A（数据工程 + 建模）交付物。项目规则见 `CLAUDE.md`；任务书见 `docs/task_brief.md`；方法说明见 `docs/evidence_map.md`。

## 结果速览

**样本**：年初商誉 > 0，2016–2023 潜在样本 16,362 个公司-年；剔除金额不可判定 4,008 → **建模样本 12,354 个公司-年、3,047 家公司**，正样本 5,803（**46.97%**）。
**切分**：train 2016–2020（7,450 行）/ val 2021（1,523 行）/ test 2022–2023（3,381 行，正样本率 52.85%）。
**特征**：t−1 对齐 40 个（20 变量 × {t−1 值, t−1..t−3 三年滚动均值}）+ 40 个缺失指示列（对全部特征统一生成）。

| 模型 | val PR-AUC | test PR-AUC | test AUC | test Recall@Top10% | test Lift@Top10% |
|---|---|---|---|---|---|
| LR（balanced，预测基线） | 0.7784 | 0.8041 | 0.7819 | 0.1752 | 1.752 |
| LR（不加权，系数解释用） | 0.7783 | 0.8042 | 0.7825 | 0.1752 | 1.752 |
| **LightGBM（主模型）** | **0.8412** | **0.8220** | **0.8005** | **0.1768** | **1.769** |
| XGBoost（稳健性对照） | 0.8351 | 0.8165 | 0.7978 | 0.1746 | 1.746 |
| LR + SMOTE（敏感性对照） | 0.7794 | 0.8033 | 0.7796 | 0.1757 | 1.758 |

> 主模型按事先规则「val PR-AUC 最高」选为 LightGBM；test 上三模型 PR-AUC 接近（0.804–0.822），未用 test 重新选型。test 随机基线 PR-AUC = 正样本率 0.5285。
> 超参在有限网格内按 val PR-AUC 选择：LR C∈{0.001,0.01,0.1,1,10}；XGB max_depth∈{2,3,4,5}；LGBM num_leaves∈{7,15,31,63}。
>
> **统计稳定性（按公司聚类 Bootstrap，B=1000，95% CI，同一批公司配对重抽样）**：LGBM PR-AUC 0.8220 [0.8017, 0.8433]、AUC 0.8005 [0.7842, 0.8174]；XGB PR-AUC 0.8165 [0.7959, 0.8384]；LR PR-AUC [0.7818, 0.8256]。模型间差值：XGB−LR PR-AUC +0.0125 [+0.0006, +0.0251]、AUC +0.0159 [+0.0057, +0.0260]；LGBM−LR PR-AUC +0.0179 [+0.0064, +0.0301]、AUC +0.0186 [+0.0093, +0.0289]；LGBM−XGB PR-AUC +0.0055 [+0.0000, +0.0112]、AUC +0.0027 [−0.0026, +0.0080]。两个树模型相对 LR 显著，但 LGBM 与 XGB 之间 AUC 差值不显著（含 0）。详见 `outputs/tables/metrics_bootstrap.csv` 与 `reports/A_结果摘要.md`。

**PR 曲线（test，主指标）**

![PR 曲线](outputs/figures/pr_curve_test.png)

**ROC 曲线（test）**

![ROC 曲线](outputs/figures/roc_curve_test.png)

**十分位提升（test：按预测风险从低到高分 10 组，看每组实际减值率）**

![十分位提升](outputs/figures/decile_lift.png)

**时间衰减：t−1 vs t−2（test PR-AUC）**

![时间衰减](outputs/figures/decay_t1_vs_t2.png)

**分年度稳定性（test PR-AUC：2022 vs 2023）**

![分年度](outputs/figures/metrics_by_year.png)

### 消融（test PR-AUC）：财务 → +治理 → +并购（全量）

| 模型 | 财务 | +治理 | +治理+并购 | 治理增量 | 并购增量 |
|---|---|---|---|---|---|
| LR | 0.7958 | 0.8025 | 0.8041 | +0.0067 | +0.0016 |
| XGBoost | 0.8075 | 0.8166 | 0.8165 | +0.0090 | −0.0000 |
| LightGBM | 0.8077 | 0.8180 | 0.8220 | +0.0103 | +0.0040 |

> 结论：治理特征（独董比例、董事会规模、第一大股东持股、审计意见）在财务特征基础上提供稳定小幅增量（test 约 +0.7~1.0 个百分点）；并购/对赌特征在已有治理特征基础上几乎没有额外增量（test 约 ±0.004），不能宣称并购特征显著提升预测能力。全量模型相对财务基线的整体提升主要来自治理特征（宽表见 `outputs/tables/metrics_ablation_wide.csv`）。
>
> **公告日校验**：用 CSMAR 年报实际公告日按决策日（t 年 12 月 31 日）逐条校验，可匹配的 12,172 条（98.53%）中 t−1 年报公告日均早于决策日（晚于 0 条）；标签年度（t 年）年报公告日可匹配 12,203 条中 **0 条在决策日当天或之前披露**（最早在决策日后 20 天、中位 112 天），即决策时减值信息尚未公布；182 条（t−1）/151 条（t 年）未匹配（代码变更），标为未核实并保留（`outputs/tables/announce_date_audit.csv`）。年报公告日仅代表财务特征披露时点，治理/并购变量未逐字段核对。
>
> **敏感性（剔除 `vam_completion`）**：test PR-AUC 变化 LR −0.0012、XGB +0.0002、LGBM −0.0022，变化均 ≤0.007 → 模型不依赖这个高缺失变量（`metrics_sensitivity_vam.csv`）。
>
> **LGBM 学习率敏感性**（0.03 vs 0.05）：最佳迭代 388 vs 177；val PR-AUC 0.8463 vs 0.8412、test PR-AUC 0.8254 vs 0.8220 → 早停轮数少不是明显欠拟合，主设定 0.05 不变（`metrics_lgbm_lr_sensitivity.csv`）。
>
> **未核实样本敏感性**（剔除 t-1 公告日未匹配 182 条后重训）：test PR-AUC 变化 LR −0.0116、XGB +0.0036、LGBM −0.0085，稳健（`metrics_unverified_sensitivity.csv`）。

## 文件导航

| 位置 | 内容 |
|---|---|
| `scripts/` | `00`–`11` 十二个步骤脚本 + `_config.py` + `_io_utils.py` |
| `docs/` | 任务书、数据审计、变量字典、方法说明、给 B/C 的交接说明 |
| `data/interim/`、`data/processed/` | 清洗后面板、建模特征表、公告日校验表（parquet） |
| `outputs/tables/` | 指标表、缺失表、特征清单、审计表（含标签金额审计与公告日校验）、Bootstrap 置信区间、消融宽表、敏感性表、自检结果 |
| `outputs/figures/` | 上面 5 张图 |
| `outputs/models/` | XGB / LGBM / LR(balanced) / LR(不加权) 模型文件 + model_meta.json |
| `outputs/predictions/` | 逐样本预测（各模型 × 变体 × val/test）+ SHAP 输入/背景样本 |
| `reports/` | 结果摘要（给 C）、model card、自检报告 |
| `logs/` | 01–11 运行日志 |
| `tests/` | 冒烟测试 + 独立自检 |
| 根文件 | `CLAUDE.md`、`README.md`、`requirements.txt` |

> 原始表已随仓库提供（`数据/raw data/` 下 10 张原始表 + 年报公告日期表与字段说明），clone 后可直接按下面顺序跑完 `00`→`11`。

## 目录

```
A-交付包/
├─ CLAUDE.md                 项目规则（口径/禁止事项/汇报模板）
├─ requirements.txt          依赖版本锁（Python 3.13）
├─ docs/
│  ├─ task_brief.md          五栏任务书
│  ├─ data_audit.md          审计记录：队友 12 条 + 原始表体检 + 样本框差异 + 标签金额审计
│  ├─ data_dictionary.md     变量字典、公式、缺失假设
│  ├─ evidence_map.md        方法 → 做法 → 实现脚本
│  └─ handoff_to_BC.md       给 B（SHAP/文本接入）与 C（写作表格）的交接
├─ scripts/                  00 环境检查 → 11 未核实样本敏感性，顺序可复跑
├─ data/interim/             panel_base.parquet（全量年度面板）、panel_sample.parquet（样本框）
├─ data/processed/           features_t1/t2*.parquet（建模表：tree 缺失原生 / lr 填补标准化）
├─ outputs/tables/           全部结果表（csv，清单见下）
├─ outputs/figures/          PR/ROC/十分位提升/衰减/分年度 图
├─ outputs/models/           xgb_full_t1.json、lgbm_full_t1.txt、lr_full_t1.joblib、model_meta.json
├─ outputs/predictions/      逐样本预测与 SHAP 输入
├─ reports/                  A_结果摘要.md（给 C）、model_card.md、自检报告.md
├─ tests/test_checks.py      键唯一/行数/无泄漏/切分/预测/消融/公告日 冒烟测试
└─ logs/                     每步运行日志
```

## 复现（Windows，PowerShell / Git Bash）

```bash
cd 小组论文/A-交付包
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/00_env_check.py
.venv/Scripts/python.exe scripts/01_audit_raw.py        # 原始表体检
.venv/Scripts/python.exe scripts/02_build_panel.py      # 清洗+连接+标签(金额审计)+样本框 → panel_base
.venv/Scripts/python.exe scripts/03_make_features.py    # t-1/t-2 对齐特征 → features_t1/t2
.venv/Scripts/python.exe scripts/04_split_preprocess.py # 按年切分 + 训练年拟合缩尾/标准化
.venv/Scripts/python.exe scripts/05_train_models.py     # LR / XGB / LGBM + 消融 + SMOTE
.venv/Scripts/python.exe scripts/06_evaluate.py         # 指标表 + 图 + 主模型选择 + Bootstrap + 消融宽表
.venv/Scripts/python.exe scripts/07_export_for_shap.py  # 交接物
.venv/Scripts/python.exe scripts/08_sensitivity_vam.py   # 敏感性：剔除 vam_completion 后重训
.venv/Scripts/python.exe scripts/09_announce_date_check.py # 年报公告日时点校验
.venv/Scripts/python.exe scripts/10_lgbm_lr_sensitivity.py   # LGBM 学习率敏感性（0.03 vs 0.05）
.venv/Scripts/python.exe scripts/11_unverified_sensitivity.py # 未核实样本敏感性
.venv/Scripts/python.exe tests/test_checks.py           # 冒烟测试（应 ALL PASS）
.venv/Scripts/python.exe tests/selfcheck_independent.py  # 独立自检（原始表重算，应 7/7 PASS）
```

原始表放在 `小组论文/数据/raw data/`（已随仓库提供）。队友的 `数据/panel_clean.csv` 与 `clean_panel.py` 原样保留，未改动。

## 关键设定（详见 CLAUDE.md）

- 标签：商誉减值准备（Category=2，typrep=1）本期增加额**三分类**——正=观察合计>0（含金额部分缺失但观察合计为正）；负=金额完整且合计≤0 或无记录（A1）；金额不可判定（有记录但金额缺失且无法判正负）→ 剔除，不猜 0。
- 样本框：**年初商誉>0**（上年末商誉净额>0，gap==1）→ 建模样本 12354 公司-年，正样本 5803（46.97%）。
- 切分：train 2016–2020 / val 2021 / test 2022–2023（按年，不随机）。
- 对齐：预测 t 年只用 t−1 及更早；3 年滚动 = t−1..t−3（年度序列先 rolling(3, min_samples=3) 再 shift(k)）；决策日 = t 年 12 月 31 日。
- 预处理：缩尾 1%/99% 与 z-score 只在训练年拟合；树模型缺失原生+指示列，LR 训练年中位数+指示列；40 个缺失指示列对全部特征统一生成。
- 主模型：LightGBM（val PR-AUC 最高 0.8412）；test PR-AUC 0.8220，AUC 0.8005；XGB test PR-AUC 0.8165，LR 0.8041。
- 稳定性：按公司聚类的 Bootstrap（B=1000）给出指标与模型差值的 95% CI（`metrics_bootstrap.csv`）。

## 结果表索引（outputs/tables/）

| 文件 | 内容 |
|---|---|
| sample_audit.csv / panel_build_audit.csv | Step1 / Step2 审计数字 |
| goodwill_label_amount_audit.csv / goodwill_label_sensitivity.csv | 标签金额缺失专项审计 + 口径敏感性对照 |
| panel_by_year.csv / split_summary_t1.csv / split_summary_t2.csv | 按年样本、切分汇总 |
| missing_report.csv / feature_missing_t1.csv / feature_missing_t2.csv | 缺失率 |
| feature_list.csv | 40 个特征的分组（financial/governance/ma）与可用时点 |
| preprocess_params_t1.csv / _t2.csv | 训练年缩尾分位、中位数、均值、标准差 |
| model_selection.csv | 全部候选（含消融 3 变体）的 val PR-AUC 与超参 |
| metrics_main.csv / metrics_ablation.csv / metrics_ablation_wide.csv / metrics_decay.csv / metrics_by_year.csv / metrics_bootstrap.csv / metrics_sensitivity_vam.csv / metrics_lgbm_lr_sensitivity.csv / metrics_unverified_sensitivity.csv | 主结果/消融（长表与宽表）/衰减/分年度/聚类 Bootstrap CI/敏感性 |
| coef_lr.csv / coef_lr_unweighted.csv / feature_importance_xgb.csv / feature_importance_lgbm.csv / feature_importance.csv | 可解释性输入（经济解释用不加权 LR 系数） |
| top1_dedup_audit.csv | 第一大股东去重一致性审计 |
| announce_date_audit.csv | 年报公告日时点校验审计 |
| selfcheck_independent.json | 独立自检结果 |
| main_model_choice.json | 主模型选择记录 |
