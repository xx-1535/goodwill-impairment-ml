# A-交付包：商誉减值风险预测 · 数据工程与建模

> 成员 A（数据工程 + 建模）交付物。项目规则见 `CLAUDE.md`；任务书见 `docs/task_brief.md`；方法说明见 `docs/evidence_map.md`。

## 结果速览

**样本**：年初商誉 > 0，2016–2023 共 16,362 个公司-年、3,047 家公司，正样本 5,803（35.47%）。
**切分**：train 2016–2020（9,368 行）/ val 2021（2,208 行）/ test 2022–2023（4,786 行，正样本率 37.34%）。
**特征**：t−1 对齐 40 个（20 变量 × {t−1 值, t−1..t−3 三年滚动均值}）+ 40 个缺失指示列（对全部特征统一生成）。

| 模型 | val PR-AUC | test PR-AUC | test AUC | test Recall@Top10% | test Lift@Top10% |
|---|---|---|---|---|---|
| LR（balanced，预测基线） | 0.5054 | 0.5383 | 0.6895 | 0.1589 | 1.588 |
| LR（不加权，系数解释用） | 0.5052 | 0.5378 | 0.6888 | 0.1589 | 1.588 |
| **XGBoost（主模型）** | **0.5328** | **0.5429** | **0.6997** | **0.1651** | **1.649** |
| LightGBM | 0.5292 | 0.5386 | 0.6909 | 0.1573 | 1.571 |
| LR + SMOTE（敏感性对照） | 0.5008 | 0.5353 | 0.6881 | 0.1595 | 1.594 |

> 主模型按事先规则「val PR-AUC 最高」选为 XGBoost；test 上三模型 PR-AUC 接近（0.538–0.543），未用 test 重新选型。test 随机基线 PR-AUC = 正样本率 0.3734。
> 超参在有限网格内按 val PR-AUC 选择：LR C∈{0.001,0.01,0.1,1,10}；XGB max_depth∈{2,3,4,5}；LGBM num_leaves∈{7,15,31,63}。
>
> **统计稳定性（按公司聚类 Bootstrap，B=1000，95% CI）**：XGB PR-AUC 0.5429 [0.5130, 0.5710]、AUC 0.6997 [0.6820, 0.7162]；LR PR-AUC [0.5079, 0.5675]；XGB−LR 的 PR-AUC 差 +0.0047 [−0.0101, +0.0198]（含 0，不显著），AUC 差 +0.0102 [+0.0016, +0.0181]。详见 `outputs/tables/metrics_bootstrap.csv` 与 `reports/A_结果摘要.md`。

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

### 消融（test PR-AUC）：财务 → +治理 → +并购

| 模型 | 财务 | +治理 | +并购 |
|---|---|---|---|
| LR | 0.5282 | 0.5337 | **0.5383** |
| XGBoost | 0.5271 | 0.5374 | **0.5429** |
| LightGBM | 0.5266 | 0.5298 | **0.5386** |

> 结论：test 上三模型均单调小幅上升（+1.0~1.6 个百分点），但验证集不一致：+治理一步在 XGB（0.5219 vs 0.5241）、LGBM（0.5051 vs 0.5079）上略降，LR 的 +并购增量小于 +治理。稳妥写法：并购特征增量 val/test 同向为正，治理特征增量只在 test 为正、val 树模型略负，存在样本依赖性（宽表见 `outputs/tables/metrics_ablation_wide.csv`）。
>
> **公告日校验**：用 CSMAR 年报实际公告日按决策日（t 年 12 月 31 日）逐条校验，可匹配的 16,177 条（98.87%）中 t−1 年报公告日均早于决策日（晚于 0 条）；标签年度（t 年）年报公告日可匹配 16,211 条中 **0 条在决策日当天或之前披露**（最早在决策日后 17 天、中位 112 天），即决策时减值信息尚未公布；185 条（t−1）/151 条（t 年）未匹配（代码变更），标为未核实并保留（`outputs/tables/announce_date_audit.csv`）。
>
> **敏感性（剔除 `vam_completion`）**：test PR-AUC 变化 LR +0.0005、XGB +0.0003、LGBM −0.0058，变化均 ≤0.007 → 模型不依赖这个缺失 91.7% 的变量（`metrics_sensitivity_vam.csv`）。
>
> **LGBM 学习率敏感性**（0.03 vs 0.05）：最佳迭代 26 vs 20；val PR-AUC 0.5237 vs 0.5292、test PR-AUC 0.5413 vs 0.5386 → 早停轮数少不是明显欠拟合，主设定 0.05 不变（`metrics_lgbm_lr_sensitivity.csv`）。

## 文件导航（仓库共 150 个跟踪文件；`A-交付包/` 内 123 个，下表）

| 位置 | 数量 | 内容 |
|---|---|---|
| `scripts/` | 13 | `00`–`10` 十一个步骤脚本 + `_config.py` + `_io_utils.py` |
| `docs/` | 5 | 任务书、数据审计、变量字典、方法说明、给 B/C 的交接说明 |
| `data/interim/`、`data/processed/` | 9 | 清洗后面板、建模特征表、公告日校验表（parquet） |
| `outputs/tables/` | 29 | 指标表、缺失表、特征清单、审计表（含公告日校验）、Bootstrap 置信区间、消融宽表、敏感性表、自检结果 |
| `outputs/figures/` | 5 | 上面 5 张图 |
| `outputs/models/` | 5 | XGB / LGBM / LR(balanced) / LR(不加权) 模型文件 + model_meta.json |
| `outputs/predictions/` | 39 | 逐样本预测（各模型 × 变体 × val/test）+ SHAP 输入/背景样本 |
| `reports/` | 3 | 结果摘要（给 C）、model card、自检报告 |
| `logs/` | 10 | 01–10 运行日志 |
| `tests/` | 2 | 冒烟测试 + 独立自检 |
| 根文件 | 3 | `CLAUDE.md`、`README.md`、`requirements.txt` |

> 其余 27 个为仓库根目录文件：`.gitignore`、`README.md`、`项目操作通俗解释.md`、`数据/clean_panel.py`、`数据/panel_clean.csv`，以及 `数据/raw data/` 下的 10 张原始表 + 年报公告日期表与字段说明（22 个文件，约 80 MB）。
> 原始表已随仓库提供，clone 后可直接按下面顺序跑完 `00`→`07`。

## 目录

```
A-交付包/
├─ CLAUDE.md                 项目规则（口径/禁止事项/汇报模板）
├─ requirements.txt          依赖版本锁（Python 3.13）
├─ docs/
│  ├─ task_brief.md          五栏任务书
│  ├─ data_audit.md          审计记录：队友 12 条 + 原始表体检 + 样本框差异
│  ├─ data_dictionary.md     变量字典、公式、缺失假设
│  ├─ evidence_map.md        方法 → 做法 → 实现脚本
│  └─ handoff_to_BC.md       给 B（SHAP/文本接入）与 C（写作表格）的交接
├─ scripts/                  00 环境检查 → 10 学习率敏感性，顺序可复跑
├─ data/interim/             panel_base.parquet（全量年度面板）、panel_sample.parquet（样本框）
├─ data/processed/           features_t1/t2*.parquet（建模表：tree 缺失原生 / lr 填补标准化）
├─ outputs/tables/           全部结果表（csv，清单见下）
├─ outputs/figures/          PR/ROC/十分位提升/衰减/分年度 图
├─ outputs/models/           xgb_full_t1.json、lgbm_full_t1.txt、lr_full_t1.joblib、model_meta.json
├─ outputs/predictions/      逐样本预测与 SHAP 输入
├─ reports/                  A_结果摘要.md（给 C）、model_card.md、自检报告.md
├─ tests/test_checks.py      键唯一/行数/无泄漏/切分/预测 冒烟测试
└─ logs/                     每步运行日志
```

## 复现（Windows，PowerShell / Git Bash）

```bash
cd 小组论文/A-交付包
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/00_env_check.py
.venv/Scripts/python.exe scripts/01_audit_raw.py        # 原始表体检
.venv/Scripts/python.exe scripts/02_build_panel.py      # 清洗+连接+标签+样本框 → panel_base
.venv/Scripts/python.exe scripts/03_make_features.py    # t-1/t-2 对齐特征 → features_t1/t2
.venv/Scripts/python.exe scripts/04_split_preprocess.py # 按年切分 + 训练年拟合缩尾/标准化
.venv/Scripts/python.exe scripts/05_train_models.py     # LR / XGB / LGBM + 消融 + SMOTE
.venv/Scripts/python.exe scripts/06_evaluate.py         # 指标表 + 图 + 主模型选择
.venv/Scripts/python.exe scripts/07_export_for_shap.py  # 交接物
.venv/Scripts/python.exe scripts/08_sensitivity_vam.py   # 敏感性：剔除 vam_completion 后重训
.venv/Scripts/python.exe scripts/09_announce_date_check.py # 年报公告日时点校验
.venv/Scripts/python.exe scripts/10_lgbm_lr_sensitivity.py   # LGBM 学习率敏感性（0.03 vs 0.05）
.venv/Scripts/python.exe tests/test_checks.py           # 冒烟测试（应 ALL PASS）
.venv/Scripts/python.exe tests/selfcheck_independent.py  # 独立自检（原始表重算，应 7/7 PASS）
```

原始表放在 `小组论文/数据/raw data/`（已随仓库提供）。队友的 `数据/panel_clean.csv` 与 `clean_panel.py` 原样保留，未改动。

## 关键设定（详见 CLAUDE.md）

- 标签：商誉减值准备（Category=2，typrep=1）本期增加>0 → 1。
- 样本框：**年初商誉>0**（上年末商誉净额>0，gap==1）→ 16362 公司-年，正样本 5803（35.47%）。
- 切分：train 2016–2020 / val 2021 / test 2022–2023（按年，不随机）。
- 对齐：预测 t 年只用 t−1 及更早；3 年滚动 = t−1..t−3（年度序列先 rolling(3, min_samples=3) 再 shift(k)）。
- 预处理：缩尾 1%/99% 与 z-score 只在训练年拟合；树模型缺失原生+指示列，LR 训练年中位数+指示列；40 个缺失指示列对全部特征统一生成。
- 主模型：XGBoost（val PR-AUC 最高 0.5328）；test PR-AUC 0.5429，AUC 0.6997；LR test PR-AUC 0.5383，LGBM 0.5386。
- 稳定性：按公司聚类的 Bootstrap（B=1000）给出指标与模型差值的 95% CI（`metrics_bootstrap.csv`）。

## 结果表索引（outputs/tables/）

| 文件 | 内容 |
|---|---|
| sample_audit.csv / panel_build_audit.csv | Step1 / Step3 审计数字 |
| panel_by_year.csv / split_summary_t1.csv / split_summary_t2.csv | 按年样本、切分汇总 |
| missing_report.csv / feature_missing_t1.csv / feature_missing_t2.csv | 缺失率 |
| feature_list.csv | 40 个特征的分组（financial/governance/ma）与可用时点 |
| preprocess_params_t1.csv / _t2.csv | 训练年缩尾分位、中位数、均值、标准差 |
| model_selection.csv | 全部候选（含消融 3 变体）的 val PR-AUC 与超参 |
| metrics_main.csv / metrics_ablation.csv / metrics_ablation_wide.csv / metrics_decay.csv / metrics_by_year.csv / metrics_bootstrap.csv / metrics_sensitivity_vam.csv | 主结果/消融（长表与宽表）/衰减/分年度/聚类 Bootstrap CI/剔除 VAM 完成率敏感性 |
| coef_lr.csv / coef_lr_unweighted.csv / feature_importance_xgb.csv / feature_importance_lgbm.csv / feature_importance.csv | 可解释性输入（经济解释用不加权 LR 系数） |
| top1_dedup_audit.csv | 第一大股东去重一致性审计 |
| main_model_choice.json | 主模型选择记录 |
