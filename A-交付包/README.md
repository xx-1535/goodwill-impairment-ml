# A-交付包：商誉减值风险预测 · 数据工程与建模

> 成员 A（数据工程 + 建模）交付物。项目规则见 `CLAUDE.md`；任务书见 `docs/task_brief.md`；方法说明见 `docs/evidence_map.md`。

## 结果速览

**样本**：年初商誉 > 0，2016–2023 潜在样本 16,362 个公司-年；剔除合计行金额为空的 3,989 → **建模样本 12,373 个公司-年**，正样本 5,803（**46.90%**）。
**切分**：train 2016–2020（7,460 行）/ val 2021（1,529 行）/ test 2022–2023（3,384 行，正样本率 52.81%）。
**特征**：t−1 对齐 38 个（19 变量 × {t−1 值, t−1..t−3 三年滚动均值}）+ 38 个缺失指示列（对全部特征统一生成）；`vam_completion` 因缺失当 0 + 披露时点未验证已移除主特征。

| 模型 | val PR-AUC | test PR-AUC | test AUC | test Recall@Top10% | test Lift@Top10% |
|---|---|---|---|---|---|
| LR（balanced，预测基线） | 0.7747 | 0.8026 | 0.7813 | 0.1763 | 1.765 |
| LR（不加权，系数解释用） | 0.7749 | 0.8023 | 0.7798 | 0.1757 | 1.759 |
| **LightGBM（主模型）** | **0.8398** | **0.8188** | **0.7971** | **0.1796** | **1.798** |
| XGBoost（稳健性对照） | 0.8395 | 0.8160 | 0.7928 | 0.1774 | 1.776 |
| LR + SMOTE（敏感性对照） | 0.7740 | 0.8014 | 0.7776 | 0.1752 | 1.754 |

> 主模型按事先规则「val PR-AUC 最高」选为 LightGBM；test 上三模型 PR-AUC 接近（0.803–0.819），未用 test 重新选型。test 随机基线 PR-AUC = 正样本率 0.5281。
> 超参在有限网格内按 val PR-AUC 选择：LR C∈{0.001,0.01,0.1,1,10,100}；XGB max_depth∈{2,3,4,5,6}；LGBM num_leaves∈{7,15,31,63,127}；最大树数 1000、早停 50。其中 XGB 的 max_depth=6 与 LR（不加权）的 C=100 落在网格上界（XGB 的 val 表现可能被低估；LGBM−XGB 差异不显著，主结论不受影响）。
> **验证集复用提示**：2021 验证集同时用于树模型早停、超参选择与 val 指标报告，故 val PR-AUC 偏乐观（尤其树模型）；模型比较与结论以未参与任何选择的 test（2022–2023）为准（val 领先约 6.5pp → test 约 1.6pp）。
> **Recall@Top10% 上限**：test 正样本率 52.81% 时 Top10%（338 个公司-年）最多覆盖 338/1787 = 18.91% 的正样本，主模型 17.96% 已达上限 95%；多 K 值对照见 `outputs/tables/metrics_topk_extended.csv`。
>
> **统计稳定性（按公司聚类 Bootstrap，B=1000，95% CI，同一批公司配对重抽样）**：LGBM PR-AUC 0.8188 [0.7971, 0.8390]、AUC 0.7971 [0.7800, 0.8141]；XGB PR-AUC 0.8160 [0.7945, 0.8361]；LR PR-AUC 0.8026 [0.7800, 0.8245]。模型间差值：LGBM−LR PR-AUC +0.0163 [+0.0040, +0.0276]、AUC +0.0158 [+0.0043, +0.0262]（显著）；XGB−LR PR-AUC +0.0135 [−0.0011, +0.0275]、AUC +0.0115 [−0.0013, +0.0234]（下限 ≈0）；LGBM−XGB PR-AUC +0.0028 [−0.0030, +0.0085]、AUC +0.0043 [−0.0011, +0.0096]（含 0，不显著）。树模型整体优于线性基线，但 LGBM 与 XGB 之间无统计上显著差异。详见 `outputs/tables/metrics_bootstrap.csv` 与 `reports/A_结果摘要.md`。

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
| LR | 0.7957 | 0.8024 | 0.8026 | +0.0067 | +0.0001 |
| XGBoost | 0.8063 | 0.8153 | 0.8160 | +0.0090 | +0.0007 |
| LightGBM | 0.8093 | 0.8145 | 0.8188 | +0.0052 | +0.0043 |

> 结论：治理特征（独董比例、董事会规模、第一大股东持股、审计意见）在财务特征基础上提供稳定小幅增量（test 约 +0.5~0.9 个百分点）；并购/对赌特征在已有治理特征基础上几乎没有额外增量（test 约 +0.0001~+0.0043），不能宣称并购特征显著提升预测能力。全量模型相对财务基线的整体提升主要来自治理特征（宽表见 `outputs/tables/metrics_ablation_wide.csv`）。
>
> **公告日校验**：用 CSMAR 年报实际公告日按决策日（t 年 12 月 31 日）逐条校验，可匹配的 12,191 条（98.53%）中 t−1 年报公告日均早于决策日（晚于 0 条）；标签年度（t 年）年报公告日可匹配 12,222 条中 **0 条在决策日当天或之前披露**（最早在决策日后 20 天、中位 112 天），即决策时减值信息尚未公布；182 条（t−1）/151 条（t 年）未匹配（代码变更），标为未核实并保留（`outputs/tables/announce_date_audit.csv`）。年报公告日仅代表财务特征披露时点，治理/并购变量未逐字段核对。
>
> **敏感性（加回 `vam_completion`）**：主模型已移除该变量；加回后 test PR-AUC 变化 LR −0.0001、XGB +0.0028、LGBM +0.0033，变化均 ≤0.0033 → 主模型不依赖这个高缺失、时点存疑的变量（`metrics_sensitivity_vam.csv`）。
>
> **LGBM 学习率敏感性**（0.03 vs 0.05）：最佳迭代 512 vs 364；val PR-AUC 0.8378 vs 0.8398、test PR-AUC 0.8192 vs 0.8188 → 表现几乎一致，主设定 0.05（事先固定）不变（`metrics_lgbm_lr_sensitivity.csv`）。
>
> **未核实样本敏感性**（剔除 t-1 公告日未核实 182 条后重训，模型输入与主模型一致）：test PR-AUC 变化 LR +0.0010、XGB −0.0008、LGBM −0.0053；LightGBM 与 XGBoost 排序反转（XGB 反超），主模型选择对未核实样本敏感（`metrics_unverified_sensitivity.csv`）。
>
> **时间衰减共同样本对照**（train 仅 2018–2020，剔除 t−2 不可得的 2016/2017 后重训）：test PR-AUC t−1/t−2 = LR 0.8028/0.7931、XGB 0.8124/0.8051、LGBM 0.8210/0.8030 → t−2 仍低于 t−1（低 0.7–1.8pp），衰减结论不是训练年历史数据可得性造成的（`metrics_decay_common_sample.csv`）。
>
> **标签覆盖率/金额分布核查**：商誉表记录覆盖率 2016 年 39.6% → 2023 年 68.4%；2018 年正样本率跳升（33.1%→52.6%）与覆盖率跳升（46.1%→60.1%）同时出现；正样本金额中位数为年初商誉的 16.1%，约 10.5% 的正样本 < 1%。见 `label_coverage_by_year.csv`、`label_positive_amount_distribution.csv` 与 `docs/data_audit.md` §J。

### 补充检验（scripts 15–18）

> **行业特征（15/16）**：从 CSMAR 行业分类表（证监会 2012 版，P0207）按 `ImplementDate ≤ 当年 1 月 1 日` 时点对齐行业（匹配率 98.0%，无记录仅 6 家），构造 3 个 t−1 行业特征：行业 t−1 年减值率、行业 ≤t−2 年合并减值率（更保守版）、公司商誉/总资产相对行业中位数。**门类粒度（首字母，默认主交付）无显著增量**：test PR-AUC 增量 LR −0.0014、XGB −0.0042、LGBM −0.0032，配对聚类 Bootstrap CI 全部含 0（`metrics_industry_main.csv`、`metrics_industry_bootstrap.csv`、`industry_match_audit.csv`）——门类过粗（制造业 C 占约 2/3）。**大类粒度对照（`python scripts/15_industry_features.py 3` + `python scripts/16_train_eval_industry.py cls3`，代码如 C39，593 个行业-年度单元）方向转正**：AUC 增量 LR +0.0072 [+0.0018, +0.0133]、XGB +0.0080 [+0.0015, +0.0150]（显著）、LGBM +0.0020（含 0）；PR-AUC 增量 LR +0.0046、XGB +0.0021、LGBM +0.0014（CI 均含 0）；val 上 LGBM 0.8398→0.8452、XGB 0.8395→0.8423（`metrics_industry_main_cls3.csv`、`metrics_industry_bootstrap_cls3.csv`）。**结论：行业特征在更细的行业大类层面有边际信号（AUC 显著小幅提升），但 PR-AUC 增量仍不显著；写作表述"行业特征在大类层面提供小幅区分度增量，门类层面被已有商誉规模特征吸收"**。
>
> **滚动起点检验（17）**：新切分 train 2016–2019 / val 2020 / **test 2021**（2021 从未参与选型/早停），缩尾/标准化在新训练年重新拟合。test 2021 PR-AUC：LGBM 0.8007 > XGB 0.7931 > LR 0.7693——**模型排序与主结果（2022–2023）完全一致，量级持平**，跨期稳定性成立（`metrics_walkforward.csv`）。
>
> **概率校准（18）**：原始概率已较校准（test ECE：LR 0.035、LGBM 0.046、XGB 0.069，因 scale_pos_weight=1.276 接近 1）。val（2021）拟合 Platt 校准严格单调、PR-AUC 零损失，XGB 小幅改善（Brier 0.1904→0.1896、ECE 0.0687→0.0580），LR/LGBM 基本中性；isotonic 因分段常数产生 ties，PR-AUC 下降 0.015–0.018，排序场景不推荐。**结论：原始分数可用于排序，如需概率口径用 Platt 校准即可（近似零成本）**（`metrics_calibration.csv`、`calibration_reliability.csv`、`outputs/figures/calibration_curve.png`）。

## 文件导航

| 位置 | 内容 |
|---|---|
| `scripts/` | `00`–`18` 十九个步骤脚本 + `_config.py` + `_io_utils.py` |
| `docs/` | 任务书、数据审计、变量字典、方法说明、给 B/C 的交接说明 |
| `data/interim/`、`data/processed/` | 清洗后面板、建模特征表、公告日校验表、行业特征表（parquet） |
| `outputs/tables/` | 指标表、缺失表、特征清单、审计表（含标签金额审计与公告日校验）、Bootstrap 置信区间、消融宽表、敏感性表、行业/滚动起点/校准结果表、自检结果 |
| `outputs/figures/` | 上面 6 张图 |
| `outputs/models/` | XGB / LGBM / LR(balanced) / LR(不加权) 模型文件 + model_meta.json |
| `outputs/predictions/` | 逐样本预测（各模型 × 变体 × val/test，含 fullind / walkforward 预测）+ SHAP 输入/背景样本 |
| `reports/` | 结果摘要（给 C）、model card、自检报告 |
| `logs/` | 01–18 运行日志 |
| `tests/` | 冒烟测试 + 独立自检 |
| 根文件 | `CLAUDE.md`、`README.md`、`requirements.txt` |

> 原始表已随仓库提供（`数据/raw data/` 下 10 张原始表 + 年报公告日期表 + 行业分类表 `上市公司行业分类表/STK_INDUSTRYCLASS.xlsx` 与字段说明），clone 后可直接按下面顺序跑完 `00`→`18`。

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
├─ scripts/                  00 环境检查 → 14 Top-K Recall 扩展，顺序可复跑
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
.venv/Scripts/python.exe scripts/12_label_coverage_check.py   # 标签口径核查（按年覆盖率+正样本金额分布）
.venv/Scripts/python.exe scripts/13_decay_common_sample.py    # 时间衰减共同样本对照（train 2018–2020）
.venv/Scripts/python.exe scripts/14_recall_topk_extended.py   # Top-K Recall 扩展（多 K 值+理论上限）
.venv/Scripts/python.exe scripts/15_industry_features.py      # 行业特征工程（证监会2012版门类，t-1对齐）
.venv/Scripts/python.exe scripts/16_train_eval_industry.py    # 含行业特征训练 + 配对 Bootstrap 增量检验
.venv/Scripts/python.exe scripts/17_walkforward.py            # 滚动起点检验（train 16-19 / val 20 / test 21）
.venv/Scripts/python.exe scripts/18_calibration.py            # 概率校准（Platt vs isotonic，val 拟合 test 评估）
.venv/Scripts/python.exe tests/test_checks.py           # 冒烟测试（应 ALL PASS）
.venv/Scripts/python.exe tests/selfcheck_independent.py  # 独立自检（原始表重算，应 7/7 PASS）
```

原始表放在 `小组论文/数据/raw data/`（已随仓库提供）。队友的 `数据/panel_clean.csv` 与 `clean_panel.py` 原样保留，未改动。

## 关键设定（详见 CLAUDE.md）

- 标签：商誉减值准备（Category=2，typrep=1）只用「合计」行金额**三分类**——正=合计>0；负=合计≤0 或无记录（A1）；合计行为空 → 剔除，不猜 0（不再把合计行与明细行重复相加）。
- 样本框：**年初商誉>0**（上年末商誉净额>0，gap==1）→ 建模样本 12373 公司-年，正样本 5803（46.90%）。
- 切分：train 2016–2020 / val 2021 / test 2022–2023（按年，不随机）。
- 对齐：预测 t 年只用 t−1 及更早；3 年滚动 = t−1..t−3（年度序列先 rolling(3, min_samples=3) 再 shift(k)）；决策日 = t 年 12 月 31 日。
- 预处理：缩尾 1%/99% 与 z-score 只在训练年拟合；树模型缺失原生+指示列，LR 训练年中位数+指示列；38 个缺失指示列对全部特征统一生成。
- 主模型：LightGBM（val PR-AUC 最高 0.8398）；test PR-AUC 0.8188，AUC 0.7971；XGB test PR-AUC 0.8160，LR 0.8026。
- 稳定性：按公司聚类的 Bootstrap（B=1000）给出指标与模型差值的 95% CI（`metrics_bootstrap.csv`）。

## 结果表索引（outputs/tables/）

| 文件 | 内容 |
|---|---|
| sample_audit.csv / panel_build_audit.csv | Step1 / Step2 审计数字 |
| goodwill_label_amount_audit.csv / goodwill_label_sensitivity.csv | 标签合计行专项审计 + 口径敏感性对照 |
| panel_by_year.csv / split_summary_t1.csv / split_summary_t2.csv | 按年样本、切分汇总 |
| missing_report.csv / feature_missing_t1.csv / feature_missing_t2.csv | 缺失率 |
| feature_list.csv | 38 个特征的分组（financial/governance/ma）与可用时点 |
| preprocess_params_t1.csv / _t2.csv | 训练年缩尾分位、中位数、均值、标准差 |
| model_selection.csv | 全部候选（含消融 3 变体）的 val PR-AUC 与超参 |
| metrics_main.csv / metrics_ablation.csv / metrics_ablation_wide.csv / metrics_decay.csv / metrics_by_year.csv / metrics_bootstrap.csv / metrics_sensitivity_vam.csv / metrics_lgbm_lr_sensitivity.csv / metrics_unverified_sensitivity.csv | 主结果/消融（长表与宽表）/衰减/分年度/聚类 Bootstrap CI/敏感性 |
| coef_lr.csv / coef_lr_unweighted.csv / feature_importance_xgb.csv / feature_importance_lgbm.csv / feature_importance.csv | 可解释性输入（经济解释用不加权 LR 系数） |
| top1_dedup_audit.csv | 第一大股东去重一致性审计 |
| announce_date_audit.csv | 年报公告日时点校验审计 |
| metrics_topk_extended.csv | Top-K（5%/10%/20%/30%/50%）recall/precision 与理论召回上限（`scripts/14`） |
| metrics_decay_common_sample.csv | 时间衰减共同样本对照（train 2018–2020，`scripts/13`） |
| label_coverage_by_year.csv / label_positive_amount_distribution.csv | 标签按年覆盖率与正样本金额分布（`scripts/12`） |
| industry_match_audit.csv / preprocess_params_t1_ind.csv | 行业归属匹配审计（按年匹配/兜底/缺失）+ 含行业特征的训练年预处理参数（`scripts/15`） |
| metrics_industry_main.csv / metrics_industry_bootstrap.csv / feature_importance_lgbm_ind.csv | 含行业特征 vs 原全量（三模型）+ 配对聚类 Bootstrap 增量 CI + 含行业 LGBM 重要性（`scripts/16`） |
| metrics_industry_main_cls3.csv / metrics_industry_bootstrap_cls3.csv / industry_match_audit_cls3.csv | 大类粒度（C39 级）行业特征对照：主指标/增量 Bootstrap/匹配审计（`scripts/15 3` + `16 cls3`） |
| metrics_walkforward.csv / walkforward_preprocess_params.csv | 滚动起点检验（train 16–19 / val 20 / test 21）vs 主结果 + 新训练年预处理参数（`scripts/17`） |
| metrics_calibration.csv / calibration_reliability.csv | 概率校准前后 Brier/ECE/PR-AUC（raw / Platt / isotonic）+ 分箱可靠性数据（`scripts/18`） |
| selfcheck_independent.json | 独立自检结果 |
| main_model_choice.json | 主模型选择记录 |
