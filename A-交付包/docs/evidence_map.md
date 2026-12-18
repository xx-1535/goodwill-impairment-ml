# 方法说明（方法 → 做法 → 实现脚本）

> 本文件登记各步骤采用的方法、关键做法与对应脚本，便于复核；数值结果见 `outputs/tables/`。

## 1. 数据处理与特征

| 方法 | 做法（一句话） | 实现脚本 |
|---|---|---|
| 读表与类型控制 | 股票代码按字符串 6 位读入（防前导零丢失）；数值由下游显式转 Float64 | 01–14、`_io_utils.py` |
| 数据体检 | 逐表核对行数、完整重复、业务键唯一性、缺失、日期口径与筛选后行数；重复组内第一大股东持股一致性（含空/非空混合）核验并输出 `top1_dedup_audit.csv`；构建脚本去重前加断言 | 01, 02 |
| 缺失处理 | 区分「无记录 / 未披露 / 算不出」；不把未披露当 0；缺失保留；对全部 38 个特征统一生成缺失指示列（结构固定） | 01–04 |
| 标签口径（合计行专项） | 原始金额空值率 59.6%、CSMAR 未说明空值=0、明细含父子重复 → 主口径只用合计行：正=合计>0；负=合计≤0 或无记录；合计行为空 → 剔除（不猜 0、不重复汇总） | 02 |
| 多表连接 | 以 `(firm_id, year)` 为键左连接，`validate="m:1"`，连接前后行数守恒 | 02 |
| 面板与时间对齐 | 联合键唯一；缺期保留缺失；`shift`/`rolling` 按公司分组；年份相邻（`gap==1`）才取滞后；分母 > 0 才算比率 | 02, 03 |
| 时点对齐（防前视偏差） | 预测 t 年只用 t−1 及更早；3 年滚动 = t−1..t−3（先 rolling 再 shift，`min_samples=3`） | 03 |
| 变量构造与统计 | 比率分母 ≤ 0 置空；亏损净利润用 `sign(x)*log1p(|x|)`；有效样本单独计数 | 02, 06 |
| 缩尾 / 标准化 | 1%/99% 缩尾、z-score 标准化，参数只在训练年拟合 | 04 |
| 按时间切分 | train 2016–2020 / val 2021 / test 2022–2023；val 选参、test 只评价一次 | 04, 05 |

## 2. 模型与评估

| 方法 | 做法（一句话） | 实现脚本 |
|---|---|---|
| 逻辑回归（基线） | L2 正则 + `class_weight=balanced`，标准化后拟合，报告系数与边际效应；另训一份 `class_weight=None` 的 LR 专门用于系数/OR 解释 | 05 |
| 决策树 / 集成树 | 以决策树为基学习器的提升模型；树模型原生处理缺失、对量纲不敏感 | 05 |
| XGBoost / LightGBM | 两模型都跑，`scale_pos_weight` 处理类不平衡，val 上按 PR-AUC 早停/选参（有限网格：LR C∈{0.001,0.01,0.1,1,10,100}；XGB max_depth∈{2,3,4,5,6}；LGBM num_leaves∈{7,15,31,63,127}，n_estimators 上限 1000），val 最优者为主模型 | 05 |
| SMOTE 敏感性对照 | 仅在训练集内部过采样，验证/测试集保持原样 | 05 |
| 评估指标 | AUC、PR-AUC（主）、Recall@Top10%、Precision@Top10%、Lift；分年度稳定性；t−1 vs t−2 衰减；特征消融（val/test 宽表） | 06 |
| 稳定性检验 | 按公司（firm_id）聚类的成对 Bootstrap（B=1000）给出 PR-AUC / AUC 及 XGB−LR、LGBM−LR、LGBM−XGB 三组差值的 95% CI（同一批公司配对抽样） | 06 |
| 敏感性分析 | 加回 `vam_completion` 特征及指示列、沿用已选超参重训（主模型不含该变量），比较 PR-AUC 变化 | 08 |
| 公告日时点校验 | 读定期报告年报公告日，按决策日（t 年 12 月 31 日）校验特征所用年报是否已披露（保守排除同日）且标签年度年报尚未披露；未匹配标记不删除 | 09 |
| 学习率敏感性 | 同一 LGBM 结构下 learning_rate 0.03 vs 0.05 对照（早停 50），比较最佳迭代与 val/test PR-AUC | 10 |
| 未核实样本敏感性 | 剔除 t-1 公告日未匹配样本后，用与主模型一致的输入（树模型保留缺失+指示、LR 填补标准化+指示）重新切分 + 重新拟合预处理 + 用已选超参重训，比较 val/test 指标 | 11 |
| 标签覆盖率/金额分布核查 | 按年统计商誉表记录覆盖率、合计行为空占比、无记录占比与可判定正样本率；统计正样本金额 / 年初商誉的分位与小额占比 | 12 |
| 时间衰减共同样本对照 | 训练年限定 2018–2020（剔除 t−2 特征不可得的 2016/2017），沿用已选超参重训 t−1/t−2 模型，比较 val/test PR-AUC | 13 |
| Top-K Recall 扩展 | 读已落盘预测，计算 Top 5%/10%/20%/30%/50% 的 recall/precision 与理论上限 min(1, k/正样本数) | 14 |
| SHAP（成员 B 负责） | 导出测试集特征矩阵与训练集背景样本，供 SHAP 计算 | 07 |
| 文本特征（成员 B 负责） | 词典法 / 零样本 BERT 文本风险特征，按 `(firm_id, year)` merge 接入 | — |

## 3. 外部方法参考

| 方法 | 参考来源 |
|---|---|
| XGBoost | Chen & Guestrin (2016)；官方文档 |
| LightGBM | Ke et al. (2017)；官方文档 |
| SMOTE | Chawla et al. (2002)；imbalanced-learn 文档 |
| SHAP | Lundberg & Lee (2017)；shap 文档 |
| 概率校准（Platt / isotonic） | Platt (1999)；Zadrozny & Elkan (2002)；Niculescu-Mizil & Caruana (2005) |
| 滚动起点检验（walk-forward） | 时间序列/面板预测的标准样本外评估协议（按年重切分，预处理仅用训练年拟合） |
| BERT 零样本分类 | HuggingFace zero-shot pipeline |

## 4. 步骤与脚本对照

| Step | 脚本 | 主要产出 |
|---|---|---|
| 0 环境 | `00_env_check.py` | 依赖与原始表路径检查 |
| 1 审计 | `01_audit_raw.py` | `sample_audit.csv` |
| 2 面板 | `02_build_panel.py` | `panel_base.parquet`、`panel_build_audit.csv` |
| 3 特征 | `03_make_features.py` | `features_t1/t2.parquet`、`feature_list.csv` |
| 4 切分 / 预处理 | `04_split_preprocess.py` | `split_summary`、`preprocess_params`、`features_*_tree/lr` |
| 5 建模 | `05_train_models.py` | 模型文件、逐样本预测、`model_selection.csv` |
| 6 评估 | `06_evaluate.py` | `metrics_*.csv`、`figures` |
| 7 导出 | `07_export_for_shap.py` | `test_predictions`、SHAP 输入 |
| 8 敏感性 | `08_sensitivity_vam.py` | `metrics_sensitivity_vam.csv` |
| 9 公告日校验 | `09_announce_date_check.py` | `announce_date_audit.csv`、`panel_announce_dates.parquet` |
| 10 学习率敏感性 | `10_lgbm_lr_sensitivity.py` | `metrics_lgbm_lr_sensitivity.csv` |
| 11 未核实样本敏感性 | `11_unverified_sensitivity.py` | `metrics_unverified_sensitivity.csv` |
| 12 标签覆盖率核查 | `12_label_coverage_check.py` | `label_coverage_by_year.csv`、`label_positive_amount_distribution.csv` |
| 13 时间衰减共同样本对照 | `13_decay_common_sample.py` | `metrics_decay_common_sample.csv` |
| 14 Top-K Recall 扩展 | `14_recall_topk_extended.py` | `metrics_topk_extended.csv` |
| 15 行业特征工程 | `15_industry_features.py`（可选参数 `3` = 大类粒度，产出 `_cls3` 文件） | `industry_t1_features.parquet`、`features_t1_ind_{tree,lr}.parquet`、`industry_match_audit.csv`、`preprocess_params_t1_ind.csv`（大类对照：同名 `_cls3` 文件） |
| 16 含行业特征训练与评估 | `16_train_eval_industry.py`（参数 `cls3` = 大类粒度） | `metrics_industry_main.csv`、`metrics_industry_bootstrap.csv`、`feature_importance_lgbm_ind.csv`（大类：`*_cls3.csv`） |
| 17 滚动起点检验 | `17_walkforward.py` | `metrics_walkforward.csv`、`walkforward_preprocess_params.csv` |
| 18 概率校准 | `18_calibration.py` | `metrics_calibration.csv`、`calibration_reliability.csv`、`figures/calibration_curve.png` |
