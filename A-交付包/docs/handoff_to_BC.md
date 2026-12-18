# 交接说明（给 B / C）

## 给 B：SHAP 与文本特征接入

**可直接用的文件**
| 用途 | 文件 | 说明 |
|---|---|---|
| 主模型（LightGBM） | `outputs/models/lgbm_full_t1.txt` | 因路径含中文用 `model_to_string()` 写出；读取：`lgb.Booster(model_str=open(path,encoding='utf-8').read())` |
| 稳健性对照（XGBoost） | `outputs/models/xgb_full_t1.json` | 用 `xgboost.XGBClassifier().load_model(path)` 加载 |
| 基线（LR） | `outputs/models/lr_full_t1.joblib` | `joblib.load`；输入必须是 `features_t1_lr.parquet` 的标准化列（列顺序见模型特征） |
| SHAP 输入矩阵 | `outputs/predictions/shap_input_t1_tree.parquet` | test 行（3384）× (firm_id, year, label, split + 38 特征 + 38 缺失指示)；含 NaN，XGB/LGBM 原生支持 |
| 背景样本 | `outputs/predictions/shap_background_t1_tree.parquet` | train 随机 200 行的特征矩阵（不含 id） |
| 逐样本预测 | `outputs/predictions/test_predictions.parquet` | `firm_id, year, label, prob_lr, prob_xgb, prob_lgbm, prob_main` |
| 特征分组 | `outputs/tables/feature_list.csv` | `feature, group(financial/governance/ma), source_var, kind(lag1/roll3), available`；做"治理组/文本组边际贡献"时按 group 汇总 SHAP 值 |
| 重要性（备用对比） | `outputs/tables/feature_importance.csv` | xgb 与 lgbm 的 gain/weight 重要性并排 |

**注意**
- 模型在 `features_t1_tree.parquet` 的列顺序上训练；喂给 SHAP 时列名与顺序须与 `shap_input_t1_tree.parquet` 一致（去掉 `firm_id/year/label/split` 后的 76 列，即 38 特征 + 38 缺失指示）。
- 文本特征接入方式：B 产出 `(firm_id, year)` 唯一的文本特征表（如 `goodwill_text_risk`、`neg_tone`、`uncertainty`），与 `features_t1.parquet` 按 `(firm_id, year)` left join（`validate="m:1"`）后，用 `03`/`04` 同一套训练年缩尾/标准化规则重跑 `04`→`05`→`06` 即可得到"含文本"模型；文本特征同样必须只用 t−1 及更早披露的年报。
- SHAP 重点看：商誉规模类特征（`gw_na_t1_3yr`、`gw_ta_t1_3yr`、`ln_goodwill_t1(_3yr)`）与缺失指示列（`audit_t1_3yr_isna` 等）见 `reports/A_结果摘要.md` §6。

## 给 C：写作可直接引用的表

| 报告表/图 | 文件 |
|---|---|
| 样本与切分 | `outputs/tables/split_summary_t1.csv`、`panel_by_year.csv`、`panel_build_audit.csv` |
| 描述/缺失 | `outputs/tables/missing_report.csv`、`feature_missing_t1.csv` |
| 特征清单 | `outputs/tables/feature_list.csv` |
| 主结果 | `outputs/tables/metrics_main.csv` |
| 消融（财务/治理/并购） | `outputs/tables/metrics_ablation.csv` |
| 时间衰减 | `outputs/tables/metrics_decay.csv` |
| 分年度 | `outputs/tables/metrics_by_year.csv` |
| 稳定性（Bootstrap 95% CI，B=1000） | `outputs/tables/metrics_bootstrap.csv` |
| LGBM 学习率敏感性 | `outputs/tables/metrics_lgbm_lr_sensitivity.csv` |
| 消融（val/test 宽表，含边际增量） | `outputs/tables/metrics_ablation_wide.csv` |
| 敏感性（加回 vam_completion） | `outputs/tables/metrics_sensitivity_vam.csv` |
| 未核实样本敏感性 | `outputs/tables/metrics_unverified_sensitivity.csv` |
| 时间衰减共同样本对照（train 2018–2020） | `outputs/tables/metrics_decay_common_sample.csv` |
| Top-K Recall 扩展（多 K 值 + 理论上限） | `outputs/tables/metrics_topk_extended.csv` |
| 标签按年覆盖率 | `outputs/tables/label_coverage_by_year.csv` |
| 正样本金额分布（占年初商誉） | `outputs/tables/label_positive_amount_distribution.csv` |
| 标签合计行金额审计 | `outputs/tables/goodwill_label_amount_audit.csv`、`goodwill_label_composition_audit.csv`、`goodwill_label_sensitivity.csv` |
| 正样本构成审计 | `outputs/tables/goodwill_positive_by_year.csv` |
| 标签选择偏差对比 | `outputs/tables/goodwill_label_selection_bias.csv` |
| 不加权 LR 系数（经济解释） | `outputs/tables/coef_lr_unweighted.csv` |
| 第一大股东去重审计 | `outputs/tables/top1_dedup_audit.csv` |
| LR 系数 | `outputs/tables/coef_lr.csv` |
| 特征重要性 | `outputs/tables/feature_importance_xgb.csv`、`feature_importance_lgbm.csv` |
| 图 | `outputs/figures/pr_curve_test.png`、`roc_curve_test.png`、`decile_lift.png`、`decay_t1_vs_t2.png`、`metrics_by_year.png` |
| 文字可直接抄 | `reports/A_结果摘要.md` |
| 审计与口径 | `docs/data_audit.md`、`docs/data_dictionary.md` |

**写作必带的三句话**：① 样本框=年初商誉>0，建模样本 12373 公司-年/5803 正样本（46.90%，剔除合计行为空 3989）；② 切分按年 2016–2020 / 2021 / 2022–2023，缩尾标准化只拟合训练年；③ 所有特征只用 t−1 及更早信息（t−2 表用于衰减对比），决策日为 t 年 12 月 31 日，已按年报实际公告日校验：t−1 年报告均已披露、t 年年报尚未披露（少量代码变更未匹配标为未核实）。**主模型为 LightGBM（val PR-AUC 0.8398、test PR-AUC 0.8188），非 XGBoost。** 另须注明：2021 验证集同时用于早停/选参/报告，val 指标偏乐观，模型比较以未参与任何选择的 test 为准；test 正样本率 52.81% 下 Recall@Top10% 的理论上限为 18.91%，主模型 17.96% 已达上限 95%（见 `metrics_topk_extended.csv`）。
