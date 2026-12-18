# 商誉减值风险预测（经济金融机器学习 · 小组论文）

- 选题：上市公司-年度商誉减值风险预测（二分类），检验治理/并购特征与文本特征的增量解释力。
- 成员分工：A 数据工程+建模｜B 文本特征+SHAP｜C 文献/报告/PPT。
- **A 线交付物在 `A-交付包/`**，先读 `A-交付包/README.md` 与 `A-交付包/docs/`：
  - 口径与规则：`A-交付包/CLAUDE.md`、`A-交付包/docs/task_brief.md`
  - 数据审计：`A-交付包/docs/data_audit.md`、`A-交付包/docs/data_dictionary.md`
  - 方法说明：`A-交付包/docs/evidence_map.md`
  - 结果摘要（给 B/C）：`A-交付包/reports/A_结果摘要.md`、`A-交付包/docs/handoff_to_BC.md`
- `数据/`：队友原始交付（`clean_panel.py`、`panel_clean.csv`、`raw data/` 原始 10 张表 + 年报公告日期表），只读保留；原始数据（约 80 MB）已随仓库提供，clone 后可完整复现 00→11。
- `项目分工与计划.md`、`项目操作通俗解释.md`、`项目方法索引.md`：开题时确定的项目文档。

## 快速结果（A 线，t-1 特征，test 2022–2023）

| 模型 | AUC | PR-AUC | Recall@Top10% |
|---|---|---|---|
| LR 基线 | 0.7813 | 0.8026 | 0.1763 |
| XGBoost（稳健性对照） | 0.7928 | 0.8160 | 0.1774 |
| LightGBM（主模型） | 0.7971 | 0.8188 | 0.1796 |

样本：2016–2023，建模样本 12373 公司-年（年初商誉>0，标签只用商誉表「合计」行，剔除合计行为空），正样本 5803（46.90%）。

> 主模型按验证集 PR-AUC 最高选为 LightGBM；测试集三模型 PR-AUC 在 0.803–0.819 之间。按公司聚类的配对 Bootstrap（B=1000，同一批公司重抽样）：LightGBM 相对 LR 的 PR-AUC 差 95% CI 为 [+0.0040, +0.0276]（显著但幅度有限），XGBoost 相对 LR 的差值 CI 下限约为 0（[−0.0011, +0.0275]），而 LightGBM 相对 XGBoost 的 PR-AUC 与 AUC 差值 CI 均含 0（不显著）。因此树模型整体优于线性基线，但 LightGBM 与 XGBoost 之间无统计上显著差异。完整结果见 `A-交付包/reports/A_结果摘要.md`。
