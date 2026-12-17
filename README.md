# 商誉减值风险预测（经济金融机器学习 · 小组论文）

- 选题：上市公司-年度商誉减值风险预测（二分类），检验治理/并购特征与文本特征的增量解释力。
- 成员分工：A 数据工程+建模｜B 文本特征+SHAP｜C 文献/报告/PPT。
- **A 线交付物在 `A-交付包/`**，先读 `A-交付包/README.md` 与 `A-交付包/docs/`：
  - 口径与规则：`A-交付包/CLAUDE.md`、`A-交付包/docs/task_brief.md`
  - 数据审计：`A-交付包/docs/data_audit.md`、`A-交付包/docs/data_dictionary.md`
  - 方法说明：`A-交付包/docs/evidence_map.md`
  - 结果摘要（给 B/C）：`A-交付包/reports/A_结果摘要.md`、`A-交付包/docs/handoff_to_BC.md`
- `数据/`：队友原始交付（`clean_panel.py`、`panel_clean.csv`、`raw data/` 原始 10 张表），只读保留；原始大表不入库（见 `.gitignore`）。
- `项目分工与计划.md`、`项目操作通俗解释.md`、`项目方法索引.md`：开题时确定的项目文档。

## 快速结果（A 线，t-1 特征，test 2022–2023）

| 模型 | AUC | PR-AUC | Recall@Top10% |
|---|---|---|---|
| LR 基线 | 0.6923 | 0.5422 | 0.1640 |
| XGBoost（主模型） | 0.6983 | 0.5404 | 0.1606 |
| LightGBM | 0.6828 | 0.5268 | 0.1584 |

样本：2016–2023，16362 公司-年（年初商誉>0），正样本 5803（35.47%）。
