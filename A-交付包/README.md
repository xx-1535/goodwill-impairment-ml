# A-交付包：商誉减值风险预测 · 数据工程与建模

> 成员 A（数据工程 + 建模）交付物。项目规则见 `CLAUDE.md`；任务书见 `docs/task_brief.md`；方法说明见 `docs/evidence_map.md`。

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
├─ scripts/                  00 环境检查 → 07 导出，顺序可复跑
├─ data/interim/             panel_base.parquet（全量年度面板）、panel_sample.parquet（样本框）
├─ data/processed/           features_t1/t2*.parquet（建模表：tree 缺失原生 / lr 填补标准化）
├─ outputs/tables/           全部结果表（csv，清单见下）
├─ outputs/figures/          PR/ROC/十分位提升/衰减/分年度 图
├─ outputs/models/           xgb_full_t1.json、lgbm_full_t1.txt、lr_full_t1.joblib、model_meta.json
├─ outputs/predictions/      逐样本预测与 SHAP 输入
├─ reports/                  A_结果摘要.md（给 C）、model_card.md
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
.venv/Scripts/python.exe tests/test_checks.py           # 冒烟测试（应 ALL PASS）
```

原始表放在 `小组论文/数据/raw data/`（不入库，见 `.gitignore`）。队友的 `数据/panel_clean.csv` 与 `clean_panel.py` 原样保留，未改动。

## 关键设定（详见 CLAUDE.md）

- 标签：商誉减值准备（Category=2，typrep=1）本期增加>0 → 1。
- 样本框：**年初商誉>0**（上年末商誉净额>0，gap==1）→ 16362 公司-年，正样本 5803（35.47%）。
- 切分：train 2016–2020 / val 2021 / test 2022–2023（按年，不随机）。
- 对齐：预测 t 年只用 t−1 及更早；3 年滚动 = t−1..t−3（先 shift 再 rolling，min_samples=3）。
- 预处理：缩尾 1%/99% 与 z-score 只在训练年拟合；树模型缺失原生+指示列，LR 训练年中位数+指示列。
- 主模型：XGBoost（val PR-AUC 最高）；test PR-AUC 0.540，AUC 0.698；LR test PR-AUC 0.542。

## 结果表索引（outputs/tables/）

| 文件 | 内容 |
|---|---|
| sample_audit.csv / panel_build_audit.csv | Step1 / Step3 审计数字 |
| panel_by_year.csv / split_summary_t1.csv / split_summary_t2.csv | 按年样本、切分汇总 |
| missing_report.csv / feature_missing_t1.csv / feature_missing_t2.csv | 缺失率 |
| feature_list.csv | 40 个特征的分组（financial/governance/ma）与可用时点 |
| preprocess_params_t1.csv / _t2.csv | 训练年缩尾分位、中位数、均值、标准差 |
| model_selection.csv | 全部候选（含消融 3 变体）的 val PR-AUC 与超参 |
| metrics_main.csv / metrics_ablation.csv / metrics_decay.csv / metrics_by_year.csv | 主结果/消融/衰减/分年度 |
| coef_lr.csv / feature_importance_xgb.csv / feature_importance_lgbm.csv / feature_importance.csv | 可解释性输入 |
| main_model_choice.json | 主模型选择记录 |
