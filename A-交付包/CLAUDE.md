# CLAUDE.md — 小组论文 A 线（数据工程 + 建模）项目规则

> 本文件是本仓库的"项目规则说明书"，每次开工前先读。
> 项目：商誉减值风险预测（中山大学岭南学院《经济金融机器学习》期末小组项目，占 50%）
> 角色：成员 A（数据工程 + 建模，技术主干）。仓库根：`小组论文/`；A 的交付包：`小组论文/A-交付包/`。

---

## 0. 一句话任务

基于原始 10 张 CSMAR 表，按时间严格对齐的规则构造"公司-年度"面板与特征，训练逻辑回归 + XGBoost + LightGBM 预测"当年是否发生商誉减值"，报告 AUC / PR-AUC / Recall@TopDecile，并检验治理/并购特征的增量贡献与 t−1 vs t−2 时间衰减。

## 1. 目录与仓库约定

```
小组论文/
├─ 数据/                      # 队友原始交付，只读不动（clean_panel.py、panel_clean.csv、raw data/）
└─ A-交付包/
   ├─ CLAUDE.md               # 本文件
   ├─ README.md               # 总说明：怎么跑、结果在哪
   ├─ requirements.txt        # 依赖版本锁
   ├─ docs/                   # task_brief / data_audit / evidence_map / data_dictionary / handoff_to_BC
   ├─ scripts/                # 00–14 编号脚本，按顺序可复跑
   ├─ data/{interim,processed}/  # 中间与建模表（原始表在 数据/raw data/，随仓库提供）
   ├─ outputs/{tables,figures,models,predictions}/
   ├─ reports/                # A_结果摘要.md、model_card.md
   ├─ tests/                  # 冒烟检查（键唯一/行数守恒/无泄漏断言）
   └─ logs/                   # 每步运行日志
```

- **队友的 `数据/clean_panel.py` 与 `数据/panel_clean.csv` 原样保留，不修改、不删除**；需要对照时只读引用。改动/删除任何他人文件前必须先问用户。
- 原始表位于 `数据/raw data/`（10 张表 + CSMAR 字段说明 txt），只读，已随仓库提供（clone 后可直接复现 01–14，含标签金额审计、VAM/LGBM/未核实样本敏感性、标签覆盖率核查、衰减共同样本对照与 Top-K Recall 扩展）。
- Git：仓库根在 `小组论文/`，每完成一步 `git commit`（消息写清 step 内容）；最终 `git push` 到 https://github.com/xx-1535/goodwill-impairment-ml 。

## 2. 数据口径与已确认决策（硬性）

| 主题 | 决定 |
|---|---|
| 标签 | 商誉减值准备（Category=2）「本期增加额」，**只用 `FN_Fn01501=="合计"` 行构造**：正=合计金额>0；负=合计金额≤0 或无记录（假设 A1）；**合计行为空 → 剔除，不猜作 0、不再与明细行相加** |
| 样本框 | **年初商誉 > 0**（上年末商誉净额 > 0），不是期末商誉 > 0；漏掉 663 个正样本（6315→5652）已修正；潜在样本 16362，剔除合计行为空 3989 → 建模样本 12373 |
| 年份切分 | train 2016–2020 / val 2021 / test 2022–2023；**2015 不进训练**（只作为 t−1 历史来源）；不随机切分 |
| 特征对齐 | 预测 t 年，X 只用 t−1 及更早（含滞后、滚动、所有派生）；任何特征不得含 t 年信息；**决策日 = t 年 12 月 31 日**（年末、年报披露前的年度风险识别，非"t 年初预测 t 年全年"、非"预测 t+1 年减值"） |
| 滚动窗口 | 3 年滚动 = t−1..t−3：年度序列先 `rolling_mean(3, min_samples=3)` 再 `shift(k)`（缺期保留缺失，不填零） |
| 滞后 | `shift(n).over("firm_id")` 前必须校验**年份相邻（gap==1）**，跨度大于 1 年或缺失年份 → 置空；增长率分母必须 > 0 |
| 缩尾/标准化 | 1%/99% 缩尾、z-score 标准化**只在训练年（2016–2020）拟合**，再应用到 val/test |
| 缺失处理 | 树模型：原生缺失 + 缺失指示列；LR：训练集中位数填补 + 缺失指示列；38 个缺失指示列对全部特征统一生成；"未披露 ≠ 0" |
| VAM | 拆「是否有对赌」二元（`has_vam`）+ 保留 `vam_count`；`vam_completion` 因缺失当 0、披露时点未验证，**已从主特征移除**，仅作敏感性对照 |
| 文本特征 | B 负责，本包预留接口：`(Stkcd, year)` 唯一键，在 `03_make_features.py` 后按需 merge 文本列 |
| 模型 | LR（可解释基线）→ XGB + LGBM 都跑，val 上择优为主模型、另一作稳健性；`scale_pos_weight` 为主，SMOTE 仅作敏感性对照 |
| 评估 | AUC、**PR-AUC（主）**、Recall@TopDecile；t−1 vs t−2 时间衰减；财务 vs +治理 vs +并购 消融 |
| 环境 | `A-交付包/.venv`（独立），依赖 polars scikit-learn xgboost lightgbm imbalanced-learn shap matplotlib pyarrow |

## 3. 队友清洗 12 条审计结论（Step 1/3 逐条核对并修）

1. 独董 `StatisticalCaliber` 混用（1=年末在职、2=含离职退休，39% 公司-年不同）→ 只留 `== "1"`
2. 第一大股东表 8 行重复（ST/IsNewOrSuspend/ISBSE 立方体）→ 按 (Symbol, Enddate) 去重（246176→31577）
3. 商誉表未筛 typrep（1=合并、2=母公司，混 14 行）→ 只留 `typrep == 1`
4. 样本框用期末商誉>0 漏 663 正样本 → 改年初商誉>0
5. `shift` 未检查年份相邻（132 个公司-年 gap>1）、`rev_growth` 分母未检 >0 → 按规则：gap==1 且分母>0
6. 3 年滚动含当期 t 且 `min_samples=1` → 年度序列 rolling(3) 后 shift(1)（t−1..t−3），`min_samples=3`
7. 缩尾分位在全样本（含测试年）上算 → 只在训练年拟合
8. `ln_net_profit` 对负净利润 log1p 得 2820 行 NaN → 用 `sign(x)*log1p(|x|)`（字段名 `slog_net_profit`）
9. audit 199 行缺失；治理缺失 10–14% 是源表覆盖低 → 缺失保留 + 缺失指示，不猜值
10. VAM 原表无承诺年度，按交割日归年并 sum 多年多标的（6769 行→4790 键，1410 行 ActPerform 缺失，28 个公司-年有对赌但完成率空）→ 保留 `has_vam` 区分"无对赌"与"有对赌但缺完成率"
11. 并购表按首次公告日归年，仅 3361 行，口径需确认 → 在 audit 中说明口径并在 data_dictionary 标注
12. `label`/`vam_count`/`merge_count` 缺失填 0 需写明假设 → 写入 data_dictionary 的假设区

## 4. 方法说明规范

- 脚本头与文档只写做法、规则与理由，行文自洽，不引用外部位置。
- 方法 → 做法 → 脚本的对应关系见 `docs/evidence_map.md`。
- 外部方法（XGBoost、LightGBM、SMOTE、SHAP 等）如需注明参考，写论文或官方文档。
- 每步汇报附：① 本步做法与关键规则 ② 产出文件 ③ commit。

## 5. 命名与代码约定

- 股票代码 `firm_id` 一律 String 6 位（`zfill(6)`，防前导零丢失）；年份 `year` Int32；面板联合键 `(firm_id, year)` 唯一。
- 数值列 Float64；计数列 Int32；标签 Int8。列名统一小写蛇形。
- 所有脚本从 `A-交付包/` 运行：`python scripts/01_audit_raw.py`；路径统一由 `scripts/_config.py` 给出，禁止脚本内写死绝对路径。
- 随机种子固定 `SEED=42`；模型保存到 `outputs/models/`，预测保存到 `outputs/predictions/`。
- 中间表用 parquet；对外交付结果表（给 C）同时给 csv。
- 每个脚本执行结束写日志到 `logs/`，并把关键计数打印出来（行数、键数、正样本率）。

## 6. 禁止事项

- 禁止随机切分 train/val/test；禁止在全样本上拟合缩尾/标准化/缺失中位数；禁止任何特征使用 t 年及以后信息（含滚动窗口、年度均值）。
- 禁止把"未披露"当 0；禁止对缺失值随意删行而不记录样本损失；禁止用测试集调参/选模型。
- 禁止修改 `数据/` 下队友文件；禁止把 `.venv/`、`__pycache__/` 提交进 Git。
- 禁止"跑完没有记录"：每个数字必须能在 `outputs/tables/` 找到对应文件与运行日志。

## 7. 执行顺序

按真实脚本文件名（00–14，共 15 个脚本，`scripts/` 下）：

1. `00_env_check.py` — 环境检查
2. `01_audit_raw.py` — 原始表审计
3. `02_build_panel.py` — 面板构建（修 12 条 + 标签合计行审计 + 标签口径敏感性 `goodwill_label_sensitivity.csv` + 正样本构成审计 + 选择偏差对比）
4. `03_make_features.py` — 特征工程（时点对齐，只用 t−1 及更早信息）
5. `04_split_preprocess.py` — 按年切分 + 训练年拟合的缩尾/标准化
6. `05_train_models.py` — 建模（LR/XGB/LGBM，learning_rate=0.05 事先固定，不进调参网格）
7. `06_evaluate.py` — 评估（指标、消融边际增量、Bootstrap B=1000 配对比较 XGB−LR/LGBM−LR/LGBM−XGB）
8. `07_export_for_shap.py` — 导出 SHAP 输入与主模型给 B/C
9. `08_sensitivity_vam.py` — VAM 完成率敏感性
10. `09_announce_date_check.py` — 年报公告日时点校验
11. `10_lgbm_lr_sensitivity.py` — LGBM 学习率敏感性（0.05 vs 0.03 事后对照）
12. `11_unverified_sensitivity.py` — 未核实样本敏感性（剔除公告日未匹配样本，模型输入与主模型一致后重训）
13. `12_label_coverage_check.py` — 标签口径核查（按年覆盖率 + 正样本金额分布）
14. `13_decay_common_sample.py` — 时间衰减共同样本对照（train 2018–2020 重训 t−1 vs t−2）
15. `14_recall_topk_extended.py` — Top-K Recall 扩展（多 K 值 + 理论召回上限）

> 注：标签口径敏感性（合计行 vs 旧口径对照）不是独立脚本，由 `02_build_panel.py` 内联产出 `outputs/tables/goodwill_label_sensitivity.csv`；脚本 `10` 是 LGBM 学习率敏感性，请勿与标签口径敏感性混淆。

每步完成即 commit 并汇报，等用户确认后再进入下一步（用户已授权开动，按 15 步推进）。

## 8. 汇报模板（每步）

```
Step X 名称
- 做法与关键规则：...
- 产出文件：...
- 关键数字：...（行数/键/正样本率/指标）
- commit: <hash> <message>
```
