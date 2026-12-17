# 数据审计记录（Step 1 / Step 3 对照）

> 审计对象：队友交付的 `数据/clean_panel.py` + `数据/panel_clean.csv`，对照原始 `数据/raw data/` 10 张表。
> 原则：原始表只读；每条问题给出「现象 → 证据（表/行数）→ 处理 → 落点（脚本/表）」。
> 队友的 `clean_panel.py` / `panel_clean.csv` 保留不动，仅作对照。

## A. 队友审计结论 12 条（逐条核对与修复）

| # | 问题 | 现象/证据 | 处理 | 修复落点 | Step1 核实结果 |
|---|---|---|---|---|---|
| 1 | 独董 `StatisticalCaliber` 混用 | 1=年末在职、2=含离职退休，39% 公司-年不同 | 只留 `== "1"` | `02_build_panel.py` | 待核实（见 B.7） |
| 2 | 第一大股东表重复 | `ST`/`IsNewOrSuspend`/`ISBSE` 立方体造成 8 行重复，246176→31577 | 按 `(Symbol, Enddate)` 去重 | `02_build_panel.py` | 待核实（见 B.8） |
| 3 | 商誉表未筛 typrep | 1=合并、2=母公司，混 14 行 | 只留 `typrep == 1` | `02_build_panel.py` | 待核实（见 B.3） |
| 4 | 样本框漏正样本 | 期末商誉>0 漏 663 正样本（6315→5652） | 改**年初商誉>0** | `02_build_panel.py` | 待核实（见 B.5） |
| 5 | shift 未查年份相邻 / 分母未检 | 132 个公司-年 gap>1；rev_growth 分母可为 0 | `gap==1` 且分母>0 才计算 | `03_make_features.py` | 待核实（见 B.9） |
| 6 | 3 年滚动含当期 | `rolling_mean(3).over()` 未先 shift，`min_samples=1` | `shift(1)` 后 rolling(t−1..t−3)，`min_samples=3` | `03_make_features.py` | 待核实（见 B.9） |
| 7 | 缩尾分位全样本算 | 含测试年 → 未来信息 | 只在训练年拟合分位数 | `04_split_preprocess.py` | 待核实（见 B.10） |
| 8 | `ln_net_profit` 负数 NaN | 对负净利润 log1p 得 2820 行 NaN | `sign(x)*log1p(|x|)`，字段 `slog_net_profit` | `03_make_features.py` | 待核实（见 B.4） |
| 9 | audit 199 行缺失；治理缺失 10–14% | 源表覆盖低 | 缺失保留 + 缺失指示列 | `03/04` | 待核实（见 B.6） |
| 10 | VAM 无承诺年度 | 按交割日归年，6769 行→4790 键，1410 行 ActPerform 缺失，28 公司-年有对赌但完成率空 | 保留 `has_vam`，拆「是否有对赌」+ 完成率 + `vam_count` | `02/03` | 待核实（见 B.1） |
| 11 | 并购表按首次公告日归年 | 仅 3361 行，口径待确认 | 在 `data_dictionary.md` 标注口径与局限 | `02` + docs | 待核实（见 B.2） |
| 12 | 缺失填 0 假设 | label / vam_count / merge_count 填 0 | 写入 `data_dictionary.md` 假设区：label 无记录=当年无减值；vam/merge 无记录=当年无对赌/无并购 | docs | 待核实 |

## B. 原始表体检（Step 1 数字，由 `scripts/01_audit_raw.py` 生成）

> 数字写回后以 `outputs/tables/sample_audit.csv` 为准。以下为初步盘点（原始表文件大小/行数已确认存在）。

1. 业绩承诺_对赌 `VAM_PERFORMACT.csv`：6769 数据行；键 `(Symbol, StockDeliveryDay)` 多行 → 按交割日归年聚合。
2. 并购事件 `VAM_MergerEvent.xlsx`：首两行为中文表头/单位行，需 `skiprows=2`；约 3361 事件。
3. 商誉 `FN_FN015.xlsx`：Category 1/2/3，含 typrep 1/2。
4. 财务三表：`FS_Combas.csv` 316575 行、`FS_Comins.csv` 316561 行、`FS_Comscfi.csv` 110288 行；Typrep A/B、Accper 非 12-31 混入。
5. 样本框：商誉净额 > 0（期末）与年初商誉>0 的样本数/正样本数差异。
6. 治理四表覆盖与缺失。
7. 独董表 StatisticalCaliber 分布（1 vs 2）。
8. 第一大股东表立方体列与重复行。
9. 滞后 gap 检查：公司-年间隔 >1 的数量；rev_growth 分母 <=0 的数量。
10. 缩尾/标准化：队友脚本在全体样本（含 2021–2023）拟合。

（本节的精确数字将在 Step 1 运行后回填。）

## C. 处理决定清单（写死，不再变）

- 财务表：只取 `Typrep=="A"`（合并报表）且 `Accper` 为 `12-31` 年报，`Accper[:4]` 为 `year`；股票代码 String 6 位。
- 商誉表：`typrep==1`；标签 = Category=2 的 `FN_Fn01503` 当年合计 > 0；无记录视为当年无减值（假设，见第 12 条）。
- 独董：`StatisticalCaliber=="1"`（年末在职），按 `(Symbol, year)` 聚合取年末值。
- 第一大股东：按 `(Symbol, Enddate)` 去重，保留 `LargestHolderRate` 非空行，`Enddate` 取 12-31 年份。
- 董事会：`EndDate` 取 12-31 年份。
- 审计：`Accper` 为 12-31 年份；`Audittyp` 缺失保留（缺失指示）。
- VAM：`StockDeliveryDay` 年份归年；`CommitPerform`/`ActPerform` 数值化后按 `(Symbol, year)` 求和；`vam_completion = act_sum / commit_sum` 仅当 `commit_sum > 0` 且 `act_sum` 非空；`has_vam = 1` 当该年有记录；`vam_count` = 记录数。
- 并购：`skiprows=2`，`FirstDeclareDate` 年份归年，`merge_count` = 事件数。
- 样本框：上年末商誉净额 > 0（`shift(1).over(firm_id)` 且 `gap==1`）；2015 只作历史，不进入训练/验证/测试。
