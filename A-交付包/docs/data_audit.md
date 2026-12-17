# 数据审计记录（Step 1 / Step 3 对照）

> 审计对象：队友交付的 `数据/clean_panel.py` + `数据/panel_clean.csv`（只读，未修改），对照原始 `数据/raw data/` 10 张表重跑。
> 原始脚本：`scripts/01_audit_raw.py`；重跑脚本：`scripts/02_build_panel.py`。
> 数字来源：`outputs/tables/sample_audit.csv`、`outputs/tables/panel_build_audit.csv`、`logs/01_audit.log`、`logs/02_build_panel.log`。

## A. 队友审计 12 条：逐条核实与修复结果

| # | 问题 | 审计核实（Step 1 实测） | 处理 | 修复落点 | 状态 |
|---|---|---|---|---|---|
| 1 | 独董 `StatisticalCaliber` 混用 | 源表 72645 行；口径 1（年末在职）36322 行、口径 2 36323 行；同一公司-年同时存在两口径 36322 个，取值不同 14257 个（**39.3%**）；两口径均无缺失 | 只留 `StatisticalCaliber=="1"` | `02_build_panel.py` | ✅ 已修 |
| 2 | 第一大股东表重复 | 246176 行；`ST/IsNewOrSuspend/ISBSE` 三列组合导致 `(Symbol,Enddate)` 重复 246176 行；按 `(Symbol,Enddate)` 去重后 **31577 行**（删 214599）；去重后 122 个空字符串 → 缺失；**重复组内 LargestHolderRate 一致性核验：31,577 组全部一致（不一致 0 组、最大差 0）；重复组中 ST / IsNewOrSuspend / ISBSE 有变化的分别 30,728 / 31,061 / 31,304 组 → 重复来自标记列组合而非持股比例；明细输出 `outputs/tables/top1_dedup_audit.csv`，`02_build_panel.py` 去重前加断言** | 去重后再筛 12-31 | `02_build_panel.py` | ✅ 已修 |
| 3 | 商誉表未筛 typrep | FN_FN015 共 45179 数据行；typrep=1 共 45165 行、typrep=2 共 **14 行**；Category 全为 2（减值准备）；accper 全部 12-31 | 只留 `typrep==1` | `02_build_panel.py` | ✅ 已修 |
| 4 | 样本框漏正样本 | 期末商誉>0：18956 行 / 正样本 **5652**（与队友面板一致）；**年初商誉>0（gap==1）：16362 行 / 正样本 5803（+151）**；商誉表全量减值 6315。详见 §C | 样本框改为**年初商誉>0**（`gw_prev>0`），保留完整年度面板供滞后 | `02_build_panel.py` | ✅ 已修（数字与用户消息有差异，见 §C） |
| 5 | shift 未查年份相邻 / 分母未检 | 财务年度面板 37891 行中，上一行年份 gap>1 仅 1 行；revenue<=0 共 3 行；据此 `rev_growth` 要求 `gap==1` 且上年 revenue>0（缺失 351 行，2.1%） | 滞后/增长率均加 `gap==1` 与分母>0 条件 | `03_make_features.py` / `02` | ✅ 已修 |
| 6 | 3 年滚动含当期、`min_samples=1` | 队友脚本 `rolling_mean(3, min_samples=1)` 含 t 且缺期也出值 | 改为年度序列 `rolling_mean(3, min_samples=3)` 后 `shift(1)` → **t-1..t-3**；连续三年缺任一 → 缺失 | `03_make_features.py`（测试 `tests/test_checks.py` 第4项） | ✅ 已修 |
| 7 | 缩尾分位全样本算 | 队友脚本在含 2021–2023 的全体样本上取 1%/99% 分位 | 只在 train（2016–2020，9368 行）拟合，再应用到 val/test | `04_split_preprocess.py` → `preprocess_params_t1.csv` | ✅ 已修 |
| 8 | `ln_net_profit` 负数 NaN | 净利润<0 的公司-年 5536 行（全量面板）；log1p 对负值产生 NaN | 改 `slog_net_profit = sign(x)*log1p(|x|)` | `03_make_features.py` | ✅ 已修 |
| 9 | audit 缺失 / 治理缺失 | 源表 `FIN_Audit` 36323 行、Audittyp **0 缺失**、12-31 占 100%；样本框内：audit 缺失 162（0.99%）、board_size/indep_ratio 缺失 2316（14.2%）、top1_hold 缺失 1305（8.0%） | 缺失保留 + 缺失指示列（`*_isna`），不插补 | `04_split_preprocess.py` | ✅ 已处理 |
| 10 | VAM 无承诺年度、加总口径 | 源表 6769 行；按 `(Symbol, 交割年)` 聚合为 **1745 键**；ActPerform 空字符串 1410 行、CommitPerform 空 118 行（cast 后为 null）；有对赌但完成率空 **37** 个公司-年；样本内有对赌 1051 个公司-年（6.4%） | 拆 `has_vam`（二元）+ `vam_completion`（仅对赌样本有值）+ `vam_count` | `02_build_panel.py` | ✅ 已修 |
| 11 | 并购表口径 | xlsx 前 3 行为表头（英/中/单位），数据 **3361 行**、EventID 唯一；按首次公告日归年 → 2683 公司-年；样本内 merge_count>0 为 1620 个公司-年 | 口径写入 `data_dictionary.md` 假设 A3（重组事件子集，粗代理） | `02` + docs | ✅ 已标注 |
| 12 | 缺失填 0 假设 | `label` 无记录=当年未减值；`vam_count/merge_count/has_vam` 无记录=0 | 写入 `data_dictionary.md` 假设 A1/A2 | docs | ✅ 已写明 |

## B. 原始 10 张表体检摘要（`outputs/tables/sample_audit.csv`）

| 表 | 原始行数 | 关键检查 | 筛后行数 |
|---|---|---|---|
| FS_Combas 资产负债表 | 316575（Typrep A 170672） | 12-31 仅占全部 23.7%（其余为季报）；A+12-31 后键 (Stkcd,year) 重复 0；总资产缺失 5 | 37891（2015–2023） |
| FS_Comins 利润表 | 316561 | 同上；营收缺失 13434（全量，含季报） | 37891 |
| FS_Comscfi 现金流量表 | 110288 | 同上 | 37888 |
| FN_FN015 商誉 | 45179 | typrep 1/2；Category 全为 2；FN_Fn01503 缺失 26916 行（视为本期增加 0） | 聚合为 12980 公司-年 |
| FIN_Audit 审计意见 | 36323 | Audittyp 6 类、无缺失、12-31 100%；audit=1（非标）1790 行 | 36323 |
| CG_ManagerShareSalary 独董 | 72645 | 两种口径各约 3.6 万行 | 36322 |
| BDT_ExcessiveDebt 第一大股东 | 246176 | 立方体重复 → 去重 31577 | 31577 |
| OFDI_GOVERNINFO 董事会 | 28762 | BoardScale 缺失 1、含 0 值 | 28762 |
| VAM_PERFORMACT 业绩承诺 | 6769 | ActPerform 空串 1410、CommitPerform 空 118、Commit<=0 63、Act<0 351 | 1745 键 |
| VAM_MergerEvent 并购事件 | 3361 | 跳过 3 行表头；EventID 唯一 | 2683 公司-年 |

## C. 样本框数字差异（必须如实写进报告）

| 口径 | 行数 | 正样本 | 说明 |
|---|---|---|---|
| 商誉表全部减值公司-年（不限商誉 / 不限是否在财报表中） | — | 6315 | 用户消息中「6315」的来源：6315 = 商誉表 typrep=1 的全部正样本，其中 613 个在 `FS_Combas` 无对应行/商誉净额缺失、50 个期末商誉净额=0 |
| 期末商誉>0（队友旧版） | 18956 | 5652 | 与队友 `panel_clean.csv` 完全一致，复现通过 |
| **年初商誉>0 且 gap==1（本版采用）** | **16362** | **5803** | 比期末口径多 **151** 个正样本（其中 7 个为当年全额减值致期末商誉为 0） |

结论：
- 「6315→5652 漏 663 正样本」中的 663 = 613（财报表无行/商誉缺失）+ 50（期末商誉为 0），是「全量减值事件 → 期末商誉>0 样本」的差；
- 按已确认决策「样本框=年初商誉>0」重跑，样本为 **16362 行、正样本 5803（35.47%）**，比期末口径多 151 个正样本（修正方向正确，但增量是 151 不是 663）；
- 6315 中其余 512 个正样本没有「年初商誉>0」——它们或年初无商誉（当年新并购形成的商誉）、或年初商誉净额缺失，按定义不属于「年初已有商誉的公司-年」，不纳入样本框，报告中写明。

## D. 样本框（年初商誉>0）按年分布

| 年份 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|
| n | 1509 | 1746 | 1937 | 2062 | 2114 | 2208 | 2342 | 2444 |
| 正样本 | 349 | 469 | 868 | 846 | 745 | 739 | 866 | 921 |
| 正样本率 | 23.1% | 26.9% | 44.8% | 41.0% | 35.2% | 33.5% | 37.0% | 37.7% |

- 正样本率整体偏高（约 35%），2018 年跳升至 44.8%：与 2018 年商誉减值集中暴露/新规（《会计监管风险提示第 8 号——商誉减值》）时点吻合；口径为「减值准备本期增加>0」，与文献中「是否计提」不完全等价。已在 `data_dictionary.md` 假设 A7 记录。

## E. 处理决定清单（已在脚本中写死）

- 财务表：只取 `Typrep=="A"` 且 `Accper` 为 `12-31`；`year=Accper[:4]`；代码 String 6 位。
- 商誉表：`typrep==1`；标签 = Category=2 的 `FN_Fn01503` 合计 >0；无记录=0（假设 A1）。
- 独董：`StatisticalCaliber=="1"`、`Enddate` 12-31；第一大股东：(Symbol,Enddate) 去重、Enddate 12-31；董事会：EndDate 12-31；审计：Accper 12-31，标准无保留=0 其余=1。
- VAM：`StockDeliveryDay` 年份归年，聚合求和；`has_vam`/`vam_completion`/`vam_count`；并购：首次公告日归年，`merge_count`。
- 样本框：`gw_prev`（上年末商誉净额，gap==1）>0；完整年度面板保留供滞后；2016–2023 进入建模（2015 只作历史）。
- 缺失：不填零（label/vam_count/merge_count/has_vam 的 0 是「无记录=无事件」的显式假设，其余一律保留缺失 + 指示列）。
