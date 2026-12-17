# 数据字典（A 线面板与特征）

> 对应文件：`data/interim/panel_base.parquet`（全量年度面板，37891 行 × 37 列，2015–2023，5519 家公司）、
> `data/interim/panel_sample.parquet`（样本框 年初商誉>0，建模样本 12354 行，3047 家公司，2016–2023，正样本 5803）、
> `data/processed/features_t1*.parquet` / `features_t2*.parquet`（建模表，40 特征 + 缺失指示）。
> 一行 = 一家公司（`firm_id`，6 位证券代码 String）× 一个报告年度（`year`，12-31 会计年度）。

## 1. 标识与标签

| 字段 | 类型 | 定义 | 时点/口径 |
|---|---|---|---|
| firm_id | String | 证券代码（zfill 6） | 合并报表 |
| year | Int32 | 报告年度（Accper/Enddate/交割日 前4位） | — |
| label | Int8 | 商誉减值（Category=2）当年「本期增加」三分类标签 | `FN_FN015` typrep=1，accper=12-31。**正=1**：已观察金额合计>0（含金额部分缺失但观察合计为正）；**负=0**：金额完整且合计≤0，或当年无减值记录（假设 A1）；**未知=剔除**：有减值记录但金额无法判定（部分缺失且观察合计≤0，或金额全空），不猜作 0 |
| impair_amt | Float64 | 当年商誉减值准备「本期增加」合计（元） | 同上 |
| in_sample | Int8 | 样本框：年初商誉（上年末商誉净额）>0 且年份相邻 gap==1 | 修队友第 4 条 |

## 2. 原始年度变量（panel_base，报告年度 y 当年值）

| 字段 | 公式/来源 | 单位/类型 | 备注 |
|---|---|---|---|
| goodwill | `FS_Combas` A001220000（商誉净额，合并报表、12-31） | 元 Float64 | 仅当年值；预测对齐在 03 |
| total_assets / total_liab | A001000000 / A002000000 | 元 | — |
| revenue / net_profit | `FS_Comins` B001101000 / B002000000 | 元 | revenue 缺失 ~2.1% |
| ocf | `FS_Comscfi` D000100000 | 元 | — |
| audit | `FIN_Audit` Audittyp：标准无保留=0，其余=1 | Int8 | 缺失保留为空（样本内 0.99% 缺失） |
| indep_dir | `CG_ManagerShareSalary` IndependentDirectorNumber，StatisticalCaliber==1（年末在职） | 人 | 修队友第 1 条 |
| top1_hold | `BDT_ExcessiveDebt` LargestHolderRate，按 (Symbol,Enddate) 去重后取值 | % | 修队友第 2 条；空字符串→缺失（样本内 8.0%） |
| board_size | `OFDI_GOVERNINFO` BoardScale | 人 | 样本内 14.2% 缺失（源表覆盖低） |
| has_vam / vam_count / vam_completion | `VAM_PERFORMACT` 按股权交割日归年：`has_vam=1` 当年有对赌记录；`vam_count`=记录数；`vam_completion = ΣActPerform / ΣCommitPerform`（仅 CommitPerform>0 时） | — | 修队友第 10 条；有对赌但完成率空 37 个公司-年；无记录 has_vam=0/vam_count=0（假设 A2） |
| merge_count | `VAM_MergerEvent` 按首次公告日归年的事件数 | 次 | 3361 事件 → 2683 公司-年；口径局限见 §5 |
| roa | net_profit / total_assets | 比率 | 分母>0 才算，否则空 |
| lev | total_liab / total_assets | 比率 | 同上 |
| ocf_ta | ocf / total_assets | 比率 | 同上 |
| asset_turnover | revenue / total_assets | 次 | 同上 |
| gw_ta | goodwill / total_assets | 比率 | 同上 |
| gw_na | goodwill / (total_assets - total_liab) | 比率 | 净资产>0 才算；5.1% 缺失（资不抵债/缺失） |
| indep_ratio | indep_dir / board_size | 比率 | board_size>0 才算；14.2% 缺失 |
| rev_growth | (revenue_y - revenue_{y-1}) / revenue_{y-1} | 比率 | **仅 gap==1 且 revenue_{y-1}>0**；2.2% 缺失 |

## 3. 建模特征（features_t1 / features_t2）

- 对每个年度变量 v 构造两列：
  - `v_t1` = v 在 t−1 年的值（t−2 表为 `v_t2` = v 在 t−2 年的值）；仅当 t−k 与 t 之间年份全部存在（gap 连续）时非空，否则缺失。
  - `v_t1_3yr` = v 在 t−1..t−3 的 3 年滚动均值（年度序列先 `rolling_mean(3, min_samples=3)` 再 `shift(k)`；t−2 表为 t−2..t−4）。三年缺任一年 → 缺失，不填零（修队友第 6 条）。
- 共 20 个年度变量 × 2 = 40 个特征（t-1 表），另对全部 40 个特征统一生成缺失指示列 `*_isna`（t-1 表 40 个、t-2 表 40 个），不受任何一段样本缺失情况影响。
- 金额类：`ln_goodwill = log1p(goodwill)`（仅>0）、`ln_total_assets`、`ln_revenue`（仅>0）、`ln_ocf`（仅>0）；净利润 `slog_net_profit = sign(x)*log1p(|x|)`（修队友第 8 条）。

## 4. 缺失处理与预处理

| 项 | 规则 | 产出表 |
|---|---|---|
| 缩尾 | 1%/99% 分位，**仅在 train（2016–2020）拟合**，应用到 val/test | `outputs/tables/preprocess_params_t1.csv` |
| 标准化 | z-score，均值/标准差只在 train（缩尾后）拟合 | 同上 |
| LR 缺失填补 | train 中位数填补 + 缺失指示列 | `features_t1_lr.parquet` |
| 树模型缺失 | 原生处理（NaN 保留）+ 缺失指示列 | `features_t1_tree.parquet` |
| 切分 | train 2016–2020 / val 2021 / test 2022–2023（按年，不随机） | `split_summary_t1.csv` |
| 系数解释 | 经济关系/OR 用不加权 LR（`coef_lr_unweighted.csv`）；balanced LR 仅作类不平衡下的预测基线（`coef_lr.csv`），不用于解释 OR | 05 |
| 高缺失变量敏感性 | 剔除 `vam_completion` 特征及指示列后重训，PR-AUC 变化 ≤0.007，模型不依赖该变量 | `metrics_sensitivity_vam.csv` |

## 四点五、年报公告日校验（`panel_announce_dates.parquet`）

- `panel_announce_dates.parquet` 行数 = 建模样本 12,354，字段：`firm_id, year, label, ann_date_lag1/2/3, decision_date(=t-12-31), ann_available_lag1/2/3, timing_ok_lag1/2/3, date_verified_lag1, days_before_decision_lag1, label_ann_date, label_ann_available, label_disclosed_at_decision, label_days_after_decision`。
- 规则：`timing_ok_lag{k} = 公告日非空 且 公告日 < 决策日`（保守排除同日）；`label_disclosed_at_decision = 标签年度年报公告日 ≤ 决策日`（必须为 0，否则标签泄漏）。
- 审计：t−1 可匹配 98.53%（12,172 条）、晚于决策日 0 条；标签年度 t 年报可匹配 12,203 条中 0 条在决策日当天或之前披露（最早 +20 天、中位 +112 天）；182 条（t−1）/151 条（t 年）未匹配（代码变更所致）标为未核实、保留样本。

## 5. 假设与局限（写进报告）

- **A1**：商誉表中某公司-年没有减值准备记录 → 视为当年未计提减值（label=0）；**有记录但金额不可判定 → 剔除**（主口径，不猜作 0）。
- **A1b（部分缺失正样本）**：金额部分缺失的组，只要已观察合计>0 即判正（label=1）。判正依据：正样本只需"存在正的本期增加额"这一证据，部分缺失不影响该事实；原始负金额仅 66 条（占正金额绝对值 0.098%），"缺失记录全为负导致合计翻负"几乎不可能。5803 正样本中 2780 个（47.91%）属此类；若改用"金额完整且合计>0 才判正"的严格口径，正样本会降到 3023。详见 `data_audit.md` §H。
- **A2**：VAM / 并购表无记录 → 视为当年无对赌 / 无并购事件（has_vam=0, vam_count=0, merge_count=0）。
- **A3** 并购事件表按「首次公告日」年份归年，仅 3361 条、按事件去重；该表口径为重组事件子集（并非全部并购），`merge_count` 只作「当年是否有并购活动」的粗代理。
- **A4** VAM 原表无承诺年度，按「股权交割日」归年；同一公司-年多家标的/多年承诺被加总，`vam_completion` 为加总口径比值。
- **A5** 样本框「年初商誉>0」以合并报表商誉净额为准；商誉净额缺失（4.5%）的年份不进入样本框。
- **A6** 治理表覆盖不全（board_size/indep_ratio 样本内 14.2% 缺失、top1_hold 8.0% 缺失），保留缺失 + 指示列，不插补。
- **A7** 标签正样本率约 47%（高），因样本限定在「有商誉」公司、口径为「减值准备本期增加>0」且剔除金额不可判定样本；报告需说明该标签含义与文献中「是否计提」口径的差异。
- **A8** 预测时点定义为 t 年 12 月 31 日（决策日）：此时 t−1 及更早年报已披露（可匹配样本 0 条晚于决策日），t 年年报尚未披露（可匹配样本 0 条在决策日当天或之前披露）；因代码变更未匹配公告日的样本标为未核实，报告需列为局限。年报公告日仅代表财务特征披露时点，治理/并购变量未逐字段核对。

## 6. 样本框口径差异说明（Step 1 发现）

| 口径 | 行数 | 正样本 | 说明 |
|---|---|---|---|
| 商誉表全部减值公司-年（不限商誉） | — | 6315 | 用户消息里「6315」的来源 |
| 期末商誉>0（队友旧版） | 18956 | 5652 | 复现一致 |
| 年初商誉>0 潜在样本 | 16362 | 5803 | 潜在样本（含金额不可判定） |
| **年初商誉>0 建模样本（本版采用）** | **12354** | **5803** | 剔除金额不可判定 4008；正样本率 46.97% |

> 6315 与 5803 的 512 差：为减值表中存在、但年初商誉不为正（年初无商誉/商誉净额缺失/当年新上市无上年数）的公司-年，不属于「年初商誉>0」样本框。建模样本 12354 = 潜在样本 16362 − 金额不可判定 4008。已在 `docs/data_audit.md` 记录，需在报告中如实写明「样本框=年初商誉>0，建模样本 12354 / 正样本 5803」。
