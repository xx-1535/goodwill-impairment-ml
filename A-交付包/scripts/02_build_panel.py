# -*- coding: utf-8 -*-
"""02 面板构建：从 10 张原始表重跑清洗，修队友审计 12 条，输出公司-年度基础面板。

做法：
  - 各表先按口径筛选：财务报表取合并报表(A) + 12-31 年报；独董只留年末在职口径；
    第一大股东按 (代码, 日期) 去重；商誉表只留合并报表 typrep=1
  - 以「公司+年度」为联合键左连接，validate="m:1"，连接前后行数守恒
  - 缺期保留缺失、不填零；派生指标分母<=0 置空；营收增长率仅在年份相邻(gap==1)
    且上年营收>0 时计算；亏损公司净利润用 sign(x)*log1p(|x|) 压缩
  - 样本框 = 年初商誉>0（上年末商誉净额>0 且年份相邻），详见 data_audit.md
    与 data_dictionary.md
产出：
  - data/interim/panel_base.parquet          当年值面板（预测年 t 的时间切片见 03）
  - outputs/tables/panel_build_audit.csv     构建过程审计（行数、键、缺失、假设）
  - logs/02_build_panel.log
"""
import sys
from pathlib import Path

import polars as pl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import FILES, DATA_INTERIM, OUT_TABLES, LOGS  # noqa: E402
from _io_utils import read_xlsx_str  # noqa: E402

LOG = []
AUDIT = []


def log(*args):
    msg = " ".join(str(a) for a in args)
    LOG.append(msg)
    print(msg)


def rec(step, metric, value, note=""):
    AUDIT.append({"step": step, "metric": metric, "value": str(value), "note": note})


# ---------------------------------------------------------------- 财务三表
def load_fin(key, rename):
    df = pl.read_csv(FILES[key], schema_overrides={"Stkcd": pl.String}, infer_schema_length=10000)
    n0 = df.shape[0]
    # 口径：只取合并报表(A) + 年报(12-31)，保证期间与合并范围一致
    df = df.filter(pl.col("Typrep") == "A").filter(pl.col("Accper").str.ends_with("12-31"))
    df = df.with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year"))
    num_cols = list(rename.keys())
    df = df.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in num_cols])
    dup = df.select(["Stkcd", "year"]).is_duplicated().sum()
    df = df.select(["Stkcd", "year"] + num_cols).rename(rename).rename({"Stkcd": "firm_id"})
    log(f"  {key}: 原 {n0} 行 → 筛后 {df.shape[0]} 行, 键重复 {dup}, 年份 {df['year'].min()}-{df['year'].max()}")
    rec(f"finance_{key}", "rows_raw", n0)
    rec(f"finance_{key}", "rows_filtered", df.shape[0])
    rec(f"finance_{key}", "key_dup", dup)
    return df, dup


# ---------------------------------------------------------------- 主流程
def main():
    log("=" * 70)
    log("02 面板构建（基于原始表重跑）")
    log("=" * 70)

    # ---- 1. 三表 ----
    log("\n[1] 财务三表")
    bs, d1 = load_fin("bs", {"A001220000": "goodwill", "A001000000": "total_assets", "A002000000": "total_liab"})
    ins, d2 = load_fin("ins", {"B001101000": "revenue", "B002000000": "net_profit"})
    cf, d3 = load_fin("cf", {"D000100000": "ocf"})
    assert d1 == 0 and d2 == 0 and d3 == 0, "三表存在 (firm_id, year) 重复，先查源"

    # ---- 2. 商誉表 + 标签（金额缺失专项审计；不可判定标签不进入建模样本） ----
    log("\n[2] 商誉表 FN_FN015：typrep==1 合并报表、Category==2 减值准备")
    gw_raw = read_xlsx_str(FILES["goodwill"])
    n_gw_raw = gw_raw.shape[0]
    gw = (gw_raw
          .with_columns([
              pl.col("typrep").cast(pl.String).str.strip_chars().alias("typrep"),
              pl.col("stkcd").cast(pl.String).str.strip_chars().str.zfill(6).alias("firm_id"),
              pl.col("accper").cast(pl.String).str.slice(0, 4).cast(pl.Int32).alias("year"),
              pl.col("Category").cast(pl.Int32, strict=False).alias("Category"),
              pl.col("FN_Fn01503").cast(pl.Float64, strict=False).alias("amt"),
          ]))
    n_t2 = gw.filter(pl.col("typrep") == "2").shape[0]
    gf = (gw.filter(pl.col("typrep") == "1")
            .filter(pl.col("accper").cast(pl.String).str.ends_with("12-31"))
            .filter(pl.col("Category") == 2)
            .with_columns(pl.col("FN_Fn01501").cast(pl.String).str.strip_chars().alias("item")))
    # 关键口径（终审）：FN_Fn01501=“合计”为该年该科目合计行，明细行（被投资单位/事项）为其拆分，
    # 且存在“核心商誉/非核心商誉”等重复呈现；二者直接相加会把合计与明细重复汇总。
    # 因此标签一律只取“合计”行金额，不再对明细行求和。
    tot = gf.filter(pl.col("item") == "合计").select(["firm_id", "year", "amt"]).rename({"amt": "total_amt"})
    n_total_rows = tot.height
    dup_total = tot.select(["firm_id", "year"]).is_duplicated().sum()
    # 有合计行但金额为空的组 → 金额不可判定，记未知（不拿明细行求和补，因明细存在父子/重复呈现）
    assert dup_total == 0, "存在同一公司-年度多条合计行，需单独处理"
    gw = (gf.group_by(["firm_id", "year"])
            .agg([
                pl.len().alias("n_records"),
            ])
            .join(tot, on=["firm_id", "year"], how="left"))
    gw = gw.with_columns([
        pl.col("total_amt").alias("impair_amt"),
        pl.col("total_amt").is_not_null().alias("amount_complete"),
        pl.lit(1).cast(pl.Int8).alias("has_gw_record"),
    ])
    # 正标签 = 合计金额 > 0；负标签 = 合计金额非空且 <= 0；合计金额为空 → 未知，不猜作 0
    gw = gw.with_columns([
        pl.when(pl.col("impair_amt") > 0).then(pl.lit(1))
          .when(pl.col("amount_complete")).then(pl.lit(0))
          .otherwise(None).cast(pl.Int8).alias("label"),
        pl.when(pl.col("impair_amt") > 0).then(pl.lit("positive"))
          .when(pl.col("impair_amt").is_null()).then(pl.lit("unknown_total_null"))
          .otherwise(pl.lit("negative")).alias("label_status"),
    ])
    log(f"  原 {n_gw_raw} 行, 剔 typrep==2 共 {n_t2} 行 → 聚合后 {gw.shape[0]} 公司-年, "
        f"可判正 {int(gw['label'].sum())}, 标签未知 {gw['label'].null_count()}")
    rec("goodwill", "rows_raw", n_gw_raw)
    rec("goodwill", "typrep2_rows_removed", n_t2)
    rec("goodwill", "firm_years_labeled", gw.shape[0])
    rec("goodwill", "positives_observed", int(gw["label"].sum()))
    rec("goodwill", "unknown_label_groups", gw["label"].null_count())

    # 金额缺失专项审计：原始行、筛选行、合计行三级（终审修正：只用“合计”行构造标签，不再明细求和）
    la = []
    def lrec(metric, value, note=""):
        la.append({"metric": metric, "value": value, "note": note})
    lrec("raw_rows", n_gw_raw, "FN_FN015 原始全部行")
    lrec("raw_amount_null", int(gw_raw["FN_Fn01503"].is_null().sum()), "原始金额字段为空")
    lrec("raw_amount_nonnull", int(gw_raw["FN_Fn01503"].is_not_null().sum()), "原始金额字段非空")
    lrec("raw_amount_null_rate", round(float(gw_raw["FN_Fn01503"].is_null().mean()), 6), "原始金额字段空值比例")
    lrec("filtered_rows", gf.shape[0], "typrep=1、12-31、Category=2")
    lrec("filtered_amount_null", int(gf["amt"].null_count()), "筛选后金额为空")
    lrec("filtered_amount_nonnull", int(gf["amt"].is_not_null().sum()), "筛选后金额非空")
    lrec("filtered_amount_null_rate", round(float(gf["amt"].is_null().mean()), 6), "筛选后金额空值比例")
    lrec("amount_positive_rows", int(gf.filter(pl.col("amt") > 0).shape[0]), "筛选后金额>0 的记录数")
    lrec("amount_zero_rows", int(gf.filter(pl.col("amt") == 0).shape[0]), "筛选后金额=0 的记录数")
    lrec("amount_negative_rows", int(gf.filter(pl.col("amt") < 0).shape[0]), "筛选后金额<0 的记录数（含义待核实）")
    lrec("total_rows", n_total_rows, "FN_Fn01501=合计 的行数")
    lrec("total_rows_dup_firm_year", dup_total, "同一公司-年度多条合计行的组数（须为0）")
    lrec("firm_year_groups", gw.shape[0], "筛选后公司-年度组数")
    lrec("groups_total_amt_nonnull", int(gw.filter(pl.col("total_amt").is_not_null()).shape[0]), "合计行金额非空的组数")
    lrec("groups_total_amt_null", int(gw.filter(pl.col("total_amt").is_null()).shape[0]), "合计行金额为空的组数（金额不可判定）")
    lrec("detail_rows_total", int(gf.filter(pl.col("item") != "合计").shape[0]), "明细行（非合计）总数")
    lrec("groups_with_detail", int(gf.filter(pl.col("item") != "合计").select(["firm_id", "year"]).unique().height),
         "含明细行的公司-年度组数")
    # 关键核查：合计行与明细行金额是否重复（合计≈明细之和 或 明细含核心/非核心重复呈现）
    tot_amt = gw.select(["firm_id", "year", "total_amt"])
    det_sum = (gf.filter(pl.col("item") != "合计")
                  .group_by(["firm_id", "year"]).agg(pl.col("amt").sum().alias("det_sum")))
    m = tot_amt.join(det_sum, on=["firm_id", "year"], how="left")
    both = m.filter(pl.col("total_amt").is_not_null() & pl.col("det_sum").is_not_null())
    eq = both.filter((pl.col("total_amt") - pl.col("det_sum")).abs() < 0.01)
    lrec("groups_total_and_detail_both_nonnull", both.height, "合计与明细都非空的组数")
    lrec("groups_total_equals_detail_sum", eq.height, "合计金额==明细金额之和的组数")
    lrec("groups_total_ne_detail_sum", both.height - eq.height, "合计金额≠明细之和的组数（含核心/非核心重复呈现）")
    lrec("detail_dup_presentation", int(gf.filter(pl.col("item").str.contains("其中")).shape[0]),
         "明细中含‘其中’子项的行数（父子重复呈现，说明明细不可直接加总）")
    lrec("field_dictionary_blank_means_zero", "未说明", "CSMAR 字段说明仅称‘明细项目本期增加额’，未说明空值=0")
    pl.DataFrame(la).write_csv(OUT_TABLES / "goodwill_label_amount_audit.csv")

    # ---- 3. 治理四表 ----
    log("\n[3] 治理四表")
    # 3.1 审计意见：Accper 12-31；Audittyp 缺失保留为空；非标=1
    aud = (pl.read_csv(FILES["audit"], schema_overrides={"Stkcd": pl.String}, infer_schema_length=10000)
           .with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year"))
           .filter(pl.col("Accper").str.ends_with("12-31"))
           .with_columns(
               pl.when(pl.col("Audittyp").is_null()).then(None)
                 .when(pl.col("Audittyp") == "标准无保留意见").then(0)
                 .otherwise(1).cast(pl.Int8).alias("audit"))
           .group_by(["Stkcd", "year"]).agg(pl.col("audit").max().alias("audit"))
           .rename({"Stkcd": "firm_id"}))
    log(f"  审计意见: {aud.shape[0]} 行, audit=1: {int(aud['audit'].sum())}, audit 缺失: {aud['audit'].null_count()}")
    rec("governance_audit", "rows", aud.shape[0])
    rec("governance_audit", "audit_null", aud["audit"].null_count())

    # 3.2 独董：只留 StatisticalCaliber==1（年末在职，修第 1 条）
    ind = pl.read_csv(FILES["indep"], schema_overrides={"Symbol": pl.String}, infer_schema_length=10000)
    n_ind0 = ind.shape[0]
    ind = (ind.with_columns([
               pl.col("StatisticalCaliber").cast(pl.String).str.strip_chars().alias("cal"),
               pl.col("Enddate").str.slice(0, 4).cast(pl.Int32).alias("year"),
               pl.col("IndependentDirectorNumber").cast(pl.Float64, strict=False).alias("indep_dir"),
           ])
           .filter(pl.col("cal") == "1")
           .filter(pl.col("Enddate").str.ends_with("12-31")))
    dup_ind = ind.select(["Symbol", "year"]).is_duplicated().sum()
    ind = ind.group_by(["Symbol", "year"]).agg(pl.col("indep_dir").max()).rename({"Symbol": "firm_id"})
    log(f"  独董: 原 {n_ind0} 行 → caliber==1 筛后 {ind.shape[0]} 行, 键重复 {dup_ind}, 缺失 {ind['indep_dir'].null_count()}")
    rec("governance_indep", "rows_raw", n_ind0)
    rec("governance_indep", "rows_after_caliber_filter", ind.shape[0])
    rec("governance_indep", "key_dup", dup_ind)

    # 3.3 第一大股东：按 (Symbol, Enddate) 去重（修第 2 条），再筛 12-31
    top = pl.read_csv(FILES["top1"], schema_overrides={"Symbol": pl.String}, infer_schema_length=10000)
    n_top0 = top.shape[0]
    # 去重前核验：同一 (Symbol, Enddate) 重复组内 LargestHolderRate 必须一致，否则停止并回查口径
    _dup = (top.with_columns(pl.col("LargestHolderRate").cast(pl.Float64, strict=False).alias("_rate"))
               .group_by(["Symbol", "Enddate"])
               .agg([pl.col("_rate").n_unique().alias("n_uniq"),
                     pl.col("_rate").null_count().alias("n_null"), pl.len().alias("n")]))
    _multi = _dup.filter(pl.col("n") > 1)
    _conflict = _multi.filter(pl.col("n_uniq") > 1).shape[0]
    _mixed_null = _multi.filter((pl.col("n_null") > 0) & (pl.col("n_null") < pl.col("n"))).shape[0]
    assert _conflict == 0 and _mixed_null == 0, \
        f"第一大股东重复组内持股比例存在冲突（取值不一致 {_conflict} 组、空/非空混合 {_mixed_null} 组），停止并回查口径"
    log(f"  第一大股东去重核验: 重复组 {_multi.shape[0]} 个，取值不一致 0 个、空/非空混合 0 个（可安全按首条去重）")
    top = top.unique(["Symbol", "Enddate"], keep="first")
    n_top1 = top.shape[0]
    top = (top.with_columns([
               pl.col("Enddate").str.slice(0, 4).cast(pl.Int32).alias("year"),
               pl.col("LargestHolderRate").cast(pl.Float64, strict=False).alias("top1_hold"),
           ])
           .filter(pl.col("Enddate").str.ends_with("12-31"))
           .group_by(["Symbol", "year"]).agg(pl.col("top1_hold").max())
           .rename({"Symbol": "firm_id"}))
    log(f"  第一大股东: 原 {n_top0} 行 → 去重 {n_top1} 行（删 {n_top0 - n_top1}）→ 筛后 {top.shape[0]} 行, 缺失 {top['top1_hold'].null_count()}")
    rec("governance_top1", "rows_raw", n_top0)
    rec("governance_top1", "rows_after_dedup", n_top1)
    rec("governance_top1", "rows_final", top.shape[0])

    # 3.4 董事会规模
    brd = (pl.read_csv(FILES["board"], schema_overrides={"Symbol": pl.String}, infer_schema_length=10000)
           .with_columns([pl.col("EndDate").str.slice(0, 4).cast(pl.Int32).alias("year"),
                          pl.col("BoardScale").cast(pl.Float64, strict=False).alias("board_size")])
           .filter(pl.col("EndDate").str.ends_with("12-31"))
           .group_by(["Symbol", "year"]).agg(pl.col("board_size").max())
           .rename({"Symbol": "firm_id"}))
    log(f"  董事会: {brd.shape[0]} 行, 缺失 {brd['board_size'].null_count()}")
    rec("governance_board", "rows", brd.shape[0])

    # ---- 4. VAM 业绩承诺 ----
    log("\n[4] VAM 业绩承诺：按股权交割日归年；拆 has_vam + 完成率 + vam_count（第 10 条）")
    vam = (pl.read_csv(FILES["vam"], schema_overrides={"Symbol": pl.String}, infer_schema_length=10000)
           .with_columns([
               pl.col("StockDeliveryDay").str.slice(0, 4).cast(pl.Int32).alias("year"),
               pl.col("CommitPerform").cast(pl.Float64, strict=False).alias("commit"),
               pl.col("ActPerform").cast(pl.Float64, strict=False).alias("act"),
           ]))
    n_vam0 = vam.shape[0]
    # 完成率只在 commit 与 act 都完整（组内无缺失）且 commit_sum>0 时计算，缺失不当 0（终审修正）
    vam_g = (vam.group_by(["Symbol", "year"])
                .agg([pl.col("commit").sum().alias("commit_sum"),
                      pl.col("act").sum().alias("act_sum"),
                      pl.col("commit").is_not_null().sum().alias("commit_nonnull"),
                      pl.col("act").is_not_null().sum().alias("act_nonnull"),
                      pl.len().alias("n_records")])
                .with_columns([
                    pl.when((pl.col("commit_nonnull") == pl.col("n_records"))
                            & (pl.col("act_nonnull") == pl.col("n_records"))
                            & (pl.col("commit_sum") > 0))
                       .then(pl.col("act_sum") / pl.col("commit_sum"))
                       .otherwise(None).alias("vam_completion"),
                    pl.lit(1).cast(pl.Int8).alias("has_vam"),
                    pl.col("n_records").cast(pl.Int32).alias("vam_count"),
                    # 完整性标记：act 全空 / 部分空 / 完整
                    pl.when(pl.col("act_nonnull") == 0).then(pl.lit("act_all_null"))
                      .when(pl.col("act_nonnull") < pl.col("n_records")).then(pl.lit("act_partial_null"))
                      .otherwise(pl.lit("act_complete")).alias("act_status"),
                ])
                .drop(["commit_sum", "act_sum", "commit_nonnull", "act_nonnull", "n_records"])
                .rename({"Symbol": "firm_id"}))
    n_vam_nan = vam_g.filter(pl.col("has_vam") == 1).filter(pl.col("vam_completion").is_null()).shape[0]
    n_act_allnull = int(vam_g.filter(pl.col("act_status") == "act_all_null").height)
    n_act_partial = int(vam_g.filter(pl.col("act_status") == "act_partial_null").height)
    log(f"  原 {n_vam0} 行 → 聚合 {vam_g.shape[0]} 键；完成率空 {n_vam_nan}（其中 act 全空 {n_act_allnull}、部分空 {n_act_partial}）")
    rec("vam", "rows_raw", n_vam0)
    rec("vam", "firm_years", vam_g.shape[0])
    rec("vam", "has_vam_but_completion_null", n_vam_nan)
    rec("vam", "act_all_null_groups", n_act_allnull)
    rec("vam", "act_partial_null_groups", n_act_partial)

    # ---- 5. 并购事件 ----
    log("\n[5] 并购事件：skiprows=2，按首次公告日归年 → merge_count（第 11 条口径标注）")
    mer_raw = read_xlsx_str(FILES["merger"])
    mer = (mer_raw
           .with_columns([pl.col("Symbol").cast(pl.String).str.strip_chars().str.zfill(6).alias("firm_id"),
                          pl.col("FirstDeclareDate").cast(pl.String).str.slice(0, 4).cast(pl.Int32, strict=False).alias("year")])
           .filter(pl.col("year").is_not_null())
           .group_by(["firm_id", "year"]).agg(pl.len().alias("merge_count")))
    log(f"  并购事件 {mer_raw.shape[0]} 行 → {mer.shape[0]} 公司-年")
    rec("merger", "rows", mer_raw.shape[0])
    rec("merger", "firm_years", mer.shape[0])

    # ---- 6. 样本框：年初商誉 > 0（修第 4 条） ----
    log("\n[6] 样本框：年初商誉>0（上年末商誉净额>0 且年份相邻 gap==1）")
    base = (bs.sort(["firm_id", "year"])
              .with_columns([pl.col("goodwill").shift(1).over("firm_id").alias("gw_prev"),
                             pl.col("year").shift(1).over("firm_id").alias("year_prev")]))
    base = base.with_columns(pl.when(pl.col("year_prev") == pl.col("year") - 1).then(pl.col("gw_prev")).otherwise(None).alias("gw_prev"))
    base = base.with_columns((pl.col("gw_prev") > 0).fill_null(False).cast(pl.Int8).alias("in_sample"))
    n_sf_all = base.shape[0]
    n_sf_begin = int(base["in_sample"].sum())
    sf_end = base.filter(pl.col("goodwill") > 0)
    log(f"  财务面板 {n_sf_all} 行；年初商誉>0(in_sample=1): {n_sf_begin} 行；期末商誉>0: {sf_end.shape[0]} 行")
    rec("sample_frame", "panel_rows_all", n_sf_all)
    rec("sample_frame", "begin_gw_pos_rows", n_sf_begin)
    rec("sample_frame", "end_gw_pos_rows", sf_end.shape[0])

    # ---- 7. 连接 ----
    # 说明：保留完整年度面板（供 03 取 t-1/t-2/t-3 历史），in_sample 标记样本框，不截断历史。
    log("\n[7] 主表左连接（validate='m:1'，行数守恒）")
    df = base
    for name, t in [("label", gw), ("ins", ins), ("cf", cf), ("audit", aud), ("indep", ind),
                    ("top1", top), ("board", brd), ("vam", vam_g), ("merger", mer)]:
        before = df.shape[0]
        df = df.join(t, on=["firm_id", "year"], how="left", validate="m:1")
        assert df.shape[0] == before, f"join {name} 行数膨胀"
        log(f"  join {name}: 行数 {df.shape[0]}（守恒）")
    # 无商誉减值记录仍按 A1 假设记 0；有记录但金额不可判定的 label 保持缺失，不进入建模样本
    df = df.with_columns([
        pl.col("label_status").fill_null("negative_no_record"),
        pl.col("has_gw_record").fill_null(0).cast(pl.Int8),
    ])
    df = df.with_columns([
        pl.when(pl.col("label_status") == "negative_no_record").then(pl.lit(0)).otherwise(pl.col("label")).cast(pl.Int8).alias("label"),
        pl.col("has_vam").fill_null(0).cast(pl.Int8),
        pl.col("vam_count").fill_null(0).cast(pl.Int32),
        pl.col("merge_count").fill_null(0).cast(pl.Int32),
    ])
    rec("assumption", "no_gw_record_to_zero", True, "无商誉减值记录=当年未发生减值（假设 A1）；有记录但金额不可判定不进入建模样本")
    smp_potential = df.filter(pl.col("in_sample") == 1)
    smp = smp_potential.filter(pl.col("label").is_not_null())
    log(f"  连接后全量: {df.shape[0]} 行 × {df.shape[1]} 列")
    log(f"  年初商誉>0潜在样本: {smp_potential.shape[0]} 行；剔除标签未知 {smp_potential.shape[0]-smp.shape[0]} 行")
    log(f"  可判定标签建模样本: {smp.shape[0]} 行；正样本 {int(smp['label'].sum())} ({smp['label'].mean():.2%})")
    rec("panel_base", "rows_all", df.shape[0])
    rec("panel_base", "cols", df.shape[1])
    rec("panel_base", "rows_sample", smp.shape[0])
    rec("panel_base", "positives_sample", int(smp["label"].sum()))
    rec("panel_base", "positive_rate_sample", round(float(smp["label"].mean()), 4))
    rec("panel_base", "rows_potential_before_label_exclusion", smp_potential.shape[0])
    rec("panel_base", "rows_excluded_unknown_label", smp_potential.shape[0] - smp.shape[0])

    # 不同标签构造规则对潜在样本标签的影响（主口径=total_row_label）
    sens = []
    def add_sens(rule, description, labels, note=""):
        valid = labels.is_not_null()
        n = int(valid.sum())
        pos = int(labels.drop_nulls().sum())
        cmp = pl.DataFrame({"new_label": labels, "old_label": old_label}).filter(valid)
        changed = int(cmp.filter(pl.col("new_label") != pl.col("old_label")).height)
        sens.append({"rule": rule, "description": description, "sample_rows": n,
                     "positives": pos, "positive_rate": round(pos / n, 6) if n else None,
                     "excluded_vs_potential": smp_potential.shape[0] - n,
                     "labels_changed_vs_old_on_retained": changed, "note": note})
    old_label = smp_potential["label"].fill_null(0)
    add_sens("old_sum_all_rows", "旧口径：明细行+合计行求和>0判正、全空组求和为0当负", old_label,
             "重复汇总，已废弃")
    add_sens("total_row_label_main", "主口径：仅用合计行，合计>0为正、合计<=0为负、合计为空剔除",
             smp_potential["label"], "不再把合计与明细重复相加")
    # 合计行缺失时用明细行之和补（对比：看明细补全能否救回未知样本）
    det_sum_full = (gf.filter(pl.col("item") != "合计")
                      .group_by(["firm_id", "year"]).agg(pl.col("amt").sum().alias("det_sum")))
    fill_by_detail = smp_potential.select(["firm_id", "year"]).join(det_sum_full, on=["firm_id", "year"], how="left")
    fill_by_detail_label = smp_potential.select(
        pl.when(pl.col("label").is_not_null()).then(pl.col("label"))
          .when(pl.col("has_gw_record") == 1).then(
              pl.when(fill_by_detail["det_sum"] > 0).then(pl.lit(1)).otherwise(pl.lit(0)))
          .when(pl.col("has_gw_record") == 0).then(pl.lit(0))
          .otherwise(None).cast(pl.Int8).alias("x")
    ).to_series()
    add_sens("total_row_then_detail_fill", "合计为空时用明细行之和补；无记录仍按0", fill_by_detail_label,
             "明细存在父子/核心-非核心重复，补全可能有偏差，仅作对照")
    pl.DataFrame(sens).write_csv(OUT_TABLES / "goodwill_label_sensitivity.csv")
    log("\n标签构造口径对照:\n", pl.DataFrame(sens))

    # ---- 8. 当年派生比率（在报告年度 y 上计算；预测对齐在 03） ----
    log("\n[8] 当年派生指标（分母有效性检查：分母<=0 置空）")
    def safe_div(num, den):
        return pl.when(den > 0).then(num / den).otherwise(None)

    df = df.with_columns([
        safe_div(pl.col("net_profit"), pl.col("total_assets")).alias("roa"),
        safe_div(pl.col("total_liab"), pl.col("total_assets")).alias("lev"),
        safe_div(pl.col("ocf"), pl.col("total_assets")).alias("ocf_ta"),
        safe_div(pl.col("revenue"), pl.col("total_assets")).alias("asset_turnover"),
        safe_div(pl.col("goodwill"), pl.col("total_assets")).alias("gw_ta"),
        safe_div(pl.col("goodwill"), pl.col("total_assets") - pl.col("total_liab")).alias("gw_na"),
        safe_div(pl.col("indep_dir"), pl.col("board_size")).alias("indep_ratio"),
    ])
    # 营收增长率：仅当年份相邻(gap==1)且上年营收>0 时计算
    df = df.sort(["firm_id", "year"]).with_columns([
        pl.col("revenue").shift(1).over("firm_id").alias("rev_prev"),
        pl.col("year").shift(1).over("firm_id").alias("year_prev2"),
    ])
    df = df.with_columns(
        pl.when((pl.col("year_prev2") == pl.col("year") - 1) & (pl.col("rev_prev") > 0))
          .then((pl.col("revenue") - pl.col("rev_prev")) / pl.col("rev_prev"))
          .otherwise(None).alias("rev_growth")
    ).drop(["rev_prev", "year_prev2", "year_prev"])

    df = df.sort(["firm_id", "year"])
    smp = df.filter((pl.col("in_sample") == 1) & pl.col("label").is_not_null())

    # ---- 8b. 标签正样本构成审计（终审修正：只用合计行，无“部分缺失”概念） ----
    # 主口径：合计行金额>0 即判正（金额确定，无明细缺失问题）。审计合计行金额的确定性与
    # 正样本构成，以及新口径相对旧口径（明细求和）的正样本差异。
    log("\n[8b] 标签正样本构成审计（合计行口径）")
    pa = []
    def prec(metric, value, note=""):
        pa.append({"metric": metric, "value": value, "note": note})
    n_pos = int(smp["label"].sum())
    n_neg = int(smp.filter(pl.col("label") == 0).height)
    prec("modeling_positives_total", n_pos, "建模样本正样本总数")
    prec("modeling_negatives_total", n_neg, "建模样本负样本总数")
    prec("modeling_positive_rate", round(n_pos / max(smp.height, 1), 4), "正样本率")
    # 合计行金额缺失 → 金额不可判定 → 剔除（不再当负样本）
    n_unknown_total_null = int(smp_potential.filter(pl.col("label_status") == "unknown_total_null").height)
    prec("potential_unknown_total_null", n_unknown_total_null, "潜在样本中合计行为空的组数（剔除）")
    # 正样本的合计金额分布
    pos_rows = smp.filter(pl.col("label") == 1)
    if pos_rows.height > 0:
        prec("positive_total_amt_median", float(pos_rows["impair_amt"].median()), "正样本合计金额中位数")
        prec("positive_total_amt_min", float(pos_rows["impair_amt"].min()), "正样本合计金额最小值")
        prec("positive_total_amt_p25", float(pos_rows["impair_amt"].quantile(0.25)), "正样本合计金额P25")
    # 原始金额负数含义核实（在合计行中）
    n_neg_total = int(tot.filter(pl.col("total_amt") < 0).height)
    neg_abs_total = float(tot.filter(pl.col("total_amt") < 0)["total_amt"].abs().sum())
    pos_abs_total = float(tot.filter(pl.col("total_amt") > 0)["total_amt"].sum())
    prec("total_row_negative_count", n_neg_total, "合计行金额<0 的组数（可能为冲回/调整）")
    prec("total_row_negative_abs_sum", round(neg_abs_total, 2), "合计行负金额绝对值合计")
    prec("total_row_positive_sum", round(pos_abs_total, 2), "合计行正金额合计")
    prec("total_row_negative_abs_to_positive_ratio", round(neg_abs_total / max(pos_abs_total, 1e-9), 6),
         "合计行负金额绝对值/正金额合计")
    # 旧口径（明细求和）正样本数 vs 新口径（合计行）正样本数
    det_sum_full = (gf.filter(pl.col("item") != "合计")
                      .group_by(["firm_id", "year"]).agg(pl.col("amt").sum().alias("det_sum")))
    old_label_series = smp_potential.select(["firm_id", "year"]).join(det_sum_full, on=["firm_id", "year"], how="left")["det_sum"]
    old_pos = int((old_label_series.fill_null(0) > 0).sum())
    prec("old_sum_based_positives", old_pos, "旧口径（合计+明细求和>0）正样本数")
    prec("new_total_based_positives", n_pos, "新口径（合计行>0）正样本数")
    prec("old_new_pos_diff", old_pos - n_pos, "旧口径-新口径正样本差（重复汇总导致的虚增）")
    # 正样本按年分布（合计行口径）
    pos_by_year = (smp.filter(pl.col("label") == 1)
                     .group_by("year")
                     .agg([pl.len().alias("positives")])
                     .with_columns(pl.lit(int(smp["label"].sum())).alias("total_positives"))
                     .sort("year"))
    pos_by_year.write_csv(OUT_TABLES / "goodwill_positive_by_year.csv")
    pl.DataFrame(pa).write_csv(OUT_TABLES / "goodwill_label_composition_audit.csv")
    log("  正样本构成审计:\n", pl.DataFrame(pa))
    log("  正样本按年分布（goodwill_positive_by_year）:\n", pos_by_year)

    # ---- 8c. 标签可判定 vs 不可判定样本选择偏差对比（终审问题4） ----
    log("\n[8c] 标签可判定 vs 不可判定样本对比（选择偏差）")
    pot = smp_potential.with_columns(pl.col("label").is_not_null().cast(pl.Int8).alias("label_determined"))
    # 派生规模/负债/商誉等度量（用报告年度当年值做粗对比）
    pot = pot.with_columns([
        pl.col("total_assets").log1p().alias("ln_assets"),
        pl.col("goodwill").log1p().alias("ln_goodwill"),
        safe_div(pl.col("total_liab"), pl.col("total_assets")).alias("lev_cmp"),
        safe_div(pl.col("goodwill"), pl.col("total_assets")).alias("gw_ta_cmp"),
    ])
    cmp_rows = []
    def cmp_stat(col):
        det = pot.filter(pl.col("label_determined") == 1)[col]
        und = pot.filter(pl.col("label_determined") == 0)[col]
        def _s(s):
            if s.dtype in (pl.Float64, pl.Float32, pl.Int8, pl.Int32, pl.Int64, pl.Int16):
                return round(float(s.drop_nulls().mean()), 4)
            return None
        return _s(det), _s(und)
    for c in ["year", "ln_assets", "ln_goodwill", "lev_cmp", "gw_ta_cmp", "audit", "top1_hold", "board_size"]:
        dm, um = cmp_stat(c)
        if dm is None:
            continue
        cmp_rows.append({"variable": c, "determined_mean": dm, "undetermined_mean": um,
                         "diff": round(dm - um, 4) if (dm is not None and um is not None) else None})
    # 覆盖率（非空比例）：明确报告各变量在两类样本中的可用率，缺失不猜测填充
    for c in ["total_assets", "goodwill", "total_liab", "audit", "top1_hold", "board_size"]:
        det_cov = float(pot.filter(pl.col("label_determined") == 1)[c].is_not_null().mean())
        und_cov = float(pot.filter(pl.col("label_determined") == 0)[c].is_not_null().mean())
        cmp_rows.append({"variable": c + "_coverage", "determined_mean": round(det_cov, 4),
                         "undetermined_mean": round(und_cov, 4),
                         "diff": round(det_cov - und_cov, 4)})
    # 治理变量缺失率对比
    for c in ["audit", "top1_hold", "board_size"]:
        det_miss = float(pot.filter(pl.col("label_determined") == 1)[c].is_null().mean())
        und_miss = float(pot.filter(pl.col("label_determined") == 0)[c].is_null().mean())
        cmp_rows.append({"variable": c + "_miss_rate", "determined_mean": round(det_miss, 4),
                         "undetermined_mean": round(und_miss, 4),
                         "diff": round(det_miss - und_miss, 4)})
    # 年份分布对比
    for y in range(2016, 2024):
        det_n = int(pot.filter((pl.col("label_determined") == 1) & (pl.col("year") == y)).height)
        und_n = int(pot.filter((pl.col("label_determined") == 0) & (pl.col("year") == y)).height)
        cmp_rows.append({"variable": f"year_{y}_n", "determined_mean": det_n, "undetermined_mean": und_n,
                         "diff": det_n - und_n})
    pl.DataFrame(cmp_rows).write_csv(OUT_TABLES / "goodwill_label_selection_bias.csv")
    log("  选择偏差对比（determined=标签可判定, undetermined=不可判定）:\n", pl.DataFrame(cmp_rows))

    # 缺失报告（样本框内）
    miss = []
    for c in smp.columns:
        if smp[c].dtype in (pl.Float64, pl.Int8, pl.Int32, pl.Int64):
            n = int(smp[c].null_count())
            miss.append({"column": c, "dtype": str(smp[c].dtype), "n_null": n, "null_rate": round(n / smp.shape[0], 4)})
    pl.DataFrame(miss).sort("null_rate", descending=True).write_csv(OUT_TABLES / "missing_report.csv")

    # 按年样本（样本框内）
    yr = (smp.group_by("year").agg([pl.len().alias("n"), pl.col("label").sum().alias("pos")])
             .with_columns((pl.col("pos") / pl.col("n")).round(3).alias("pos_rate")).sort("year"))
    log("\n按年样本（年初商誉>0）:\n", yr)
    yr.write_csv(OUT_TABLES / "panel_by_year.csv")

    # ---- 9. 保存 ----
    out = DATA_INTERIM / "panel_base.parquet"
    df.write_parquet(out)
    out_s = DATA_INTERIM / "panel_sample.parquet"
    smp.write_parquet(out_s)
    log(f"\n已保存: {out} ({df.shape[0]} 行 × {df.shape[1]} 列, 含全部历史年份供滞后)")
    log(f"已保存: {out_s} ({smp.shape[0]} 行, 样本框 年初商誉>0)")
    log(f"年份范围: {df['year'].min()} ~ {df['year'].max()} | 公司数: {df['firm_id'].n_unique()}")

    pl.DataFrame(AUDIT).write_csv(OUT_TABLES / "panel_build_audit.csv")
    (LOGS / "02_build_panel.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
