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

    # ---- 2. 商誉表 + 标签 ----
    log("\n[2] 商誉表 FN_FN015：typrep==1 合并报表、Category==2 减值准备，本期增加额求和→label")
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
    gw = (gw.filter(pl.col("typrep") == "1")
            .filter(pl.col("accper").cast(pl.String).str.ends_with("12-31"))
            .filter(pl.col("Category") == 2)
            .group_by(["firm_id", "year"])
            .agg(pl.col("amt").sum().alias("impair_amt")))
    gw = gw.with_columns((pl.col("impair_amt") > 0).cast(pl.Int8).alias("label"))
    log(f"  原 {n_gw_raw} 行, 剔 typrep==2 共 {n_t2} 行 → 聚合后 {gw.shape[0]} 公司-年, 减值公司-年 {int(gw['label'].sum())}")
    rec("goodwill", "rows_raw", n_gw_raw)
    rec("goodwill", "typrep2_rows_removed", n_t2)
    rec("goodwill", "firm_years_labeled", gw.shape[0])
    rec("goodwill", "positives", int(gw["label"].sum()))
    log(f"  负值/零值 impair_amt 行: {gw.filter(pl.col('impair_amt') <= 0).shape[0]}")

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
    vam_g = (vam.group_by(["Symbol", "year"])
                .agg([pl.col("commit").sum().alias("commit_sum"),
                      pl.col("act").sum().alias("act_sum"),
                      pl.col("act").is_not_null().sum().alias("act_nonnull"),
                      pl.len().alias("vam_count")])
                .with_columns([
                    (pl.when(pl.col("commit_sum") > 0)
                       .then(pl.col("act_sum") / pl.col("commit_sum"))
                       .otherwise(None)).alias("vam_completion"),
                    pl.lit(1).cast(pl.Int8).alias("has_vam"),
                ])
                .drop(["commit_sum", "act_sum", "act_nonnull"])
                .rename({"Symbol": "firm_id"}))
    n_vam_nan = vam_g.filter(pl.col("has_vam") == 1).filter(pl.col("vam_completion").is_null()).shape[0]
    log(f"  原 {n_vam0} 行 → 聚合 {vam_g.shape[0]} 键；有对赌但完成率空: {n_vam_nan} 个公司-年")
    rec("vam", "rows_raw", n_vam0)
    rec("vam", "firm_years", vam_g.shape[0])
    rec("vam", "has_vam_but_completion_null", n_vam_nan)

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
    # 假设填充（第 12 条，写入 data_dictionary）
    df = df.with_columns([
        pl.col("label").fill_null(0).cast(pl.Int8),
        pl.col("has_vam").fill_null(0).cast(pl.Int8),
        pl.col("vam_count").fill_null(0).cast(pl.Int32),
        pl.col("merge_count").fill_null(0).cast(pl.Int32),
    ])
    rec("assumption", "label_null_to_zero", True, "商誉表无减值记录=当年未发生减值（仅样本框内使用）")
    smp = df.filter(pl.col("in_sample") == 1)
    log(f"  连接后全量: {df.shape[0]} 行 × {df.shape[1]} 列")
    log(f"  样本框(in_sample=1): {smp.shape[0]} 行；正样本 {int(smp['label'].sum())} ({smp['label'].mean():.2%})")
    rec("panel_base", "rows_all", df.shape[0])
    rec("panel_base", "cols", df.shape[1])
    rec("panel_base", "rows_sample", smp.shape[0])
    rec("panel_base", "positives_sample", int(smp["label"].sum()))
    rec("panel_base", "positive_rate_sample", round(float(smp["label"].mean()), 4))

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
    smp = df.filter(pl.col("in_sample") == 1)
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
