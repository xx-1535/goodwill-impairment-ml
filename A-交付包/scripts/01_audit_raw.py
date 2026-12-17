# -*- coding: utf-8 -*-
"""01 原始表审计：10 张原始表体检 + 样本框对照。

做法：对 10 张原始表逐张体检——行数/列数、完整重复、业务键唯一性、缺失、
      日期口径（12-31 占比）、年份范围、筛选后行数；再用「期末商誉>0」与
      「年初商誉>0」两种口径对照样本框与正样本数。原则：先核对输入与口径，
      键必须唯一，缺失不猜值。
产出：outputs/tables/sample_audit.csv（长表：表/指标/值/备注）、logs/01_audit.log
"""
import sys
from pathlib import Path

import polars as pl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import FILES, RAW, OUT_TABLES, LOGS  # noqa: E402
from _io_utils import read_xlsx_str  # noqa: E402

LOG = []
ROWS = []


def log(*args):
    msg = " ".join(str(a) for a in args)
    LOG.append(msg)
    print(msg)


def rec(table, metric, value, note=""):
    ROWS.append({"table": table, "metric": metric, "value": str(value), "note": note})


def read_csv_str(key, cols):
    return pl.read_csv(FILES[key], schema_overrides={c: pl.String for c in cols}, infer_schema_length=10000)


def section(name, df, key_cols=None):
    log(f"\n=== {name} ===")
    log(f"shape: {df.shape[0]} rows x {df.shape[1]} cols")
    log(f"columns: {df.columns}")
    rec(name, "n_rows", df.shape[0])
    rec(name, "n_cols", df.shape[1])
    if key_cols:
        k = [c for c in key_cols if c in df.columns]
        if k:
            full_dup = df.is_duplicated().sum()
            key_dup = df.select(k).is_duplicated().sum()
            log(f"完整重复行: {full_dup} | 业务键 {k} 重复行: {key_dup}")
            rec(name, "full_dup_rows", full_dup, str(k))
            rec(name, "key_dup_rows", key_dup, str(k))
    # 缺失
    nulls = {c: int(df[c].null_count()) for c in df.columns if df[c].null_count() > 0}
    log(f"含缺失列(前15): {dict(list(nulls.items())[:15])}")


def main():
    # ---------- 1. 财务三表 ----------
    for name, key, cols in [
        ("FS_Combas(资产负债表)", "bs", ["A001220000", "A001000000", "A002000000"]),
        ("FS_Comins(利润表)", "ins", ["B001101000", "B002000000"]),
        ("FS_Comscfi(现金流量表)", "cf", ["D000100000"]),
    ]:
        df = read_csv_str(key, ["Stkcd"]).with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in cols])
        section(name, df, ["Stkcd", "Accper", "Typrep"])
        log("Typrep 分布:", dict(df["Typrep"].value_counts().iter_rows()))
        rec(name, "typrep", str(dict(df["Typrep"].value_counts().iter_rows())))
        is_1231 = df["Accper"].str.ends_with("12-31").mean()
        log(f"Accper 为 12-31 占比: {is_1231:.4f} | 年份范围: {df['Accper'].min()} ~ {df['Accper'].max()}")
        rec(name, "accper_1231_share", round(is_1231, 4))
        rec(name, "year_min", df["Accper"].min())
        rec(name, "year_max", df["Accper"].max())
        # 业务筛选后
        f = (df.filter(pl.col("Typrep") == "A").filter(pl.col("Accper").str.ends_with("12-31"))
               .with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year")))
        d2 = f.select(["Stkcd", "year"]).is_duplicated().sum()
        log(f"筛 A + 12-31 后: {f.shape[0]} 行, 年范围 {f['year'].min()}-{f['year'].max()}, 键(Stkcd,year)重复: {d2}")
        rec(name, "after_filter_rows", f.shape[0])
        rec(name, "after_filter_dup", d2)

    # ---------- 2. 商誉表 ----------
    gw = read_xlsx_str(FILES["goodwill"])
    section("FN_FN015(商誉)", gw)
    log("typrep 分布:", dict(gw["typrep"].value_counts().iter_rows()))
    log("Category 分布:", dict(gw["Category"].value_counts().iter_rows()))
    log("accper 前例:", gw["accper"].head(3).to_list())
    rec("FN_FN015(商誉)", "typrep_dist", str(dict(gw["typrep"].value_counts().iter_rows())))
    rec("FN_FN015(商誉)", "category_dist", str(dict(gw["Category"].value_counts().iter_rows())))
    log(f"typrep==2 行数: {gw.filter(pl.col('typrep').cast(pl.String) == '2').shape[0]}")
    rec("FN_FN015(商誉)", "typrep2_rows", gw.filter(pl.col("typrep").cast(pl.String) == "2").shape[0])
    # 核对：typrep 筛选前后对 label 的影响
    for t in ["1", "2", None]:
        g = gw.filter(pl.col("typrep").cast(pl.String) == t) if t else gw
        log(f"  typrep={t or 'ALL'}: {g.shape[0]} 行, stkcd 例 {g['stkcd'].head(2).to_list()}, "
            f"Category=2 行 {g.filter(pl.col('Category').cast(pl.Int32) == 2).shape[0]}")

    # ---------- 3. 审计意见 ----------
    aud = read_csv_str("audit", ["Stkcd"])
    section("FIN_Audit(审计意见)", aud, ["Stkcd", "Accper"])
    log("Audittyp 分布:", dict(aud["Audittyp"].value_counts().iter_rows()))
    rec("FIN_Audit(审计意见)", "audittyp_dist", str(dict(aud["Audittyp"].value_counts().iter_rows())))
    log(f"Audittyp 缺失: {aud['Audittyp'].null_count()} | Accper 12-31 占比: {aud['Accper'].str.ends_with('12-31').mean():.4f}")
    rec("FIN_Audit(审计意见)", "audittyp_null", aud["Audittyp"].null_count())
    rec("FIN_Audit(审计意见)", "accper_1231_share", round(aud["Accper"].str.ends_with("12-31").mean(), 4))

    # ---------- 4. 独董 ----------
    ind = read_csv_str("indep", ["Symbol"])
    section("CG_ManagerShareSalary(独董)", ind, ["Symbol", "Enddate", "StatisticalCaliber"])
    log("StatisticalCaliber 分布:", dict(ind["StatisticalCaliber"].value_counts().iter_rows()))
    rec("CG_ManagerShareSalary(独董)", "caliber_dist", str(dict(ind["StatisticalCaliber"].value_counts().iter_rows())))
    ind_cal = ind.with_columns(pl.col("Enddate").str.slice(0, 4).alias("year"))
    both = (ind_cal.group_by(["Symbol", "year"]).agg(pl.col("StatisticalCaliber").n_unique().alias("n_cal"),
                                                     pl.col("IndependentDirectorNumber").n_unique().alias("n_val")))
    log(f"同公司-年出现两种口径的数量: {both.filter(pl.col('n_cal') > 1).shape[0]} / {both.shape[0]}")
    diff = both.filter((pl.col("n_cal") > 1) & (pl.col("n_val") > 1))
    log(f"两种口径且取值不同: {diff.shape[0]} ({diff.shape[0]/both.shape[0]:.1%})")
    rec("CG_ManagerShareSalary(独董)", "both_caliber_firm_years", both.filter(pl.col("n_cal") > 1).shape[0])
    rec("CG_ManagerShareSalary(独董)", "caliber_value_diff_share", round(diff.shape[0] / both.shape[0], 4))

    # ---------- 5. 第一大股东 ----------
    top = read_csv_str("top1", ["Symbol"])
    section("BDT_ExcessiveDebt(第一大股东)", top, ["Symbol", "Enddate"])
    log("ST/IsNewOrSuspend/ISBSE 分布:",
        dict(top["ST"].value_counts().iter_rows()),
        dict(top["IsNewOrSuspend"].value_counts().iter_rows()),
        dict(top["ISBSE"].value_counts().iter_rows()))
    d = top.with_columns(pl.col("Enddate").str.slice(0, 4).alias("year"))
    log(f"按 (Symbol,Enddate) 去重后: {d.unique(['Symbol', 'Enddate']).shape[0]} 行（原 {d.shape[0]}）")
    rec("BDT_ExcessiveDebt(第一大股东)", "rows_after_dedup", d.unique(["Symbol", "Enddate"]).shape[0])
    rec("BDT_ExcessiveDebt(第一大股东)", "dup_removed", d.shape[0] - d.unique(["Symbol", "Enddate"]).shape[0])
    # 去重依据核验：同 (Symbol, Enddate) 重复组内 LargestHolderRate 是否一致
    dup_chk = (d.with_columns(pl.col("LargestHolderRate").cast(pl.Float64, strict=False).alias("_rate"))
                .group_by(["Symbol", "Enddate"]).agg([
        pl.col("_rate").n_unique().alias("n_uniq"),
        pl.col("_rate").min().alias("mn"),
        pl.col("_rate").max().alias("mx"),
        pl.col("_rate").null_count().alias("n_null"),
        pl.len().alias("n_rows")]))
    dup_multi = dup_chk.filter(pl.col("n_rows") > 1)
    n_dup_groups = dup_multi.shape[0]
    n_conflict = dup_multi.filter(pl.col("n_uniq") > 1).shape[0]
    max_diff = float((dup_multi["mx"] - dup_multi["mn"]).max()) if n_dup_groups > 0 else 0.0
    n_null_mixed = dup_multi.filter((pl.col("n_null") > 0) & (pl.col("n_null") < pl.col("n_rows"))).shape[0]
    n_all_null = dup_multi.filter(pl.col("n_null") == pl.col("n_rows")).shape[0]
    log(f"重复组: {n_dup_groups} 个；组内 LargestHolderRate 不一致组数: {n_conflict}；最大差: {max_diff}；"
        f"空值/非空混合组数: {n_null_mixed}；全空组数: {n_all_null}")
    rec("BDT_ExcessiveDebt(第一大股东)", "dup_groups", n_dup_groups)
    rec("BDT_ExcessiveDebt(第一大股东)", "dup_groups_rate_conflict", n_conflict)
    rec("BDT_ExcessiveDebt(第一大股东)", "dup_groups_rate_max_diff", max_diff)
    rec("BDT_ExcessiveDebt(第一大股东)", "dup_groups_rate_null_mixed", n_null_mixed)
    rec("BDT_ExcessiveDebt(第一大股东)", "dup_groups_rate_all_null", n_all_null)
    # 标记列（ST / IsNewOrSuspend / ISBSE）在重复组内的变化情况
    flag_chk = (d.group_by(["Symbol", "Enddate"]).agg([
        pl.col("ST").n_unique().alias("nst"),
        pl.col("IsNewOrSuspend").n_unique().alias("nnew"),
        pl.col("ISBSE").n_unique().alias("nisbse"),
        pl.len().alias("n_rows")])).filter(pl.col("n_rows") > 1)
    n_st_var = flag_chk.filter(pl.col("nst") > 1).shape[0]
    n_new_var = flag_chk.filter(pl.col("nnew") > 1).shape[0]
    n_isbse_var = flag_chk.filter(pl.col("nisbse") > 1).shape[0]
    log(f"重复组标记列变化: ST 变化 {n_st_var} 组；IsNewOrSuspend 变化 {n_new_var} 组；ISBSE 变化 {n_isbse_var} 组")
    dd = d.unique(["Symbol", "Enddate"], keep="first")
    n_empty = int((dd["LargestHolderRate"].cast(pl.String) == "").sum())
    # 单独输出去重审计表（供复核）
    top1_rows = [
        {"metric": "n_rows_raw", "value": d.shape[0], "note": "原始行数（246176）"},
        {"metric": "n_unique_keys", "value": d.select(["Symbol", "Enddate"]).unique().shape[0], "note": "(Symbol, Enddate) 唯一键数"},
        {"metric": "n_removed_rows", "value": d.shape[0] - dd.shape[0], "note": "去重删除行数"},
        {"metric": "n_dup_groups", "value": n_dup_groups, "note": "含重复的 (Symbol, Enddate) 组数"},
        {"metric": "n_dup_groups_rate_equal", "value": n_dup_groups - n_conflict, "note": "组内 LargestHolderRate 完全一致的组数"},
        {"metric": "n_dup_groups_rate_conflict", "value": n_conflict, "note": "组内 LargestHolderRate 不一致的组数"},
        {"metric": "rate_max_diff_in_dup_group", "value": max_diff, "note": "重复组内持股比例极差的最大值"},
        {"metric": "n_dup_groups_rate_null_mixed", "value": n_null_mixed, "note": "重复组内持股比例空值/非空值混合的组数（须为 0）"},
        {"metric": "n_dup_groups_rate_all_null", "value": n_all_null, "note": "重复组内持股比例全为空的组数"},
        {"metric": "n_dup_groups_ST_varies", "value": n_st_var, "note": "重复组内 ST 标记存在变化的组数"},
        {"metric": "n_dup_groups_IsNewOrSuspend_varies", "value": n_new_var, "note": "重复组内 IsNewOrSuspend 标记存在变化的组数"},
        {"metric": "n_dup_groups_ISBSE_varies", "value": n_isbse_var, "note": "重复组内 ISBSE 标记存在变化的组数"},
        {"metric": "n_rows_after_dedup", "value": dd.shape[0], "note": "去重后行数"},
        {"metric": "n_missing_rate_after_dedup", "value": dd["LargestHolderRate"].null_count(), "note": "去重后 LargestHolderRate 缺失"},
        {"metric": "n_empty_string_rate_after_dedup", "value": n_empty, "note": "去重后 LargestHolderRate 空字符串"},
    ]
    pl.DataFrame(top1_rows).write_csv(OUT_TABLES / "top1_dedup_audit.csv")
    log(f"去重后 LargestHolderRate 缺失: {dd['LargestHolderRate'].null_count()} | "
        f"空字符串: {(dd['LargestHolderRate'].cast(pl.String) == '').sum()}")
    log(f"Enddate 12-31 占比: {dd['Enddate'].str.ends_with('12-31').mean():.4f}")

    # ---------- 6. 董事会 ----------
    brd = read_csv_str("board", ["Symbol"])
    section("OFDI_GOVERNINFO(董事会规模)", brd, ["Symbol", "EndDate"])
    log(f"EndDate 12-31 占比: {brd['EndDate'].str.ends_with('12-31').mean():.4f}")
    log(f"BoardScale 缺失: {brd['BoardScale'].null_count()} | 取值例: {sorted(set(brd['BoardScale'].drop_nulls().to_list()))[:10]}")

    # ---------- 7. VAM ----------
    vam = read_csv_str("vam", ["Symbol"])
    section("VAM_PERFORMACT(业绩承诺)", vam, ["Symbol", "StockDeliveryDay"])
    for c in ["CommitPerform", "ActPerform"]:
        log(f"{c} 缺失: {vam[c].null_count()}")
        rec("VAM_PERFORMACT(业绩承诺)", f"{c}_null", vam[c].null_count())
    vam2 = vam.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in ["CommitPerform", "ActPerform"]])
    log(f"CommitPerform <=0: {vam2.filter(pl.col('CommitPerform') <= 0).shape[0]} | "
        f"ActPerform <0: {vam2.filter(pl.col('ActPerform') < 0).shape[0]}")
    log(f"StockDeliveryDay 范围: {vam['StockDeliveryDay'].min()} ~ {vam['StockDeliveryDay'].max()}")

    # ---------- 8. 并购事件 ----------
    log("\n=== VAM_MergerEvent(并购事件) ===")
    merp = read_xlsx_str(FILES["merger"])
    log(f"read_xlsx_str(跳过前3行表头) shape: {merp.shape}; 前2行: {merp.head(2).rows()}")
    log(f"rows: {merp.shape[0]} | 唯一 EventID: {merp['EventID'].n_unique()} | 日期范围: "
        f"{merp['FirstDeclareDate'].min()} ~ {merp['FirstDeclareDate'].max()}")
    rec("VAM_MergerEvent(并购事件)", "n_rows", merp.shape[0])
    rec("VAM_MergerEvent(并购事件)", "unique_event", merp["EventID"].n_unique())

    # ---------- 9. 样本框对照（期末商誉 vs 年初商誉） ----------
    log("\n=== 样本框对照 ===")
    bs = (read_csv_str("bs", ["Stkcd"])
          .filter(pl.col("Typrep") == "A").filter(pl.col("Accper").str.ends_with("12-31"))
          .with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year"),
                        pl.col("A001220000").cast(pl.Float64, strict=False).alias("goodwill"))
          .group_by(["Stkcd", "year"]).agg(pl.col("goodwill").max())
          .sort(["Stkcd", "year"]))
    g = (gw.filter(pl.col("typrep").cast(pl.String) == "1")
           .with_columns(pl.col("Category").cast(pl.Int32),
                         pl.col("accper").cast(pl.String).str.slice(0, 4).cast(pl.Int32).alias("year"),
                         pl.col("stkcd").cast(pl.String).str.zfill(6).alias("Stkcd"),
                         pl.col("FN_Fn01503").cast(pl.Float64, strict=False).alias("amt"))
           .filter((pl.col("Category") == 2) & (pl.col("accper").cast(pl.String).str.ends_with("12-31")))
           .group_by(["Stkcd", "year"]).agg(pl.col("amt").sum().alias("impair_amt")))
    g = g.with_columns((pl.col("impair_amt") > 0).cast(pl.Int8).alias("label"))
    # 期末商誉>0
    a = bs.filter(pl.col("goodwill") > 0).join(g, on=["Stkcd", "year"], how="left")
    a = a.with_columns(pl.col("label").fill_null(0))
    log(f"期末商誉>0: {a.shape[0]} 行, 正样本 {a['label'].sum()} ({a['label'].mean():.2%})")
    rec("sample_frame", "end_gw_pos_rows", a.shape[0])
    rec("sample_frame", "end_gw_pos_positives", int(a["label"].sum()))
    # 年初商誉>0：上年末商誉>0 且 年份相邻
    b = (bs.with_columns([pl.col("goodwill").shift(1).over("Stkcd").alias("gw_prev"),
                          pl.col("year").shift(1).over("Stkcd").alias("year_prev")])
           .filter((pl.col("year_prev") == pl.col("year") - 1) & (pl.col("gw_prev") > 0))
           .join(g, on=["Stkcd", "year"], how="left")
           .with_columns(pl.col("label").fill_null(0)))
    log(f"年初商誉>0(gap==1): {b.shape[0]} 行, 正样本 {b['label'].sum()} ({b['label'].mean():.2%})")
    rec("sample_frame", "begin_gw_pos_rows", b.shape[0])
    rec("sample_frame", "begin_gw_pos_positives", int(b["label"].sum()))
    log(f"样本框差异(年初-期末): 正样本差 {int(b['label'].sum()) - int(a['label'].sum())}，行数差 {b.shape[0] - a.shape[0]}")
    rec("sample_frame", "pos_diff_begin_minus_end", int(b["label"].sum()) - int(a["label"].sum()))
    yb = b.group_by("year").agg(pl.len().alias("n"), pl.col("label").sum().alias("pos")).sort("year")
    log("年初商誉>0 按年:\n", yb)

    # 保存
    pl.DataFrame(ROWS).write_csv(OUT_TABLES / "sample_audit.csv")
    (LOGS / "01_audit.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n已保存: {OUT_TABLES / 'sample_audit.csv'}")


if __name__ == "__main__":
    main()
