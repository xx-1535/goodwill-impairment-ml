# -*- coding: utf-8 -*-
"""09 年报公告日时点校验：读取定期报告实际公告日期，检查特征所用年报是否在决策日前已披露。

做法：
  - 读取 CSMAR「年、中、季报基本情况」表（IAR_Rept.xlsx），只保留 Reptyp==4（年报），
    校验 (证券代码, 统计截止日期) 唯一、公告日期无缺失/占位符，代码统一为 6 位字符串
  - 对每个样本 (firm_id, t)，匹配 t-1、t-2、t-3 会计年度年报的公告日期
  - 决策日 = t 年 12 月 31 日（年末识别 t 年商誉减值风险，此时 t-1 年报及更早报告应已披露）；
    规则：公告日期必须严格早于决策日（保守排除同日）；同时核查标签对应 t 年年报的公告日
    是否晚于决策日（确保决策时减值信息尚未披露，否则即标签泄漏）
  - 匹配不到公告日期的样本标记为「未核实」，保留在样本中不删除（记录数量与占比）
产出：
  - data/interim/panel_announce_dates.parquet（逐样本：三个滞后年的公告日、决策日、可用/时点标记）
  - outputs/tables/announce_date_audit.csv（汇总审计：覆盖、缺失、晚于决策日的数量）
  - logs/09_announce_date_check.log
"""
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import FILES, DATA_INTERIM, OUT_TABLES, LOGS  # noqa: E402
from _io_utils import read_xlsx_str  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def main():
    log("=" * 70)
    log("09 年报公告日时点校验")
    log("=" * 70)

    raw = read_xlsx_str(FILES["announce"])
    log(f"原始表: {raw.shape[0]} 行 × {raw.shape[1]} 列: {raw.columns}")
    rep_dist = dict(raw["Reptyp"].value_counts().iter_rows())
    log(f"报告类型分布 (1=一季/2=中报/3=三季/4=年报): {rep_dist}")

    ann = raw.filter(pl.col("Reptyp") == "4")
    n_ann = ann.shape[0]
    dup_n = ann.select(["Stkcd", "Accper"]).is_duplicated().sum()
    n_null_annodt = ann.filter(pl.col("Annodt").is_null()).shape[0]
    n_placeholder = ann.filter(pl.col("Annodt").str.contains("-00")).shape[0]
    log(f"年报行数 {n_ann}；键重复 {dup_n}；公告日期缺失 {n_null_annodt}；含 -00 占位 {n_placeholder}")
    assert dup_n == 0, "年报 (Stkcd, Accper) 存在重复"
    assert n_null_annodt == 0, "年报公告日期存在缺失"

    ann = (ann.with_columns([
               pl.col("Stkcd").str.zfill(6).alias("firm_id"),
               pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("ry"),
               pl.col("Annodt").str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False).alias("ann_date"),
           ])
           .select(["firm_id", "ry", "ann_date"]))
    assert ann["ann_date"].null_count() == 0, "公告日期解析失败"
    log(f"年报覆盖: {ann['firm_id'].n_unique()} 家公司, 会计年度 {ann['ry'].min()}–{ann['ry'].max()}")

    ps = pl.read_parquet(DATA_INTERIM / "panel_sample.parquet").select(["firm_id", "year", "label"])
    out = ps
    for lag in (1, 2, 3):
        lag_ann = ann.select([
            pl.col("firm_id"),
            (pl.col("ry") + lag).alias("year"),
            pl.col("ann_date").alias(f"ann_date_lag{lag}"),
        ])
        out = out.join(lag_ann, on=["firm_id", "year"], how="left")

    out = out.with_columns(pl.date(pl.col("year"), 12, 31).alias("decision_date"))
    for lag in (1, 2, 3):
        out = out.with_columns([
            pl.col(f"ann_date_lag{lag}").is_not_null().alias(f"ann_available_lag{lag}"),
            (pl.col(f"ann_date_lag{lag}").is_not_null() &
             (pl.col(f"ann_date_lag{lag}") < pl.col("decision_date"))).alias(f"timing_ok_lag{lag}"),
        ])
    out = out.with_columns([
        pl.col("timing_ok_lag1").alias("date_verified_lag1"),
        (pl.col("decision_date") - pl.col("ann_date_lag1")).dt.total_days().alias("days_before_decision_lag1"),
    ])
    # 标签年度（t 年）年报的公告日：核查决策日时减值信息是否尚未披露
    label_ann = ann.select([pl.col("firm_id"), pl.col("ry").alias("year"),
                            pl.col("ann_date").alias("label_ann_date")])
    out = out.join(label_ann, on=["firm_id", "year"], how="left")
    out = out.with_columns([
        pl.col("label_ann_date").is_not_null().alias("label_ann_available"),
        (pl.col("label_ann_date").is_not_null() &
         (pl.col("label_ann_date") <= pl.col("decision_date"))).alias("label_disclosed_at_decision"),
        (pl.col("label_ann_date") - pl.col("decision_date")).dt.total_days().alias("label_days_after_decision"),
    ])
    out.write_parquet(DATA_INTERIM / "panel_announce_dates.parquet")

    audit = []

    def rec(metric, value, note=""):
        audit.append({"metric": metric, "value": value, "note": note})

    rec("iar_rows_total", raw.shape[0], "IAR_Rept.xlsx 全部报告记录（年/中/季报）")
    rec("iar_rows_annual", n_ann, "Reptyp==4 年报记录")
    rec("iar_rows_non_annual", raw.shape[0] - n_ann, "中报/季报记录（校验时过滤）")
    rec("iar_annual_dup_keys", int(dup_n), "(Stkcd, Accper) 重复键")
    rec("iar_annual_annodt_missing", n_null_annodt, "年报公告日期缺失")
    rec("iar_annual_annodt_placeholder_00", n_placeholder, "公告日期含 -00 占位符")
    rec("iar_firms", int(ann["firm_id"].n_unique()), "覆盖公司数")
    rec("iar_year_min", int(ann["ry"].min()), "年报会计年度最小值")
    rec("iar_year_max", int(ann["ry"].max()), "年报会计年度最大值")
    rec("sample_rows", out.shape[0], "建模样本（年初商誉>0，2016–2023）")
    rec("decision_date_rule", "t-12-31", "决策日=t 年 12 月 31 日；要求公告日 < 决策日（保守排除同日）")
    for lag in (1, 2, 3):
        avail = int(out[f"ann_available_lag{lag}"].sum())
        miss = out.shape[0] - avail
        late = int((out[f"ann_available_lag{lag}"] & ~out[f"timing_ok_lag{lag}"]).sum())
        rec(f"lag{lag}_available", avail, f"t-{lag} 年报公告日可匹配")
        rec(f"lag{lag}_missing", miss, f"t-{lag} 年报公告日未匹配（标记未核实，不删除）")
        rec(f"lag{lag}_late_vs_decision", late, f"t-{lag} 年报公告日晚于决策日的样本数")
    miss_firms = int(out.filter(~pl.col("ann_available_lag1"))["firm_id"].n_unique())
    rec("lag1_missing_firms", miss_firms, "t-1 公告日未匹配的公司数")
    rec("lag1_missing_share", round(float((~out["ann_available_lag1"]).mean()), 4), "t-1 公告日未匹配占比")
    rec("lag1_verified_share", round(float(out["timing_ok_lag1"].mean()), 4), "t-1 公告日已匹配且早于决策日的占比")
    med_days = out.filter(pl.col("days_before_decision_lag1").is_not_null())["days_before_decision_lag1"].median()
    min_days = out.filter(pl.col("days_before_decision_lag1").is_not_null())["days_before_decision_lag1"].min()
    rec("lag1_days_before_decision_median", float(med_days), "t-1 年报公告日距决策日天数（中位数）")
    rec("lag1_days_before_decision_min", float(min_days), "t-1 年报公告日距决策日天数（最小值）")
    lab_avail = int(out["label_ann_available"].sum())
    lab_disc = int(out["label_disclosed_at_decision"].sum())
    rec("label_year_available", lab_avail, "标签年度（t 年）年报公告日可匹配")
    rec("label_year_missing", out.shape[0] - lab_avail, "标签年度年报公告日未匹配（标记未核实）")
    rec("label_year_disclosed_on_or_before_decision", lab_disc, "决策日当天或之前已披露 t 年年报的样本数（须为 0，否则标签泄漏）")
    lab_days = out.filter(pl.col("label_days_after_decision").is_not_null())["label_days_after_decision"]
    rec("label_days_after_decision_min", float(lab_days.min()), "t 年年报公告日距决策日天数（最小值，>0 表示决策时尚未披露）")
    rec("label_days_after_decision_median", float(lab_days.median()), "t 年年报公告日距决策日天数（中位数）")
    pl.DataFrame(audit).write_csv(OUT_TABLES / "announce_date_audit.csv")

    log("\n审计摘要:")
    for r in audit:
        log(f"  {r['metric']}: {r['value']}  {r['note']}")
    log(f"\n逐样本表 → {DATA_INTERIM / 'panel_announce_dates.parquet'}")
    log(f"审计表 → {OUT_TABLES / 'announce_date_audit.csv'}")
    (LOGS / "09_announce_date_check.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
