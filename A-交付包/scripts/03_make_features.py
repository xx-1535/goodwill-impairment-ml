# -*- coding: utf-8 -*-
"""03 特征工程：时点对齐（预测 t 年只用 t-1 及更早），滞后 gap==1，3 年滚动=t-1..t-3。

做法：
  - 只用预测年 t 之前已披露的信息：滞后取 t-1、t-2 值，且要求年份连续相邻
    （中间缺年则置空，不跨缺口取值）
  - 3 年滚动均值取 t-1..t-3：先对年度序列 rolling(3, min_samples=3) 再 shift(1)，
    三年不全则保留缺失、不填零
  - 分片 t-1 / t-2 两套特征表，用于主模型与时间衰减对比
产出：
  - data/processed/features_t1.parquet  （X = t-1 及更早；含 label/split 标记）
  - data/processed/features_t2.parquet  （X = t-2 及更早；用于时间衰减对比）
  - outputs/tables/feature_list.csv
  - logs/03_make_features.log
"""
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_INTERIM, DATA_PROCESSED, OUT_TABLES, LOGS  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


# 年度基础变量（报告年度 y 的当年值）
ANNUAL_VARS = [
    # 财务
    "roa", "lev", "ocf_ta", "asset_turnover", "gw_ta", "gw_na", "rev_growth",
    "ln_goodwill", "ln_total_assets", "ln_revenue", "ln_ocf", "slog_net_profit",
    # 治理
    "top1_hold", "board_size", "indep_ratio", "audit",
    # 并购（vam_completion 因披露时点未验证 + 缺失不当0，不作为主特征，仅保留 has_vam/vam_count/merge_count 作交易事件粗代理）
    "has_vam", "vam_count", "merge_count",
]

# 分组（用于消融：财务 vs +治理 vs +并购）
GROUPS = {
    "financial": ["roa", "lev", "ocf_ta", "asset_turnover", "gw_ta", "gw_na", "rev_growth",
                  "ln_goodwill", "ln_total_assets", "ln_revenue", "ln_ocf", "slog_net_profit"],
    "governance": ["top1_hold", "board_size", "indep_ratio", "audit"],
    "ma": ["has_vam", "vam_count", "merge_count"],
}


def add_annual_vars(df):
    """生成金额类 log 变换（负净利润用 sign*log1p(|x|)，修审计第 8 条）。"""
    def ln_pos(c):
        return pl.when(pl.col(c) > 0).then(pl.col(c).log1p()).otherwise(None)

    df = df.with_columns([
        ln_pos("goodwill").alias("ln_goodwill"),
        ln_pos("total_assets").alias("ln_total_assets"),
        ln_pos("revenue").alias("ln_revenue"),
        ln_pos("ocf").alias("ln_ocf"),
        (pl.col("net_profit").sign() * (pl.col("net_profit").abs().log1p())).alias("slog_net_profit"),
    ])
    return df


def build_lag_table(df, k):
    """为每个 (firm_id, year) 构造来自 year-k 的特征，及 year-k..year-k-2 的 3 年滚动均值。

    对齐规则：只有 year-k 存在且与 year 相邻（gap 连续）时才取值；否则保留缺失。
    3 年滚动要求 year-k、year-k-1、year-k-2 三年连续存在（min_samples=3），缺期保留缺失不填零。
    """
    d = df.sort(["firm_id", "year"])
    # 年份连续标记：_y{j} = 向前 j 行的年份
    contig_exprs = []
    for j in (1, 2, 3):
        contig_exprs.append(pl.when(pl.col("year").shift(j).over("firm_id") == pl.col("year") - j)
                              .then(1).otherwise(0).alias(f"_c{j}"))
    d = d.with_columns(contig_exprs)
    # 累积连续标记：_ok1 <=> y-1 存在；_ok2 <=> y-1,y-2 存在；_ok3 <=> y-1..y-3 存在
    d = d.with_columns([
        pl.when(pl.col("_c1") == 1).then(1).otherwise(0).alias("_ok1"),
        pl.when((pl.col("_c1") == 1) & (pl.col("_c2") == 1)).then(1).otherwise(0).alias("_ok2"),
        pl.when((pl.col("_c1") == 1) & (pl.col("_c2") == 1) & (pl.col("_c3") == 1)).then(1).otherwise(0).alias("_ok3"),
    ])
    if k == 2:
        # k=2 的 3 年滚动需要 y-1..y-4 连续
        d = d.with_columns(pl.when(pl.col("year").shift(4).over("firm_id") == pl.col("year") - 4)
                             .then(1).otherwise(0).alias("_c4"))
        d = d.with_columns(pl.when((pl.col("_ok3") == 1) & (pl.col("_c4") == 1)).then(1).otherwise(0).alias("_ok4"))

    exprs = []
    for v in ANNUAL_VARS:
        # 单年值：向过去 k 行（要求年份连续）
        exprs.append(pl.when(pl.col(f"_ok{k}") == 1).then(pl.col(v).shift(k).over("firm_id")).otherwise(None)
                       .alias(f"{v}_t{k}"))
        # 3 年滚动均值：年度序列先 rolling(3, min_samples=3)（含自身及前 2 年），再 shift(k)
        roll = pl.col(v).rolling_mean(window_size=3, min_samples=3).over("firm_id")
        cond = (pl.col("_ok3") == 1) if k == 1 else (pl.col("_ok4") == 1)
        exprs.append(pl.when(cond).then(roll.shift(k).over("firm_id")).otherwise(None)
                       .alias(f"{v}_t{k}_3yr"))
    d = d.with_columns(exprs)
    return d


def main():
    log("=" * 70)
    log("03 特征工程：时点对齐（t-1 / t-2，3 年滚动 = 先 rolling(3, min_samples=3) 再 shift(k)）")
    log("=" * 70)

    base = pl.read_parquet(DATA_INTERIM / "panel_base.parquet").sort(["firm_id", "year"])
    log(f"输入 panel_base: {base.shape[0]} 行 × {base.shape[1]} 列, 年份 {base['year'].min()}-{base['year'].max()}")
    base = add_annual_vars(base)
    log(f"年度变量 {len(ANNUAL_VARS)} 个: {ANNUAL_VARS}")

    for k in (1, 2):
        log(f"\n--- 构造 t-{k} 特征表 ---")
        d = build_lag_table(base, k)
        feat_cols = [c for c in d.columns if c.endswith(f"_t{k}") or c.endswith(f"_t{k}_3yr")]
        log(f"特征列数: {len(feat_cols)}")
        # 仅保留年初商誉>0且标签可判定的行，预测年份 2016–2023；金额未知不猜作0
        d = d.filter((pl.col("in_sample") == 1) & pl.col("label").is_not_null())
        log(f"样本框(in_sample=1): {d.shape[0]} 行, 年份 {d['year'].min()}-{d['year'].max()}")
        keep = ["firm_id", "year", "label"] + feat_cols
        out = d.select(keep)
        # 年份限定：2016-2023（2015 无历史不进；2023 为最后测试年）
        out = out.filter((pl.col("year") >= 2016) & (pl.col("year") <= 2023))
        log(f"限定 2016–2023 后: {out.shape[0]} 行, 正样本 {int(out['label'].sum())} ({out['label'].mean():.2%})")
        path = DATA_PROCESSED / f"features_t{k}.parquet"
        out.write_parquet(path)
        log(f"已保存: {path} ({out.shape[0]} 行 × {out.shape[1]} 列)")

        # 缺失率（仅样本框内），输出
        miss = []
        for c in feat_cols:
            n = int(out[c].null_count())
            miss.append({"feature": c, "n_null": n, "null_rate": round(n / out.shape[0], 4)})
        pl.DataFrame(miss).sort("null_rate", descending=True).write_csv(OUT_TABLES / f"feature_missing_t{k}.csv")

        if k == 1:
            # 特征清单（含分组）
            fl = []
            for g, vs in GROUPS.items():
                for v in vs:
                    fl.append({"feature": f"{v}_t1", "group": g, "source_var": v, "kind": "lag1", "available": "t-1"})
                    fl.append({"feature": f"{v}_t1_3yr", "group": g, "source_var": v, "kind": "roll3", "available": "t-1..t-3"})
            pl.DataFrame(fl).write_csv(OUT_TABLES / "feature_list.csv")
            log(f"特征清单: {len(fl)} 个 → outputs/tables/feature_list.csv")

    (LOGS / "03_make_features.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
