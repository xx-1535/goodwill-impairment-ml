# -*- coding: utf-8 -*-
"""
商誉减值风险预测 · 数据清洗脚本（第一版）
把 11 张分散表清洗成「公司-年度」宽表面板。
范围：财务三表 + 商誉标签 + 治理四表（审计/独董/第一大股东/董事会规模）
      + 业绩承诺(对赌) + 并购事件 + 派生指标 + 滞后滚动 + 缩尾。
"""
import polars as pl
import pandas as pd

DATA = r"C:\Users\jiangyf\Desktop\机器学习小组作业数据"
OUT  = r"C:\Users\jiangyf\Desktop\经济金融机器学习课程作业\小组作业"

def log(msg):
    print(msg)

# ============ Step 1: 财务三表（筛合并年报，提取 year，重命名） ============
log("Step 1: 读入财务三表，筛合并报表(A) + 年报(12-31)")

def load_fin(fn):
    df = pl.read_csv(f"{DATA}/{fn}", schema_overrides={"Stkcd": pl.String})
    df = (df.filter(pl.col("Typrep") == "A")
            .filter(pl.col("Accper").str.ends_with("12-31"))
            .with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year")))
    num_cols = [c for c in df.columns if c not in ("Stkcd", "ShortName", "Accper", "Typrep", "year")]
    df = df.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in num_cols])
    return df.select(["Stkcd", "year"] + num_cols)

bs  = load_fin("资产负债表/FS_Combas.csv").rename({
        "A001220000": "goodwill", "A001000000": "total_assets", "A002000000": "total_liab"})
ins = load_fin("利润表/FS_Comins.csv").rename({
        "B001101000": "revenue", "B002000000": "net_profit"})
cf  = load_fin("现金流量表/FS_Comscfi.csv").rename({
        "D000100000": "ocf"})

log(f"  资产负债表年报 {bs.shape[0]} 行, 利润表 {ins.shape[0]} 行, 现金流 {cf.shape[0]} 行")

# ============ Step 2: 商誉减值标签 ============
log("Step 2: 构建商誉减值标签（Category=2 减值准备，本期增加>0 → label=1）")
g = pd.read_excel(f"{DATA}/商誉(1)/FN_FN015.xlsx")
g = g[pd.to_numeric(g["Category"], errors="coerce").notna()].copy()   # 剔除脏行
g["Category"] = g["Category"].astype(int)
g["amt"] = pd.to_numeric(g["FN_Fn01503"], errors="coerce")
g = g[g["Category"] == 2]
g["year"] = g["accper"].astype(str).str[:4].astype(int)
g_pl = pl.DataFrame({
    "Stkcd": g["stkcd"].astype(str).str.zfill(6),
    "year":  g["year"],
    "impair_amt": g["amt"].fillna(0.0),
}).group_by(["Stkcd", "year"]).agg(pl.col("impair_amt").sum())
g_pl = g_pl.with_columns((pl.col("impair_amt") > 0).cast(pl.Int8).alias("label"))
log(f"  减值公司-年度 {g_pl.filter(pl.col('label')==1).shape[0]} 个, 减值公司 {g_pl.filter(pl.col('label')==1)['Stkcd'].n_unique()} 家")

# ============ Step 3: 治理四表 ============
log("Step 3: 治理表清洗")

# 审计意见（标准无保留=0，其余非标=1）
aud = pl.read_csv(f"{DATA}/审计意见类型/FIN_Audit.csv", schema_overrides={"Stkcd": pl.String})
aud = (aud.with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year"))
          .with_columns((pl.col("Audittyp") != "标准无保留意见").cast(pl.Int8).alias("audit"))
          .group_by(["Stkcd", "year"]).agg(pl.col("audit").max()))

# 独董人数
indep = pl.read_csv(f"{DATA}/独立董事人数/CG_ManagerShareSalary.csv", schema_overrides={"Symbol": pl.String})
indep = (indep.with_columns(pl.col("Enddate").str.slice(0, 4).cast(pl.Int32).alias("year"),
                            pl.col("IndependentDirectorNumber").cast(pl.Int32, strict=False))
              .group_by(["Symbol", "year"])
              .agg(pl.col("IndependentDirectorNumber").max().alias("indep_dir")))

# 第一大股东持股
top1 = pl.read_csv(f"{DATA}/第一大股东持股/BDT_ExcessiveDebt.csv", schema_overrides={"Symbol": pl.String})
top1 = (top1.with_columns(pl.col("Enddate").str.slice(0, 4).cast(pl.Int32).alias("year"),
                          pl.col("LargestHolderRate").cast(pl.Float64, strict=False))
            .group_by(["Symbol", "year"])
            .agg(pl.col("LargestHolderRate").max().alias("top1_hold")))

# 董事会规模
board = pl.read_csv(f"{DATA}/董事会规模/OFDI_GOVERNINFO.csv", schema_overrides={"Symbol": pl.String})
board = (board.with_columns(pl.col("EndDate").str.slice(0, 4).cast(pl.Int32).alias("year"),
                            pl.col("BoardScale").cast(pl.Int32, strict=False))
              .group_by(["Symbol", "year"])
              .agg(pl.col("BoardScale").max().alias("board_size")))

for name, t in [("审计", aud), ("独董", indep), ("第一大股东", top1), ("董事会", board)]:
    log(f"  {name}: {t.shape[0]} 行")

# 统一治理表键名
for t in (indep, top1, board):
    t = t.rename({"Symbol": "Stkcd"})

# ============ Step 3b: 业绩承诺(对赌) + 并购事件 ============
log("Step 3b: 业绩承诺(对赌) 完成率 + 并购事件次数")

# 业绩承诺：按(代码,年)聚合 承诺/实际业绩之和 → 对赌完成率 = Σ实际 / Σ承诺
vam = pl.read_csv(f"{DATA}/业绩承诺_对赌/VAM_PERFORMACT.csv", schema_overrides={"Symbol": pl.String})
vam = (vam.with_columns([
            pl.col("StockDeliveryDay").str.slice(0, 4).cast(pl.Int32).alias("year"),
            pl.col("CommitPerform").cast(pl.Float64, strict=False),
            pl.col("ActPerform").cast(pl.Float64, strict=False),
        ])
        .group_by(["Symbol", "year"])
        .agg([
            pl.col("CommitPerform").sum().alias("commit_sum"),
            pl.col("ActPerform").sum().alias("act_sum"),
            pl.len().alias("vam_count"),
        ])
        .with_columns(
            pl.when(pl.col("commit_sum") > 0)
              .then(pl.col("act_sum") / pl.col("commit_sum"))
              .otherwise(pl.lit(None, dtype=pl.Float64))
              .alias("vam_completion"))
        .drop(["commit_sum", "act_sum"])
        .rename({"Symbol": "Stkcd"}))

# 并购事件：跳过前2行(中文表头+单位行)，按(代码,年)聚合 → 并购次数
mdf = pd.read_excel(f"{DATA}/并购事件/VAM_MergerEvent.xlsx", skiprows=2)
mdf.columns = ["EventID", "Symbol", "FirstDeclareDate", "Underlying", "UnderlyingSymbol"]
mer = (pl.DataFrame({
            "Stkcd": mdf["Symbol"].astype(str).str.zfill(6),
            "year":  mdf["FirstDeclareDate"].astype(str).str.slice(0, 4),
        })
        .with_columns(pl.col("year").cast(pl.Int32, strict=False))
        .drop_nulls("year")
        .group_by(["Stkcd", "year"])
        .agg(pl.len().alias("merge_count")))

log(f"  业绩承诺: {vam.shape[0]} 公司-年度, 并购事件: {mer.shape[0]} 公司-年度")

# ============ Step 4: 主表 + 左连接 ============
log("Step 4: 主表(商誉净额>0) + 左连接")
master = bs.filter(pl.col("goodwill") > 0)
log(f"  商誉>0 公司-年度样本框: {master.shape[0]} 行")

df = (master
      .join(g_pl, on=["Stkcd", "year"], how="left", validate="m:1")
      .join(ins, on=["Stkcd", "year"], how="left", validate="m:1")
      .join(cf,  on=["Stkcd", "year"], how="left", validate="m:1")
      .join(aud, on=["Stkcd", "year"], how="left", validate="m:1")
      .join(indep.rename({"Symbol": "Stkcd"}), on=["Stkcd", "year"], how="left", validate="m:1")
      .join(top1.rename({"Symbol": "Stkcd"}), on=["Stkcd", "year"], how="left", validate="m:1")
      .join(board.rename({"Symbol": "Stkcd"}), on=["Stkcd", "year"], how="left", validate="m:1")
      .join(vam, on=["Stkcd", "year"], how="left", validate="m:1")
      .join(mer, on=["Stkcd", "year"], how="left", validate="m:1"))
df = df.with_columns([
    pl.col("label").fill_null(0).cast(pl.Int8),
    pl.col("vam_count").fill_null(0).cast(pl.Int32),
    pl.col("merge_count").fill_null(0).cast(pl.Int32),
])
log(f"  连接后行数: {df.shape[0]} (应 == {master.shape[0]})")

# ============ Step 5: 派生指标 ============
log("Step 5: 计算派生指标")
df = df.with_columns([
    (pl.col("net_profit") / pl.col("total_assets")).alias("roa"),
    (pl.col("total_liab") / pl.col("total_assets")).alias("lev"),
    (pl.col("ocf") / pl.col("total_assets")).alias("ocf_ta"),
    (pl.col("revenue") / pl.col("total_assets")).alias("asset_turnover"),
    (pl.col("goodwill") / pl.col("total_assets")).alias("gw_ta"),
    (pl.col("goodwill") / (pl.col("total_assets") - pl.col("total_liab"))).alias("gw_na"),
    (pl.col("indep_dir") / pl.col("board_size")).alias("indep_ratio"),
]).sort(["Stkcd", "year"])
# 营收增长率（公司内部滞后）
df = df.with_columns(
    ((pl.col("revenue") - pl.col("revenue").shift(1).over("Stkcd"))
      / pl.col("revenue").shift(1).over("Stkcd")).alias("rev_growth")
)

# ============ Step 6: 滞后/滚动特征 ============
log("Step 6: 滞后 t-1 / t-2 与 3 年滚动均值")
ratio_cols = ["roa", "lev", "ocf_ta", "asset_turnover", "gw_ta", "gw_na",
              "indep_ratio", "top1_hold", "rev_growth",
              "vam_completion", "vam_count", "merge_count"]
for c in ratio_cols:
    df = df.with_columns([
        pl.col(c).shift(1).over("Stkcd").alias(f"{c}_t1"),
        pl.col(c).shift(2).over("Stkcd").alias(f"{c}_t2"),
        pl.col(c).rolling_mean(window_size=3, min_samples=1).over("Stkcd").alias(f"{c}_3yr"),
    ])

# ============ Step 7: 金额 log 变换 + 比率缩尾 ============
log("Step 7: 金额变量 log1p 变换 + 比率/计数变量缩尾 1%/99%")
amount_cols = ["goodwill", "total_assets", "total_liab", "revenue", "net_profit", "ocf"]
for c in amount_cols:
    df = df.with_columns(pl.col(c).log1p().alias(f"ln_{c}"))
winsor_cols = ratio_cols + ["indep_dir", "board_size", "top1_hold", "audit"]
for c in winsor_cols:
    lo = df[c].quantile(0.01)
    hi = df[c].quantile(0.99)
    df = df.with_columns(pl.col(c).clip(lo, hi))

# ============ Step 8: 输出 ============
log("Step 8: 输出面板")
df = df.sort(["Stkcd", "year"])
out_path = f"{OUT}/outputs/panel_clean.csv"
import os
os.makedirs(f"{OUT}/outputs", exist_ok=True)
df.write_csv(out_path)
log(f"  已保存: {out_path}")
log(f"  最终面板: {df.shape[0]} 行 × {df.shape[1]} 列")
log(f"  公司数: {df['Stkcd'].n_unique()}, 年份: {sorted(df['year'].unique().to_list())}")
log(f"  label=1 占比: {df['label'].mean():.4f}")
log(f"  列名: {df.columns}")
