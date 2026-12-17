# -*- coding: utf-8 -*-
"""07 导出交接物：测试集预测汇总 + B 做 SHAP 的输入矩阵。

说明：导出测试集逐样本预测汇总、SHAP 输入矩阵与背景样本（train 随机 200 行），
      供成员 B 做 SHAP 解释（Lundberg & Lee, 2017）；并汇总三模型特征重要性。
产出：
  - outputs/predictions/test_predictions.parquet
  - outputs/predictions/shap_input_t1_tree.parquet（test 行特征 + 缺失指示）
  - outputs/predictions/shap_background_t1_tree.parquet（train 随机 200 行作背景）
  - outputs/tables/feature_importance.csv（主模型 + 三模型并排）
"""
import sys
import json
from pathlib import Path

import numpy as np
import polars as pl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_PROCESSED, OUT_TABLES, OUT_PRED, OUT_MODELS, LOGS, SEED  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def main():
    log("=" * 70); log("07 导出交接物"); log("=" * 70)
    choice = json.loads((OUT_TABLES / "main_model_choice.json").read_text(encoding="utf-8"))
    log(f"主模型: {choice}")

    frames = []
    for m in ["lr", "xgb", "lgbm"]:
        d = pl.read_parquet(OUT_PRED / f"{m}_full_t1_test.parquet").rename({"prob": f"prob_{m}"})
        frames.append(d)
    main = frames[0]
    for d in frames[1:]:
        main = main.join(d, on=["firm_id", "year", "label"], how="inner")
    main = main.with_columns(pl.col(f"prob_{choice['main_model']}").alias("prob_main"))
    main.write_parquet(OUT_PRED / "test_predictions.parquet")
    log(f"test_predictions: {main.shape[0]} 行 × {main.shape[1]} 列 → {OUT_PRED / 'test_predictions.parquet'}")

    # SHAP 输入（test 行，树模型特征矩阵 + 缺失指示）
    df = pl.read_parquet(DATA_PROCESSED / "features_t1_tree.parquet")
    meta = ["firm_id", "year", "label", "split"]
    feat_cols = [c for c in df.columns if c not in meta]
    test = df.filter(pl.col("split") == "test").select(meta + feat_cols)
    test.write_parquet(OUT_PRED / "shap_input_t1_tree.parquet")
    train = df.filter(pl.col("split") == "train").select(feat_cols)
    bg = train.sample(n=min(200, train.shape[0]), seed=SEED)
    bg.write_parquet(OUT_PRED / "shap_background_t1_tree.parquet")
    log(f"shap_input: {test.shape[0]} 行 × {test.shape[1]} 列; background: {bg.shape[0]} 行")

    # 特征重要性并排
    imps = {}
    for name, fn, col in [("xgb", "feature_importance_xgb.csv", "importance"),
                          ("lgbm", "feature_importance_lgbm.csv", "importance")]:
        p = OUT_TABLES / fn
        if p.exists():
            imps[name] = pd.read_csv(p).set_index("feature")[col]
    if imps:
        out = pd.DataFrame(imps)
        out["xgb_rank"] = out["xgb"].rank(ascending=False)
        out["lgbm_rank"] = out["lgbm"].rank(ascending=False)
        out.sort_values("xgb", ascending=False).to_csv(OUT_TABLES / "feature_importance.csv")
        log("feature_importance.csv 已合并（xgb/lgbm）")

    (LOGS / "07_export.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
