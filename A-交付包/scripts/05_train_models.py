# -*- coding: utf-8 -*-
"""05 建模：LR 基线 + XGBoost + LightGBM（scale_pos_weight 为主；SMOTE 仅敏感性对照）。

做法：
  - 基线：L2 逻辑回归（class_weight=balanced），特征标准化后拟合，报告系数；
    正则强度 C 在 {0.001, 0.01, 0.1, 1, 10, 100} 中按 val PR-AUC 选择；
    另训练一份 class_weight=None 的逻辑回归（lr_unweighted）用于系数/OR 的经济解释
  - 主模型：XGBoost 与 LightGBM 都跑，用 scale_pos_weight 处理类不平衡，
    val 上按 PR-AUC 早停/选参：XGB 搜索 max_depth∈{2,3,4,5,6}，LGBM 搜索 num_leaves∈{7,15,31,63,127}；
    最大树数 n_estimators=1000（避免最优迭代接近上限导致早停未触发）；
    learning_rate=0.05 为事先固定的主参数（不进调参网格，见 fit_xgb/fit_lgbm 默认值），
    0.03 仅作事后敏感性检验（scripts/10_lgbm_lr_sensitivity.py），不参与主模型选型；
    val PR-AUC 最高者为主模型、另一作稳健性对照（其余超参固定，属有限网格搜索）
  - 敏感性对照：SMOTE 只在训练集内部做，验证/测试集保持不变
  - 特征消融：财务(fin) / +治理(fin_gov) / +并购(fin_gov_ma)
参考：Chen & Guestrin (2016) XGBoost；Ke et al. (2017) LightGBM；
      Chawla et al. (2002) SMOTE。
产出：
  - outputs/predictions/{kind}_{variant}_t{k}.parquet（val/test 的逐样本概率）
  - outputs/models/*.joblib|json|txt + model_meta.json
  - outputs/tables/model_selection.csv、coef_lr.csv、feature_importance.csv
  - logs/05_train_models.log
"""
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import (DATA_PROCESSED, OUT_TABLES, OUT_MODELS, OUT_PRED, LOGS, SEED)  # noqa: E402

warnings.filterwarnings("ignore")
LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


# ---------------------------------------------------------------- 数据装载
def load_data(k, flavor):
    """flavor: tree / lr。返回 (df, feature_cols, indicator_cols)"""
    df = pl.read_parquet(DATA_PROCESSED / f"features_t{k}_{flavor}.parquet").to_pandas()
    meta = {"firm_id", "year", "label", "split"}
    feat = [c for c in df.columns if c not in meta and not c.endswith("_isna")]
    ind = [c for c in df.columns if c.endswith("_isna")]
    return df, feat, ind


def split_xy(df, cols):
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]
    return (tr[cols], tr["label"].values.astype(int),
            va[cols], va["label"].values.astype(int),
            te[cols], te["label"].values.astype(int),
            tr[["firm_id", "year"]], va[["firm_id", "year"]], te[["firm_id", "year"]])


def pr_auc(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


# ---------------------------------------------------------------- 模型
def fit_lr(Xtr, ytr, Xva, yva, C=1.0, balanced=True):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced" if balanced else None,
                             random_state=SEED, solver="lbfgs")
    clf.fit(Xtr, ytr)
    return clf, {"C": C, "class_weight": "balanced" if balanced else None}


def fit_xgb(Xtr, ytr, Xva, yva, max_depth=3, n_estimators=1000, lr=0.05, spw=None):
    from xgboost import XGBClassifier
    clf = XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=spw if spw is not None else 1.0,
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
        random_state=SEED, n_jobs=4, early_stopping_rounds=50)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return clf, {"max_depth": max_depth, "learning_rate": lr, "n_estimators": int(clf.best_iteration) + 1,
                 "scale_pos_weight": float(spw), "subsample": 0.8, "colsample_bytree": 0.8,
                 "min_child_weight": 5, "early_stopping_rounds": 50}


def fit_lgbm(Xtr, ytr, Xva, yva, num_leaves=31, n_estimators=1000, lr=0.05, spw=None):
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=lr,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
        scale_pos_weight=spw if spw is not None else 1.0,
        objective="binary", random_state=SEED, n_jobs=4, verbose=-1)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    return clf, {"num_leaves": num_leaves, "learning_rate": lr, "n_estimators": int(clf.best_iteration_),
                 "scale_pos_weight": float(spw), "subsample": 0.8, "colsample_bytree": 0.8}


def save_preds(df_meta, y, prob, path):
    pl.DataFrame({
        "firm_id": df_meta["firm_id"].astype(str).tolist(),
        "year": df_meta["year"].astype(int).tolist(),
        "label": np.asarray(y, dtype=int).tolist(),
        "prob": np.asarray(prob, dtype=float).tolist(),
    }).write_parquet(path)


# ---------------------------------------------------------------- 主流程
def main():
    log("=" * 70)
    log("05 建模：LR / XGBoost / LightGBM")
    log("=" * 70)

    # 特征分组（用于消融）
    fl = pl.read_csv(OUT_TABLES / "feature_list.csv").to_pandas()
    grp = fl.set_index("feature")["group"].to_dict()

    selection = []   # 模型选择记录
    best_models = {}  # (k, variant, kind) -> model object? 只存需要落盘的

    # ---------- 1) k=1 全量特征：三个模型 + 调参（val 选参） ----------
    for k in (1, 2):
        df_tree, feat_tree, ind_tree = load_data(k, "tree")
        df_lr, feat_lr, ind_lr = load_data(k, "lr")
        cols_tree = feat_tree + ind_tree
        cols_lr = feat_lr + ind_lr
        log(f"\n===== t-{k} 特征 ===== tree: {df_tree.shape[0]} 行, {len(cols_tree)} 列(含 {len(ind_tree)} 指示) "
            f"| lr: {df_lr.shape[0]} 行, {len(cols_lr)} 列")

        Xtr, ytr, Xva, yva, Xte, yte, mtr, mva, mte = split_xy(df_tree, cols_tree)
        spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
        log(f"train: {len(ytr)} 行, 正样本 {ytr.sum()} ({ytr.mean():.2%}); scale_pos_weight={spw:.3f}")

        # --- 1.1 LR ---
        Xtr_l, ytr_l, Xva_l, yva_l, Xte_l, yte_l, mtr_l, mva_l, mte_l = split_xy(df_lr, cols_lr)
        best_lr, best_lr_p, best_lr_params = None, -1, None
        for C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
            clf, params = fit_lr(Xtr_l, ytr_l, Xva_l, yva_l, C=C)
            p = clf.predict_proba(Xva_l)[:, 1]
            auc = pr_auc(yva_l, p)
            selection.append({"k": k, "variant": "full", "model": "lr", "params": json.dumps(params),
                              "val_pr_auc": round(auc, 5), "val_auc": None, "val_recall_top10": None,
                              "chosen": False})
            if auc > best_lr_p:
                best_lr_p, best_lr, best_lr_params = auc, clf, params
        # 标 chosen
        for r in selection:
            if r["k"] == k and r["model"] == "lr" and r["variant"] == "full" and r["params"] == json.dumps(best_lr_params):
                r["chosen"] = True
        p_va = best_lr.predict_proba(Xva_l)[:, 1]
        p_te = best_lr.predict_proba(Xte_l)[:, 1]
        save_preds(mva_l, yva_l, p_va, OUT_PRED / f"lr_full_t{k}_val.parquet")
        save_preds(mte_l, yte_l, p_te, OUT_PRED / f"lr_full_t{k}_test.parquet")
        if k == 1:
            import joblib
            joblib.dump(best_lr, OUT_MODELS / "lr_full_t1.joblib")
            coef = pd.DataFrame({"feature": cols_lr, "coef": best_lr.coef_[0],
                                 "odds_ratio": np.exp(best_lr.coef_[0])})
            coef["abs_coef"] = coef["coef"].abs()
            coef.sort_values("abs_coef", ascending=False).to_csv(OUT_TABLES / "coef_lr.csv", index=False)
            log(f"LR best C={best_lr_params['C']}, val PR-AUC={best_lr_p:.4f}; 系数表 → coef_lr.csv")

        # --- 1.1b LR（不加权，用于经济关系/系数解释；与 balanced 版区分） ---
        best_lrnw, best_lrnw_p, best_lrnw_params = None, -1, None
        for C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
            clf, params = fit_lr(Xtr_l, ytr_l, Xva_l, yva_l, C=C, balanced=False)
            p = clf.predict_proba(Xva_l)[:, 1]
            auc = pr_auc(yva_l, p)
            selection.append({"k": k, "variant": "full", "model": "lr_unweighted", "params": json.dumps(params),
                              "val_pr_auc": round(auc, 5), "val_auc": None, "val_recall_top10": None,
                              "chosen": False})
            if auc > best_lrnw_p:
                best_lrnw_p, best_lrnw, best_lrnw_params = auc, clf, params
        for r in selection:
            if r["k"] == k and r["model"] == "lr_unweighted" and r["variant"] == "full" and r["params"] == json.dumps(best_lrnw_params):
                r["chosen"] = True
        save_preds(mva_l, yva_l, best_lrnw.predict_proba(Xva_l)[:, 1], OUT_PRED / f"lr_unweighted_full_t{k}_val.parquet")
        save_preds(mte_l, yte_l, best_lrnw.predict_proba(Xte_l)[:, 1], OUT_PRED / f"lr_unweighted_full_t{k}_test.parquet")
        if k == 1:
            import joblib
            joblib.dump(best_lrnw, OUT_MODELS / "lr_unweighted_full_t1.joblib")
            coef_nw = pd.DataFrame({"feature": cols_lr, "coef": best_lrnw.coef_[0],
                                    "odds_ratio": np.exp(best_lrnw.coef_[0])})
            coef_nw["abs_coef"] = coef_nw["coef"].abs()
            coef_nw.sort_values("abs_coef", ascending=False).to_csv(OUT_TABLES / "coef_lr_unweighted.csv", index=False)
            log(f"LR(不加权) best C={best_lrnw_params['C']}, val PR-AUC={best_lrnw_p:.4f}; 系数表 → coef_lr_unweighted.csv")

        # --- 1.2 XGB（按深度调参：depth 2/3/4/5，val 选） ---
        best_xgb, best_xgb_p, best_xgb_params, best_xgb_depth = None, -1, None, None
        for depth in [2, 3, 4, 5, 6]:
            clf, params = fit_xgb(Xtr, ytr, Xva, yva, max_depth=depth, spw=spw)
            p = clf.predict_proba(Xva)[:, 1]
            a = pr_auc(yva, p)
            selection.append({"k": k, "variant": "full", "model": "xgb", "params": json.dumps(params),
                              "val_pr_auc": round(a, 5), "chosen": False})
            log(f"  XGB depth={depth}: best_iter={params['n_estimators']}, val PR-AUC={a:.4f}")
            if a > best_xgb_p:
                best_xgb_p, best_xgb, best_xgb_params, best_xgb_depth = a, clf, params, depth
        for r in selection:
            if r["k"] == k and r["model"] == "xgb" and r["variant"] == "full" and r["params"] == json.dumps(best_xgb_params):
                r["chosen"] = True
        save_preds(mva, yva, best_xgb.predict_proba(Xva)[:, 1], OUT_PRED / f"xgb_full_t{k}_val.parquet")
        save_preds(mte, yte, best_xgb.predict_proba(Xte)[:, 1], OUT_PRED / f"xgb_full_t{k}_test.parquet")
        if k == 1:
            best_xgb.save_model(str(OUT_MODELS / "xgb_full_t1.json"))
            imp = pd.DataFrame({"feature": cols_tree, "importance": best_xgb.feature_importances_})
            imp.sort_values("importance", ascending=False).to_csv(OUT_TABLES / "feature_importance_xgb.csv", index=False)
            log(f"XGB best depth={best_xgb_depth}, val PR-AUC={best_xgb_p:.4f}; 重要性 → feature_importance_xgb.csv")

        # --- 1.3 LGBM（按叶子数调参：leaves 7/15/31/63，val 选） ---
        best_lgb, best_lgb_p, best_lgb_params, best_lgb_leaves = None, -1, None, None
        for leaves in [7, 15, 31, 63, 127]:
            clf, params = fit_lgbm(Xtr, ytr, Xva, yva, num_leaves=leaves, spw=spw)
            p = clf.predict_proba(Xva)[:, 1]
            a = pr_auc(yva, p)
            selection.append({"k": k, "variant": "full", "model": "lgbm", "params": json.dumps(params),
                              "val_pr_auc": round(a, 5), "chosen": False})
            log(f"  LGBM leaves={leaves}: best_iter={params['n_estimators']}, val PR-AUC={a:.4f}")
            if a > best_lgb_p:
                best_lgb_p, best_lgb, best_lgb_params, best_lgb_leaves = a, clf, params, leaves
        for r in selection:
            if r["k"] == k and r["model"] == "lgbm" and r["variant"] == "full" and r["params"] == json.dumps(best_lgb_params):
                r["chosen"] = True
        save_preds(mva, yva, best_lgb.predict_proba(Xva)[:, 1], OUT_PRED / f"lgbm_full_t{k}_val.parquet")
        save_preds(mte, yte, best_lgb.predict_proba(Xte)[:, 1], OUT_PRED / f"lgbm_full_t{k}_test.parquet")
        if k == 1:
            # LightGBM 的 C++ 写出不支持非 ASCII 路径，改用 model_to_string 写 UTF-8 文本
            (OUT_MODELS / "lgbm_full_t1.txt").write_text(best_lgb.booster_.model_to_string(), encoding="utf-8")
            imp = pd.DataFrame({"feature": cols_tree, "importance": best_lgb.booster_.feature_importance(importance_type="gain")})
            imp.sort_values("importance", ascending=False).to_csv(OUT_TABLES / "feature_importance_lgbm.csv", index=False)
            log(f"LGBM best leaves={best_lgb_leaves}, val PR-AUC={best_lgb_p:.4f}; 重要性 → feature_importance_lgbm.csv")

        # ---------- 2) k=1 消融：财务 / +治理 / +并购 ----------
        if k == 1:
            log("\n===== 消融实验（k=1，val 选参已完成，用固定超参重训） =====")
            variants = {
                "fin": ["financial"],
                "fin_gov": ["financial", "governance"],
                "fin_gov_ma": ["financial", "governance", "ma"],
            }
            # 固定超参 = 各自全量调优后的最佳
            lr_C = best_lr_params["C"]; xgb_d = best_xgb_depth; lgb_l = best_lgb_leaves
            for vname, gs in variants.items():
                vfeat = [c for c in feat_tree if grp.get(c) in gs]
                vcols_tree = vfeat + [c for c in ind_tree if c.replace("_isna", "") in vfeat]
                vfeat_l = [c for c in feat_lr if grp.get(c) in gs]
                vcols_lr = vfeat_l + [c for c in ind_lr if c.replace("_isna", "") in vfeat_l]
                log(f"  变体 {vname}: {len(vfeat)} 特征 + {len(vcols_tree)-len(vfeat)} 指示")

                Xtr_v, ytr_v, Xva_v, yva_v, Xte_v, yte_v, mtr_v, mva_v, mte_v = split_xy(df_tree, vcols_tree)
                Xtr_vl, ytr_vl, Xva_vl, yva_vl, Xte_vl, yte_vl, mtr_vl, mva_vl, mte_vl = split_xy(df_lr, vcols_lr)

                # LR
                c, prm = fit_lr(Xtr_vl, ytr_vl, Xva_vl, yva_vl, C=lr_C)
                selection.append({"k": 1, "variant": vname, "model": "lr", "params": json.dumps(prm),
                                  "val_pr_auc": round(pr_auc(yva_vl, c.predict_proba(Xva_vl)[:, 1]), 5), "chosen": True})
                save_preds(mva_vl, yva_vl, c.predict_proba(Xva_vl)[:, 1], OUT_PRED / f"lr_{vname}_t1_val.parquet")
                save_preds(mte_vl, yte_vl, c.predict_proba(Xte_vl)[:, 1], OUT_PRED / f"lr_{vname}_t1_test.parquet")

                # XGB
                c, prm = fit_xgb(Xtr_v, ytr_v, Xva_v, yva_v, max_depth=xgb_d, spw=spw)
                selection.append({"k": 1, "variant": vname, "model": "xgb", "params": json.dumps(prm),
                                  "val_pr_auc": round(pr_auc(yva_v, c.predict_proba(Xva_v)[:, 1]), 5), "chosen": True})
                save_preds(mva_v, yva_v, c.predict_proba(Xva_v)[:, 1], OUT_PRED / f"xgb_{vname}_t1_val.parquet")
                save_preds(mte_v, yte_v, c.predict_proba(Xte_v)[:, 1], OUT_PRED / f"xgb_{vname}_t1_test.parquet")

                # LGBM
                c, prm = fit_lgbm(Xtr_v, ytr_v, Xva_v, yva_v, num_leaves=lgb_l, spw=spw)
                selection.append({"k": 1, "variant": vname, "model": "lgbm", "params": json.dumps(prm),
                                  "val_pr_auc": round(pr_auc(yva_v, c.predict_proba(Xva_v)[:, 1]), 5), "chosen": True})
                save_preds(mva_v, yva_v, c.predict_proba(Xva_v)[:, 1], OUT_PRED / f"lgbm_{vname}_t1_val.parquet")
                save_preds(mte_v, yte_v, c.predict_proba(Xte_v)[:, 1], OUT_PRED / f"lgbm_{vname}_t1_test.parquet")

            # ---------- 3) SMOTE 敏感性对照（仅训练集内部过采样；面板数据有泄漏风险，仅作对照） ----------
            log("\n===== SMOTE 敏感性对照（LR, 训练集内部过采样，sampling_strategy=1.0 至 1:1） =====")
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(sampling_strategy=1.0, random_state=SEED, k_neighbors=5)
            Xtr_s, ytr_s = sm.fit_resample(Xtr_l, ytr_l)
            log(f"  SMOTE 后训练集: {len(ytr_s)} 行, 正样本 {int(ytr_s.sum())} ({ytr_s.mean():.2%})")
            c, prm = fit_lr(Xtr_s, ytr_s, Xva_l, yva_l, C=lr_C, balanced=False)
            selection.append({"k": 1, "variant": "full", "model": "lr_smote", "params": json.dumps(prm),
                              "val_pr_auc": round(pr_auc(yva_l, c.predict_proba(Xva_l)[:, 1]), 5), "chosen": True})
            save_preds(mva_l, yva_l, c.predict_proba(Xva_l)[:, 1], OUT_PRED / "lr_smote_full_t1_val.parquet")
            save_preds(mte_l, yte_l, c.predict_proba(Xte_l)[:, 1], OUT_PRED / "lr_smote_full_t1_test.parquet")
            log(f"  SMOTE-LR val PR-AUC={selection[-1]['val_pr_auc']:.4f}")

    # ---------- 4) 模型选择汇总 ----------
    sel = pd.DataFrame(selection)
    sel.to_csv(OUT_TABLES / "model_selection.csv", index=False)
    log("\n模型选择汇总（val PR-AUC，前 10）:\n", sel.sort_values("val_pr_auc", ascending=False).head(10).to_string(index=False))

    meta = {
        "seed": SEED,
        "split": {"train": "2016-2020", "val": "2021", "test": "2022-2023"},
        "models": {
            "lr": "LogisticRegression(C tuned, class_weight=balanced, L2)",
            "xgb": "XGBClassifier(hist, aucpr early stop, scale_pos_weight)",
            "lgbm": "LGBMClassifier(average_precision early stop, scale_pos_weight)",
        },
        "note_smote": "SMOTE only on training set, sensitivity check only",
    }
    (OUT_MODELS / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (LOGS / "05_train_models.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
