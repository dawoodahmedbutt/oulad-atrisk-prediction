#!/usr/bin/env python3
"""
train_supervised.py

Key ideas:
- Build a "week t snapshot": for each (student_id, module, presentation) keep latest row with week <= t
- Group-aware splitting by student_id to prevent leakage across weeks for the same student
- Experiments (behaviour-only / assessment-aware / oracle) via drop rules
- Optional threshold tuning on VAL to prioritise catching at-risk (class 0)

Usage examples:
  python3 train_supervised.py --feature_store ../data/processed/ews_feature_store.csv --out_dir results

  # main run at week 4 + plots + threshold tuning
  python3 train_supervised.py --pred_week 4 --plots --threshold auto --min_at_risk_precision 0.20

  # sweep weeks and export tables/plots
  python3 train_supervised.py --weeks 2 4 6 8 10 12 14 16

  # include XGBoost if installed
  python3 train_supervised.py --use_xgb --xgb_weeks 0 2 4 6 8 10 12

Notes:
- We treat target_pass=1 as "Success" and target_pass=0 as "At-Risk/Fail".
- We drop identifier columns (student_id, code_module, code_presentation) from X by default.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

# Optional XGBoost (only used if --use_xgb)
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# Optional Optuna (for hyperparameter optimization)
try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    HAS_OPTUNA = True
except Exception:
    HAS_OPTUNA = False


KEYS = ["student_id", "code_module", "code_presentation"]
TARGET_COL = "target_pass"


# =============================================================================
# Cleaning
# =============================================================================

def base_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    num_cols = [
        c for c in df.columns
        if c.startswith("cum_") or c in [
            "week",
            "module_presentation_length",
            "date_registration",
            "date_unregistration",
            "studied_credits",
            "num_of_prev_attempts",
            "weight_covered",
            "target_score",
        ]
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    cat_cols = ["gender", "region", "highest_education", "imd_band", "age_band", "disability", "final_result"]
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower().replace({"nan": np.nan})

    return df


def drop_leakage_columns_robust(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop outcome / post-hoc columns robustly, including suffix variants like *_x/_y.
    """
    df = df.copy()

    leakage_prefixes = (
        "final_result",
        "target_score",
        "target_score_norm",
        "weight_covered",
    )
    exact_to_drop = {
        "final_result",
        "date_unregistration",
        "target_score",
        "target_score_norm",
        "weight_covered",
    }

    cols_to_drop = set()

    for c in df.columns:
        if c in exact_to_drop:
            cols_to_drop.add(c)
        for pref in leakage_prefixes:
            if c == pref or c.startswith(pref + "_"):
                cols_to_drop.add(c)

    return df.drop(columns=list(cols_to_drop), errors="ignore")


def clean_for_classification(df: pd.DataFrame) -> pd.DataFrame:
    df = base_clean(df)

    # valid target only
    df = df[df[TARGET_COL].notna()].copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # If available: drop students who withdrew before teaching started
    if "date_unregistration" in df.columns:
        df = df[~(df["date_unregistration"].notna() & (df["date_unregistration"] < 1))].copy()

    df = drop_leakage_columns_robust(df)
    return df


# =============================================================================
# Snapshot building (week t snapshot)
# =============================================================================

def make_week_snapshot(df_clean: pd.DataFrame, t: int) -> pd.DataFrame:
    """
    For each (student,module,presentation), keep latest row with week <= t.
    """
    d = df_clean[df_clean["week"] <= t].copy()
    if d.empty:
        return d
    d = d.sort_values(KEYS + ["week"])
    d = d.groupby(KEYS, as_index=False).tail(1)
    return d


# =============================================================================
# Preprocessing
# =============================================================================

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    # include "string" to avoid pandas future warning
    cat_cols = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


# =============================================================================
# Experiments config helpers
# =============================================================================

def cols_matching(patterns: List[str], columns: List[str]) -> List[str]:
    pats = [p.lower() for p in patterns]
    return [c for c in columns if any(p in c.lower() for p in pats)]


@dataclass
class Experiment:
    name: str
    drop_cols: List[str]


# =============================================================================
# Feature group definitions (NEW)
# =============================================================================

def safe_cols(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Return only columns that actually exist in df."""
    return [c for c in cols if c in df.columns]


def infer_assessment_cols(df: pd.DataFrame) -> List[str]:
    """
    Heuristic: treat columns related to assessments/score/weight as assessment features.
    Adjust patterns if your feature store uses different names.
    """
    patterns = ["assess", "assessment", "score", "weight", "submitted", "late_submission", "days_before_deadline", "is_exam"]
    cols = [c for c in df.columns if any(p in c.lower() for p in patterns)]
    # IMPORTANT: do NOT include target/leakage columns if they exist; these are dropped elsewhere anyway,
    # but we keep it clean here too.
    leakage_like = {"target_score", "target_score_norm", "weight_covered", "final_result"}
    return [c for c in cols if c not in leakage_like]


def infer_demographic_cols(df: pd.DataFrame) -> List[str]:
    """
    Typical OULAD demographic/context columns.
    Edit this list to match your feature store exactly.
    """
    base = [
        "gender", "region", "highest_education", "imd_band", "age_band", "disability",
        "studied_credits", "num_of_prev_attempts",
        "module_presentation_length", "date_registration",
        # NOTE: date_unregistration is leakage-ish and is dropped by leakage cleaner anyway
    ]
    return safe_cols(df, base)


def build_experiments(df: pd.DataFrame) -> Dict[str, Experiment]:
    """
    E1–E4 ablation experiments:
      - Engagement = VLE behaviour features (mostly cum_*)
      - Demographics = static student context
      - Assessment = assessment progress features
    Leakage columns are handled elsewhere (drop_leakage_columns_robust).
    """
    ASSESSMENT_COLS = infer_assessment_cols(df)
    DEMOGRAPHIC_COLS = infer_demographic_cols(df)

    experiments = {
        # 1) Engagement Only
        "E1_engagement_only": Experiment(
            name="E1_engagement_only",
            drop_cols=ASSESSMENT_COLS + DEMOGRAPHIC_COLS,
        ),

        # 2) Engagement + demographics
        "E2_engagement_demo": Experiment(
            name="E2_engagement_demo",
            drop_cols=ASSESSMENT_COLS,
        ),

        # 3) Engagement + assessment
        "E3_engagement_assess": Experiment(
            name="E3_engagement_assess",
            drop_cols=DEMOGRAPHIC_COLS,
        ),

        # 4) Full realistic EWS
        "E4_full_realistic": Experiment(
            name="E4_full_realistic",
            drop_cols=[],
        ),
    }
    return experiments


# =============================================================================
# Splitting: group-aware train/val/test
# =============================================================================

def group_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    *,
    seed: int = 42,
    test_size: float = 0.2,
    val_size_of_trainval: float = 0.25,  # 0.25 of 0.80 => 0.20 overall
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    # test split
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(X, y, groups=groups))

    X_trainval, X_test = X.iloc[trainval_idx].copy(), X.iloc[test_idx].copy()
    y_trainval, y_test = y.iloc[trainval_idx].copy(), y.iloc[test_idx].copy()
    groups_trainval = groups.iloc[trainval_idx].copy()

    # val split inside trainval
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size_of_trainval, random_state=seed)
    train_idx, val_idx = next(gss_val.split(X_trainval, y_trainval, groups=groups_trainval))

    X_train, X_val = X_trainval.iloc[train_idx].copy(), X_trainval.iloc[val_idx].copy()
    y_train, y_val = y_trainval.iloc[train_idx].copy(), y_trainval.iloc[val_idx].copy()

    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# Threshold tuning for class 0 (At-Risk)
# =============================================================================

def choose_threshold_for_at_risk(
    proba_pos1: np.ndarray,
    y_true: pd.Series,
    *,
    grid: Optional[np.ndarray] = None,
    min_at_risk_precision: float = 0.0,
) -> float:
    """
    Choose threshold t for predicting class 1:
      pred = (p1 >= t)

    Raising t => predicts more class 0 (at-risk).
    We optimise F1 for class 0 on a validation set (optionally with a precision constraint).
    """
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)

    y = y_true.astype(int).to_numpy()
    best_t = 0.5
    best_score = -1.0

    for t in grid:
        pred = (proba_pos1 >= t).astype(int)
        prec0 = precision_score(y, pred, pos_label=0, zero_division=0)
        rec0 = recall_score(y, pred, pos_label=0, zero_division=0)
        f10 = (2 * prec0 * rec0 / (prec0 + rec0)) if (prec0 + rec0) > 0 else 0.0

        if prec0 < min_at_risk_precision:
            continue

        if f10 > best_score:
            best_score = f10
            best_t = float(t)

    return best_t


# =============================================================================
# Evaluation / metrics
# =============================================================================

def at_risk_recall_from_cm(cm: np.ndarray) -> float:
    # rows=actual [0,1], cols=pred [0,1]
    denom = cm[0, 0] + cm[0, 1]
    return (cm[0, 0] / denom) if denom > 0 else 0.0


def eval_predictions(
    y_true: pd.Series,
    proba_pos1: Optional[np.ndarray],
    pred: np.ndarray,
) -> Dict:
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fbeta2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "precision_fail_0": float(precision_score(y_true, pred, pos_label=0, zero_division=0)),
        "recall_fail_0": float(recall_score(y_true, pred, pos_label=0, zero_division=0)),
        "at_risk_recall_alt": float(at_risk_recall_from_cm(cm)),  # same as recall_fail_0 but via cm
        "confusion_matrix": cm.tolist(),
    }
    if proba_pos1 is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, proba_pos1))
        out["pr_auc"] = float(average_precision_score(y_true, proba_pos1))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out

# =============================================================================
# Pretty logging helpers
# =============================================================================

def log_block(title: str, ch: str = "=", width: int = 78) -> None:
    print(ch * width)
    print(title)
    print(ch * width)

def log_subblock(title: str, ch: str = "-", width: int = 70) -> None:
    print("\n" + title)
    print(ch * width)

def print_split_summary(
    t: int,
    X_all: pd.DataFrame,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    groups_all: pd.Series,
    groups_train: pd.Series,
    groups_val: pd.Series,
    groups_test: pd.Series,
) -> None:
    print(f"Instances (latest <= week {t}): {len(X_all):,}")
    print(f"Train instances: {len(X_train):,} | Val instances: {len(X_val):,} | Test instances: {len(X_test):,}")
    print(f"Train students: {groups_train.nunique():,} | Val students: {groups_val.nunique():,} | Test students: {groups_test.nunique():,}")

def print_model_metrics_nice(model_name: str, m: Dict) -> None:
    cm = np.array(m["confusion_matrix"])
    print(f"\n{model_name}")
    print("-" * 70)
    print(f"Threshold:  {m['threshold']:.2f}")
    print(f"ROC-AUC:    {m['roc_auc']:.4f}")
    print(f"PR-AUC:     {m['pr_auc']:.4f}")
    print(f"Accuracy:   {m['accuracy']:.4f}")

    # Match the style you liked: positive class is Success=1
    print(f"Precision:  {precision_score_value(m):.4f}   (positive class = Success=1)")
    print(f"Recall:     {recall_score_value(m):.4f}      (positive class = Success=1)")
    print(f"F1 Score:   {f1_score_value(m):.4f}")

    print(f"At-Risk Precision (0): {m['precision_fail_0']:.4f}")
    print(f"At-Risk Recall (0):    {m['recall_fail_0']:.4f}")
    # Note: m["f1"] is F1 for class=1 by sklearn default; so we compute at-risk F1 here:
    f1_0 = f1_for_class0(cm)
    print(f"At-Risk F1 (0):        {f1_0:.4f}")

    print("\nConfusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)

def f1_for_class0(cm: np.ndarray) -> float:
    # cm = [[TN, FP],
    #       [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    prec0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec0  = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return (2 * prec0 * rec0 / (prec0 + rec0)) if (prec0 + rec0) > 0 else 0.0

# --- helpers to safely print class-1 metrics even if missing ---
def precision_score_value(m: Dict) -> float:
    # derive from confusion matrix
    cm = np.array(m["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall_score_value(m: Dict) -> float:
    cm = np.array(m["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def f1_score_value(m: Dict) -> float:
    p = precision_score_value(m)
    r = recall_score_value(m)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0



def get_feature_names(prep: ColumnTransformer) -> np.ndarray:
    """
    Build feature names after preprocessing.
    Works for sklearn >= 1.0 style transformers.
    """
    # numeric
    num = prep.named_transformers_["num"]
    cat = prep.named_transformers_["cat"]
    num_features = num.get_feature_names_out()
    cat_features = cat.named_steps["ohe"].get_feature_names_out()
    return np.concatenate([num_features, cat_features])


# =============================================================================
# Plot helpers
# =============================================================================

def save_roc_plot(out_path: Path, y_test: pd.Series, proba_by_model: Dict[str, np.ndarray], title: str) -> None:
    plt.figure(figsize=(8, 6))
    for model_name, proba in proba_by_model.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_cm_plot(out_path: Path, cm: np.ndarray, title: str) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title(title, fontweight="bold")
    plt.xticks([0, 1], ["Pred 0 (At-Risk)", "Pred 1 (Success)"])
    plt.yticks([0, 1], ["Actual 0 (At-Risk)", "Actual 1 (Success)"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_metric_over_time_plot(out_path: Path, df_res: pd.DataFrame, value_col: str, title: str) -> None:
    r = df_res.sort_values(["experiment", "model", "week_t"]).copy()
    plt.figure(figsize=(10, 4))
    for (exp, model), g in r.groupby(["experiment", "model"]):
        plt.plot(g["week_t"], g[value_col], marker="o", label=f"{exp} | {model}")
    plt.title(title)
    plt.xlabel("Week t")
    plt.ylabel(value_col)
    plt.ylim(0.0, 1.0)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def export_pivot(out_dir: Path, results_df: pd.DataFrame, value_col: str, out_name: str) -> pd.DataFrame:
    pivot = results_df.pivot_table(
        index="week_t",
        columns=["experiment", "model"],
        values=value_col,
    ).sort_index()

    flat = pivot.copy()
    flat.columns = [f"{exp}__{model}" for exp, model in flat.columns]

    out_path = out_dir / out_name
    flat.to_csv(out_path, index=True)
    return flat

def save_feature_importance_plot(
    out_path: Path,
    importance: pd.Series,
    title: str,
    top_k: int = 20,
) -> None:
    """
    Save a horizontal bar plot of feature importance.
    """
    top = importance.sort_values(ascending=True).tail(top_k)

    plt.figure(figsize=(8, 0.35 * len(top) + 1))
    plt.barh(top.index, top.values)
    plt.title(title, fontweight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =============================================================================
# Optuna hyperparameter optimization for XGBoost
# =============================================================================

def optimize_xgboost(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    scale_pos_weight: float,
    prep: ColumnTransformer,
    *,
    seed: int = 42,
    n_trials: int = 50,
) -> Dict:
    """
    Use Optuna to find optimal XGBoost hyperparameters on validation set.
    Applies preprocessing before training XGBoost.
    Returns best params dict.
    """
    if not HAS_OPTUNA:
        print("[warn] Optuna not installed; using default XGBoost parameters.")
        return {}

    # Preprocess train and val data
    X_train_proc = prep.fit_transform(X_train)
    X_val_proc = prep.transform(X_val)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
        }

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=scale_pos_weight,
            random_state=seed,
            tree_method="hist",
            **params,
        )

        try:
            model.fit(X_train_proc, y_train, eval_set=[(X_val_proc, y_val)], verbose=0)
            pred_proba = model.predict_proba(X_val_proc)[:, 1]
            auc = roc_auc_score(y_val, pred_proba)
            return auc
        except Exception:
            # Return low score if trial fails
            return 0.0

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=seed),
        pruner=MedianPruner(),
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_value = study.best_value

    print(f"\n✓ Optuna optimization complete")
    print(f"  Best ROC-AUC on VAL: {best_value:.4f}")
    print(f"  Best hyperparameters: {best_params}")

    return best_params


# =============================================================================
# Core training blocks
# =============================================================================

def build_xy_for_week_snapshot(
    df_clean: pd.DataFrame,
    t: int,
    *,
    drop_cols: Optional[List[str]] = None,
    drop_identifiers: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Returns X, y, groups for week snapshot t.
    """
    d = make_week_snapshot(df_clean, t)
    d = d[d[TARGET_COL].notna()].copy()
    d[TARGET_COL] = d[TARGET_COL].astype(int)

    groups = d["student_id"].copy()

    drops = set(drop_cols or [])
    if drop_identifiers:
        drops |= set(KEYS)  # drop student_id + module + presentation
    # Never drop the target here; we need it to form y.
    d2 = d.drop(columns=[c for c in drops if c in d.columns], errors="ignore")

    y = d2[TARGET_COL].copy()
    X = d2.drop(columns=[TARGET_COL])
    return X, y, groups


def train_eval_models_single_week(
    df_clean: pd.DataFrame,
    t: int,
    experiment: Experiment,
    *,
    seed: int,
    threshold_mode: str,
    min_at_risk_precision: float,
    make_plots: bool,
    out_dir: Path,
    use_xgb_main: bool,
) -> Dict:
    """
    Train LogReg + RF on week t snapshot (train/val/test group split).
    Optionally tune a decision threshold on VAL (for at-risk detection).
    """
    X, y, groups = build_xy_for_week_snapshot(df_clean, t, drop_cols=experiment.drop_cols, drop_identifiers=True)
    if len(X) < 200:
        raise ValueError(f"Not enough rows for week={t}. Rows={len(X)}")
    
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    X_all = X.copy()
    groups_all = groups.copy()

    X_train, X_val, X_test, y_train, y_val, y_test = group_train_val_test_split(
        X, y, groups, seed=seed, test_size=0.2, val_size_of_trainval=0.25
    )

    # Split summary (nice)
    print_split_summary(
        t,
        X_all, X_train, X_val, X_test,
        groups_all,
        groups_all.iloc[X_train.index] if hasattr(X_train, "index") else groups_all,
        groups_all.iloc[X_val.index] if hasattr(X_val, "index") else groups_all,
        groups_all.iloc[X_test.index] if hasattr(X_test, "index") else groups_all,
    )

    prep = build_preprocessor(X_train)

    models = {
        "LogReg": Pipeline(steps=[
            ("prep", prep),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ]),
        "RandomForest": Pipeline(steps=[
            ("prep", prep),
            ("model", RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
    }

    # --- XGBoost in the main run (per week) with Optuna optimization ---
    if HAS_XGB:
        # XGBoost handles imbalance via scale_pos_weight
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

        # Optimize hyperparameters using Optuna on validation set
        print("\nOptimizing XGBoost hyperparameters with Optuna...")
        xgb_params = optimize_xgboost(
            X_train, X_val, y_train, y_val,
            scale_pos_weight=scale_pos_weight,
            prep=prep,
            seed=seed,
            n_trials=50,
        )

        # Merge with fixed params
        xgb_config = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "random_state": seed,
            "n_jobs": -1,
            "tree_method": "hist",
            "scale_pos_weight": scale_pos_weight,
        }
        xgb_config.update(xgb_params)

        models["XGBoost"] = Pipeline(steps=[
            ("prep", prep),
            ("model", XGBClassifier(**xgb_config)),
        ])
    else:
        print("[warn] XGBoost not installed; skipping XGBoost in main run.")


    print("\nTraining models...")
    for pipe in models.values():
        pipe.fit(X_train, y_train)
    print("✓ Trained Logistic Regression + Random Forest + XGBoost")

    # Threshold selection (use RF probabilities on VAL)
    threshold = 0.5
    if threshold_mode.lower() == "auto":
        rf_val_p1 = models["RandomForest"].predict_proba(X_val)[:, 1]
        threshold = choose_threshold_for_at_risk(
            rf_val_p1, y_val, min_at_risk_precision=min_at_risk_precision
        )

    if threshold_mode.lower() == "auto":
        print(f"\n✓ Auto threshold selected on VAL set: {threshold:.2f}")


    # Evaluate on TEST
    results = []
    proba_for_roc = {}
    cms = {}

    for name, pipe in models.items():
        p1 = pipe.predict_proba(X_test)[:, 1]
        pred = (p1 >= threshold).astype(int)
        m = eval_predictions(y_test, p1, pred)
        m.update({
            "experiment": experiment.name,
            "model": name,
            "week_t": int(t),
            "threshold": float(threshold),
            "n_test": int(len(y_test)),
        })
        results.append(m)
        proba_for_roc[name] = p1
        cms[name] = np.array(m["confusion_matrix"])

        # console output
        m["threshold"] = float(threshold)  # ensure present for printing
        print_model_metrics_nice(name.lower(), m)

    # Logistic Regression feature importance (coefficients)
    try:
        lr_pipe = models["LogReg"]
        prep_lr = lr_pipe.named_steps["prep"]
        feat_names = get_feature_names(prep_lr)

        coef = lr_pipe.named_steps["model"].coef_[0]
        coef_series = pd.Series(np.abs(coef), index=feat_names).sort_values(ascending=False).head(25)

        coef_series.to_frame("abs_coef").to_csv(
            out_dir / f"top_features_week{t}_{experiment.name}_LogReg.csv"
        )

        save_feature_importance_plot(
            out_dir / f"top_features_week{t}_{experiment.name}_LogReg.png",
            importance=coef_series,
            title=f"Top LogReg Features | Week {t} | {experiment.name}",
        )
    except Exception as e:
        print(f"[warn] Could not export LogReg feature importance: {e}")

    # Plots
    if make_plots:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_roc_plot(
            out_dir / f"roc_week{t}_{experiment.name}.png",
            y_test,
            proba_for_roc,
            title=f"ROC - Week {t} - {experiment.name} (thr={threshold:.2f})",
        )
        # Save RF CM
        if "RandomForest" in cms:
            save_cm_plot(
                out_dir / f"cm_week{t}_{experiment.name}_RandomForest.png",
                cms["RandomForest"],
                title=f"CM - Week {t} - {experiment.name} - RF (thr={threshold:.2f})",
            )

    # Save verbose classification report for RF
    out_dir.mkdir(parents=True, exist_ok=True)
    rf_pipe = models["RandomForest"]
    rf_p1 = rf_pipe.predict_proba(X_test)[:, 1]
    rf_pred = (rf_p1 >= threshold).astype(int)
    report = classification_report(
        y_test, rf_pred,
        target_names=["At-Risk (0)", "Success (1)"],
        digits=3,
        zero_division=0
    )
    (out_dir / f"classification_report_week{t}_{experiment.name}_RF.txt").write_text(report, encoding="utf-8")

    # Top features (best model here: RF by default)
    try:
        prep_fitted = rf_pipe.named_steps["prep"]
        feat_names = get_feature_names(prep_fitted)
        importances = rf_pipe.named_steps["model"].feature_importances_
        top = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(25)
        top.to_frame("importance").to_csv(out_dir / f"top_features_week{t}_{experiment.name}_RF.csv")

        # Save CSV
        top.to_frame("importance").to_csv(
            out_dir / f"top_features_week{t}_{experiment.name}_RF.csv"
        )

        # Save plot
        save_feature_importance_plot(
            out_dir / f"top_features_week{t}_{experiment.name}_RF.png",
            importance=top,
            title=f"Top RF Features | Week {t} | {experiment.name}",
        )
    except Exception as e:
        print(f"[warn] Could not export top features for RF: {e}")

    return {
        "week_t": int(t),
        "experiment": experiment.name,
        "threshold": float(threshold),
        "results": results,
    }


def eval_week_fast_train_test(
    df_clean: pd.DataFrame,
    t: int,
    experiment: Experiment,
    model_name: str,
    *,
    seed: int,
) -> Dict:
    """
    Fast evaluation used for sweeps: group train/test only (like teammates' notebook).
    (We keep this because it's quick, but for "final numbers" prefer the 3-way split.)
    """
    X, y, groups = build_xy_for_week_snapshot(df_clean, t, drop_cols=experiment.drop_cols, drop_identifiers=True)
    if len(X) < 200:
        return {"skipped": True, "week_t": int(t), "experiment": experiment.name, "model": model_name}

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
    y_train, y_test = y.iloc[tr_idx].copy(), y.iloc[te_idx].copy()

    prep = build_preprocessor(X_train)

    if model_name == "LogReg":
        pipe = Pipeline(steps=[
            ("prep", prep),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ])
    elif model_name == "RandomForest":
        pipe = Pipeline(steps=[
            ("prep", prep),
            ("model", RandomForestClassifier(
                n_estimators=300, random_state=seed, n_jobs=-1, class_weight="balanced"
            )),
        ])
    else:
        raise ValueError(f"Unknown model_name={model_name}")

    pipe.fit(X_train, y_train)

    p1 = pipe.predict_proba(X_test)[:, 1]
    pred = (p1 >= 0.5).astype(int)
    m = eval_predictions(y_test, p1, pred)

    return {
        "week_t": int(t),
        "experiment": experiment.name,
        "model": model_name,
        "n_test": int(len(y_test)),
        "threshold": 0.5,
        **{k: m[k] for k in ["accuracy", "f1", "fbeta2", "roc_auc", "pr_auc", "recall_fail_0", "precision_fail_0"]},
    }



# =============================================================================
# Main driver
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--feature_store", type=str, default="../data/processed/ews_feature_store.csv",
                   help="Path to ews_feature_store.csv")
    p.add_argument("--out_dir", type=str, default="results", help="Output directory")

    # Main (report) run
    p.add_argument("--experiment", type=str, default="E4_full_realistic",
               choices=["E1_engagement_only", "E2_engagement_demo", "E3_engagement_assess", "E4_full_realistic"],
               help="Which experiment config to use for the main run")
    p.add_argument("--pred_week", type=int, default=4, help="Week t for the main run")


    # threshold options
    p.add_argument("--threshold", type=str, default="0.5",
                   help='Fixed threshold for class 1 OR "auto" to tune on VAL for at-risk detection.')
    p.add_argument("--min_at_risk_precision", type=float, default=0.0,
                   help="When threshold=auto, require precision for class 0 >= this value")

    # Sweeps
    p.add_argument("--weeks", type=int, nargs="*", default=[2, 4, 6, 8, 10, 12, 14, 16],
                   help="Weeks to sweep for baseline tables/plots")
    p.add_argument("--skip_sweep", action="store_true", help="Skip baseline sweep outputs")

    # Confusion matrix export for selected weeks
    p.add_argument("--weeks_cm", type=int, nargs="*", default=[4],
                   help="Weeks to export confusion matrices for (baseline sweep)")

    # Plots
    p.add_argument("--plots", action="store_true", help="Save plots for main run and sweep")

    # XGBoost
    p.add_argument("--xgb_experiment", type=str, default="E4_full_realistic",
               choices=["E1_engagement_only", "E2_engagement_demo", "E3_engagement_assess", "E4_full_realistic"],
               help="Experiment config to use for XGBoost run")
    p.add_argument("--use_xgb_main", action="store_true", help="Run XGBoost in the main per-week run")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fs_path = Path(args.feature_store)
    if not fs_path.exists():
        raise FileNotFoundError(f"Feature store not found: {fs_path.resolve()}")

    df = pd.read_csv(fs_path)
    df_clean = clean_for_classification(df)

    experiments = build_experiments(df_clean)

    # -----------------------
    # MAIN RUN (3-way split)
    # -----------------------
    exp = experiments[args.experiment]
    threshold_mode = args.threshold.strip().lower()
    if threshold_mode != "auto":
        # validate numeric
        float(args.threshold)

    print()
    log_block(f"RUN: Week {args.pred_week} snapshot model (latest <= week)", ch="=")
    log_block(f"MAIN RUN | experiment={exp.name} | week={args.pred_week} | threshold={args.threshold}", ch="=")

    main_out = train_eval_models_single_week(
        df_clean=df_clean,
        t=args.pred_week,
        experiment=exp,
        seed=args.seed,
        threshold_mode=args.threshold,
        min_at_risk_precision=args.min_at_risk_precision,
        make_plots=args.plots,
        out_dir=out_dir,
        use_xgb_main=args.use_xgb_main,
    )

    # Save main run JSON
    with open(out_dir / "main_run.json", "w", encoding="utf-8") as f:
        json.dump(main_out, f, indent=2)

    # -----------------------
    # SWEEP (fast train/test)
    # -----------------------
    if not args.skip_sweep:
        print("\n" + "=" * 80)
        print("BASELINE SWEEP (fast train/test) across weeks/experiments/models")
        print("=" * 80)

        rows = []
        for exp_name, exp_cfg in experiments.items():
            for model_name in ["LogReg", "RandomForest"]:
                for t in args.weeks:
                    r = eval_week_fast_train_test(
                        df_clean=df_clean, t=t, experiment=exp_cfg, model_name=model_name, seed=args.seed
                    )
                    if r.get("skipped"):
                        continue
                    rows.append(r)

        results = pd.DataFrame(rows).sort_values(["experiment", "model", "week_t"])
        results.to_csv(out_dir / "sweep_results.csv", index=False)

        # Exports similar to teammates
        _ = export_pivot(out_dir, results, value_col="roc_auc", out_name="roc_auc_over_time.csv")
        _ = export_pivot(out_dir, results, value_col="recall_fail_0", out_name="recall_fail_over_time.csv")

        # Plots
        if args.plots and not results.empty:
            save_metric_over_time_plot(
                out_dir / "roc_auc_over_time.png",
                results,
                value_col="roc_auc",
                title="ROC-AUC over time (weekly snapshots, fast train/test)",
            )
            save_metric_over_time_plot(
                out_dir / "recall_fail0_over_time.png",
                results,
                value_col="recall_fail_0",
                title="Recall for fail/at-risk (class 0) over time (fast train/test)",
            )

        # Confusion matrices for selected weeks (for each experiment/model)
        cm_rows = []
        for exp_name, exp_cfg in experiments.items():
            for model_name in ["LogReg", "RandomForest"]:
                for t in args.weeks_cm:
                    # re-train quickly and capture CM at threshold=0.5
                    X, y, groups = build_xy_for_week_snapshot(
                        df_clean, t, drop_cols=exp_cfg.drop_cols, drop_identifiers=True
                    )
                    if len(X) < 200:
                        continue
                    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
                    tr_idx, te_idx = next(gss.split(X, y, groups))
                    X_train, X_test = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
                    y_train, y_test = y.iloc[tr_idx].copy(), y.iloc[te_idx].copy()

                    prep = build_preprocessor(X_train)

                    if model_name == "LogReg":
                        pipe = Pipeline(steps=[
                            ("prep", prep),
                            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)),
                        ])
                    else:
                        pipe = Pipeline(steps=[
                            ("prep", prep),
                            ("model", RandomForestClassifier(n_estimators=300, random_state=args.seed, n_jobs=-1, class_weight="balanced")),
                        ])

                    pipe.fit(X_train, y_train)
                    p1 = pipe.predict_proba(X_test)[:, 1]
                    pred = (p1 >= 0.5).astype(int)
                    cm = confusion_matrix(y_test, pred, labels=[0, 1])
                    tn, fp, fn, tp = cm.ravel()

                    cm_rows.append({
                        "experiment": exp_name,
                        "model": model_name,
                        "week_t": int(t),
                        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                    })

                    if args.plots:
                        save_cm_plot(
                            out_dir / f"cm_week{t}_{exp_name}_{model_name}.png",
                            cm,
                            title=f"Confusion Matrix | {exp_name} | {model_name} | week={t}",
                        )

        cm_df = pd.DataFrame(cm_rows).sort_values(["experiment", "model", "week_t"])
        if not cm_df.empty:
            cm_df.to_csv(out_dir / "confusion_matrices_selected_weeks.csv", index=False)

    print("\nDONE")
    print("=" * 80)
    print(f"Outputs saved in: {out_dir.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
