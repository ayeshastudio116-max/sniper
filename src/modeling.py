"""PHASE 3 - Model training + bot reverse engineering.

Uses ONLY the leakage-safe ``model_dataset.parquet`` built in Phase 2 and the
chronological train/validation/test split created there. NO random split, NO
reshuffling across time. The test set is evaluated exactly once, after model
selection and threshold selection are locked.

Objective: reproduce the target bot's token-selection behavior and identify the
features that best explain its decisions.

Outputs:
  tables/*.csv               metrics, comparison, thresholds, importance, stability
  figures/*.png              PR curve, top-10 importance, confusion matrices
  figures/features/*.png     top-feature distributions (bought vs not)
  reports/model_card.md      model card
  reports/hypothesized_bot_rules.md
  reports/modeling_report.md phase-3 summary
  models/*.joblib            final model + preprocessor + full pipeline

Usage:
    python -m src.modeling
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

import joblib

from src.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TABLES_DIR, RANDOM_SEED
from src.preprocess import FeaturePreprocessor

logger = logging.getLogger("modeling")

DATASET_PATH = TABLES_DIR / "model_dataset.parquet"
AUDIT_PATH = TABLES_DIR / "feature_timestamp_audit.csv"
SPLIT_PATH = TABLES_DIR / "time_split_summary.csv"

# Non-feature columns carried in the dataset (identifiers, time, label).
META_COLS = ("token_id", "deployer", "deploy_time", "deploy_slot", "bot_bought")

# Identifiers excluded from modeling (memorization / leakage risk).
EXCLUDED_IDENTIFIERS = {
    "token_id": "raw token address - unique identifier, memorization risk",
    "deployer": "raw wallet address - high-cardinality identifier, memorization risk",
    "deploy_slot": "block number - near-time-axis identifier, can memorize periods",
}

# Column-name patterns that would indicate post-decision data leaked in.
FORBIDDEN_NAME_PATTERNS = ("outcome", "future", "candle", "close", "peak",
                           "post", "return", "price_")

# Class weights for HistGradientBoosting (which has no direct class_weight param).
def _balanced_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    n = len(y)
    w = np.empty_like(y, dtype=float)
    for c, k in zip(classes, counts):
        w[y == c] = n / (2.0 * k)
    return w


# --------------------------------------------------------------------------- #
# Feature preprocessing (fitted on TRAIN only)
# --------------------------------------------------------------------------- #
# Verification + split
# --------------------------------------------------------------------------- #
def verify_leakage_safety(ds: pd.DataFrame) -> pd.DataFrame:
    """Structural leakage checks on the feature table (Phase-2 audit rerun)."""
    audit = pd.read_csv(AUDIT_PATH)
    feats = [c for c in ds.columns if c not in META_COLS]
    audit_feats = set(audit["feature_name"].astype(str))
    unknown = [c for c in feats if c not in audit_feats]
    if unknown:
        raise RuntimeError(f"LEAKAGE STOP: features missing from Phase-2 audit: {unknown}")
    flagged = audit.loc[audit["feature_name"].isin(feats),
                        ["feature_name", "is_pre_decision"]]
    if not bool(flagged["is_pre_decision"].all()):
        bad = flagged.loc[~flagged["is_pre_decision"].astype(bool), "feature_name"].tolist()
        raise RuntimeError(f"LEAKAGE STOP: post-decision features found: {bad}")
    if not ds["bot_bought"].isin({0, 1}).all():
        raise RuntimeError("LEAKAGE STOP: bot_bought not binary.")
    if not pd.api.types.is_datetime64_any_dtype(ds["deploy_time"]):
        raise RuntimeError("LEAKAGE STOP: deploy_time is not a datetime column.")
    forbidden = [c for c in feats if any(p in c.lower() for p in FORBIDDEN_NAME_PATTERNS)]
    if forbidden:
        raise RuntimeError(f"LEAKAGE STOP: possible outcome/future columns: {forbidden}")
    if not ds["deploy_time"].is_monotonic_increasing:
        raise RuntimeError("LEAKAGE STOP: dataset is not sorted by deploy_time.")
    logger.info("Leakage checks passed: %d features, all pre_decision.", len(feats))
    return audit


def verify_split(ds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Reproduce the exact Phase-2 chronological 70/15/15 split."""
    summary = pd.read_csv(SPLIT_PATH).set_index("split")
    m = ds.sort_values("deploy_time")
    n = len(m)
    cut1, cut2 = int(n * 0.70), int(n * 0.85)
    parts = {"train": m.iloc[:cut1], "validation": m.iloc[cut1:cut2],
             "test": m.iloc[cut2:]}
    for name, part in parts.items():
        got_rows, got_pos = len(part), int(part["bot_bought"].sum())
        exp_rows = int(summary.loc[name, "row_count"])
        exp_pos = int(summary.loc[name, "positive_count"])
        if got_rows != exp_rows or got_pos != exp_pos:
            raise RuntimeError(
                f"Split mismatch for '{name}': got {got_rows} rows/{got_pos} pos, "
                f"Phase-2 recorded {exp_rows} rows/{exp_pos} pos.")
    # chronological + non-overlapping
    for a, b in (("train", "validation"), ("validation", "test")):
        if parts[a]["deploy_time"].max() > parts[b]["deploy_time"].min():
            raise RuntimeError(f"Split overlap between {a} and {b}.")
    logger.info("Chronological split reproduced from Phase 2 "
                "(train=%d, validation=%d, test=%d).",
                *(len(parts[k]) for k in ("train", "validation", "test")))
    return parts


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def threshold_sweep(y_true, y_score, grid: np.ndarray) -> list[dict]:
    """Vectorized precision/recall/F1 over a threshold grid."""
    y = y_true.to_numpy() if isinstance(y_true, (pd.Series, pd.Index)) else np.asarray(y_true)
    s = np.asarray(y_score)
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]
    n = len(y)
    total_pos = int(y.sum())
    rows = []
    for t in grid:
        pred_pos = n - int(np.searchsorted(sorted_s, t, side="left"))
        tp = int(sorted_y[n - pred_pos:].sum()) if pred_pos else 0
        fp = pred_pos - tp
        prec = tp / pred_pos if pred_pos else 0.0
        rec = tp / total_pos if total_pos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"threshold": float(t), "precision": round(prec, 6),
                     "recall": round(rec, 6), "f1": round(f1, 6),
                     "predicted_positives": pred_pos})
    return rows


def select_operating_threshold(y_true: pd.Series, y_score: np.ndarray) -> float:
    """F1-maximizing threshold on a fixed dense grid (validation only)."""
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    grid = np.unique(np.concatenate([thr, np.linspace(0, 1, 401)]))
    best_t, best_f1 = 0.5, -1.0
    for row in threshold_sweep(y_true, y_score, grid):
        if row["f1"] > best_f1:
            best_t, best_f1 = row["threshold"], row["f1"]
    return float(best_t)


def metrics_at(y_true: pd.Series, y_score: np.ndarray,
               threshold: float) -> dict[str, Any]:
    y_pred = (y_score >= threshold).astype(int)
    pos = int(y_pred.sum())
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "threshold": float(threshold),
        "predicted_positives": pos,
        "actual_positives": int(y_true.sum()),
        "n": len(y_true),
    }


# --------------------------------------------------------------------------- #
# Model training helpers
# --------------------------------------------------------------------------- #
def _prepare(X: pd.DataFrame, y: pd.Series, prep: FeaturePreprocessor):
    Xp = prep.transform(X)
    return Xp, y.to_numpy()


def _fit_eval(model, prep: FeaturePreprocessor, Xtr: pd.DataFrame,
              ytr: pd.Series, Xva: pd.DataFrame, yva: pd.Series) -> dict:
    Xtrp, ytrn = _prepare(Xtr, ytr, prep)
    model.fit(Xtrp, ytrn)
    y_score = model.predict_proba(prep.transform(Xva))[:, 1]
    thr = select_operating_threshold(yva, y_score)
    return metrics_at(yva, y_score, thr)


def logistic_grid() -> list[dict]:
    return [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]


def tree_grid() -> list[dict]:
    return [{"max_depth": d, "min_samples_leaf": m}
            for d in (3, 5, 7, None)
            for m in (5, 50, 200)]


def forest_grid() -> list[dict]:
    return [{"max_depth": d, "min_samples_leaf": m}
            for d in (None, 12)
            for m in (5, 50)]


def gb_grid() -> list[dict]:
    return [{"max_leaf_nodes": l, "min_samples_leaf": m}
            for l in (15, 31)
            for m in (20, 100)]


def make_model(kind: str, params: dict):
    if kind == "logistic":
        return LogisticRegression(class_weight="balanced",
                                  C=params.get("C", 1.0), max_iter=2000,
                                  random_state=RANDOM_SEED)
    if kind == "tree":
        return DecisionTreeClassifier(class_weight="balanced",
                                      random_state=RANDOM_SEED, **params)
    if kind == "forest":
        return RandomForestClassifier(n_estimators=300,
                                      class_weight="balanced", n_jobs=-1,
                                      random_state=RANDOM_SEED, **params)
    if kind == "extratrees":
        return ExtraTreesClassifier(n_estimators=300,
                                    class_weight="balanced", n_jobs=-1,
                                    random_state=RANDOM_SEED, **params)
    if kind == "gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.1,
                                              random_state=RANDOM_SEED, **params)
    raise ValueError(f"Unknown model kind: {kind}")


def train_best(kind: str, prep: FeaturePreprocessor, Xtr: pd.DataFrame,
               ytr: pd.Series, Xva: pd.DataFrame, yva: pd.Series,
               results: dict[str, list]) -> dict:
    grid = {"logistic": logistic_grid, "tree": tree_grid,
            "forest": forest_grid, "extratrees": forest_grid,
            "gradient_boosting": gb_grid}[kind]()
    results[kind] = []
    best = None
    for params in grid:
        if kind == "gradient_boosting":
            model = make_model(kind, params)
            Xtrp, ytrn = _prepare(Xtr, ytr, prep)
            model.fit(Xtrp, ytrn, sample_weight=_balanced_weights(ytrn))
            y_score = model.predict_proba(prep.transform(Xva))[:, 1]
            thr = select_operating_threshold(yva, y_score)
            m = metrics_at(yva, y_score, thr)
        else:
            model = make_model(kind, params)
            m = _fit_eval(model, prep, Xtr, ytr, Xva, yva)
        m["params"] = str(params)
        results[kind].append(m)
        if best is None or m["pr_auc"] > best["pr_auc"]:
            best = {**m, "model": model, "params_dict": params}
    logger.info("%s: best PR-AUC %.4f (%s)", kind, best["pr_auc"], best["params"])
    return best


# --------------------------------------------------------------------------- #
# Importance, direction, stability
# --------------------------------------------------------------------------- #
def pr_auc_score(model, X: pd.DataFrame, y: np.ndarray) -> float:
    return float(average_precision_score(y, model.predict_proba(X)[:, 1]))


def permutation_pr_drop(model, X: pd.DataFrame, y: np.ndarray, rng,
                        n_repeats: int = 10,
                        cap: int = 50_000) -> dict[str, float]:
    """PR-AUC drop when permuting each feature (model-agnostic importance)."""
    if len(X) > cap:
        idx = rng.choice(len(X), size=cap, replace=False)
        Xs, ys = X.iloc[idx], y[idx]
    else:
        Xs, ys = X, y
    base = pr_auc_score(model, Xs, ys)
    cols = list(X.columns)
    arr = Xs.to_numpy(copy=True)
    drops: dict[str, list[float]] = {c: [] for c in cols}
    for _ in range(n_repeats):
        for j, c in enumerate(cols):
            perm = rng.permutation(arr[:, j])
            Xp = Xs.copy()
            Xp[c] = perm
            drops[c].append(base - pr_auc_score(model, Xp, ys))
    return {c: float(np.mean(v)) for c, v in drops.items()}


def feature_direction(X: pd.DataFrame, y_score: np.ndarray,
                      rng) -> dict[str, float]:
    """Spearman correlation of each feature with predicted probability (train)."""
    out: dict[str, float] = {}
    for c in X.columns:
        v = X[c].astype("float64").to_numpy()
        if np.all(np.isnan(v)) or np.nanmin(v) == np.nanmax(v):
            out[c] = 0.0
            continue
        r, _ = spearmanr(v, y_score)
        out[c] = float(r)
    return out


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def feature_group(feature: str) -> str:
    if feature.endswith("_is_missing"):
        return "missingness"
    if feature.startswith("deployer_"):
        return "deployer_history"
    if feature.startswith(("name_", "ticker_")):
        return "historical_metadata"
    if feature in ("deploy_hour", "deploy_minute", "deploy_dayofweek",
                   "deploy_is_weekend", "deploy_hour_bucket",
                   "time_since_previous_deploy_s") or feature.startswith("deployments_last_"):
        return "temporal"
    if feature in ("dev_buy_amount", "dev_buy_pct", "tx_fee", "priority_fee",
                   "compute_units", "bundle_flag", "deploy_tx_index"):
        return "deployment_transaction"
    if feature.startswith(("has_", "metadata_", "name_", "ticker_")):
        return "metadata"
    if "deploy_age" in feature or feature.startswith("deployer_first") or \
            feature.startswith("deployer_time_since"):
        return "wallet"
    return "other"


FEATURE_INTERPRETATION = {
    "dev_buy_amount": "Size of the deployer's own initial buy at deployment",
    "dev_buy_pct": "Deployer's initial buy as a share of token supply",
    "deployer_previous_deploy_count": "Number of tokens the deployer launched before",
    "deployer_time_since_previous_deploy_s": "Time since the deployer's prior launch",
    "deployer_days_active": "Days between the deployer's first and current launch",
    "deployer_deploys_last_24h": "Deployer launches in the prior 24 hours",
    "deployer_deploys_last_7d": "Deployer launches in the prior 7 days",
    "deployer_deploys_last_1h": "Deployer launches in the prior hour",
    "deployer_prior_mean": "Mean outcome of the deployer's prior tokens",
    "deployer_prior_median": "Median outcome of the deployer's prior tokens",
    "deployer_prior_success_count": "Number of the deployer's prior tokens that succeeded",
    "deployer_prior_success_rate": "Share of the deployer's prior tokens that succeeded",
    "deployer_first_deploy_age_s": "Age of the deployer wallet at deployment",
    "deployer_time_since_last_deploy_s": "Time since the deployer's immediately-prior launch",
    "tx_fee": "Transaction fee of the deployment transaction",
    "priority_fee": "Priority fee / tip of the deployment transaction",
    "bundle_flag": "Whether the deployment was sent as a bundle (Jito-style)",
    "deploy_tx_index": "Index of the deployment transaction in its block",
    "has_website": "Whether the token listed a website",
    "has_twitter": "Whether the token listed a Twitter/X handle",
    "has_telegram": "Whether the token listed a Telegram channel",
    "has_image": "Whether the token provided an image",
    "social_count": "Number of social links provided",
    "metadata_completeness_ratio": "Share of optional metadata fields filled in",
    "name_exists": "Whether a token name is present",
    "name_length": "Length of the token name",
    "name_word_count": "Number of words in the token name",
    "name_digit_count": "Number of digits in the token name",
    "name_special_count": "Number of non-alphanumeric characters in the name",
    "name_previous_uses_global": "How often the name was used across all tokens before",
    "name_previous_uses_same_deployer": "How often this deployer reused the name before",
    "ticker_exists": "Whether a ticker/symbol is present",
    "ticker_length": "Length of the ticker/symbol",
    "ticker_has_digit": "Whether the ticker contains a digit",
    "ticker_has_special": "Whether the ticker contains special characters",
    "ticker_previous_uses_global": "How often the ticker was used across all tokens before",
    "ticker_previous_uses_same_deployer": "How often this deployer reused the ticker before",
    "deploy_hour": "Hour of day of the deployment",
    "deploy_minute": "Minute of the deployment",
    "deploy_dayofweek": "Day of week of the deployment",
    "deploy_is_weekend": "Whether deployment happened on a weekend",
    "deploy_hour_bucket": "Six-hour time-of-day bucket of the deployment",
    "deployments_last_5m": "Tokens deployed in the prior 5 minutes (market-wide)",
    "deployments_last_15m": "Tokens deployed in the prior 15 minutes",
    "deployments_last_1h": "Tokens deployed in the prior hour",
    "deployments_last_6h": "Tokens deployed in the prior 6 hours",
    "deployments_last_24h": "Tokens deployed in the prior 24 hours",
    "time_since_previous_deploy_s": "Seconds since the previous token was deployed (market-wide)",
}


def interpretation(feature: str) -> str:
    if feature.endswith("_is_missing"):
        base = feature[: -len("_is_missing")]
        return f"{interpretation(base)} is UNKNOWN (e.g. first-time deployer)"
    return FEATURE_INTERPRETATION.get(
        feature, feature_group(feature).replace("_", " ").title())


def direction_word(r: float) -> str:
    return "positive" if r > 0 else "negative"


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{DATASET_PATH} not found. Run Phase 2 (python -m src.feature_engineering) first.")
    return pd.read_parquet(DATASET_PATH)


def feature_columns(ds: pd.DataFrame) -> list[str]:
    return [c for c in ds.columns if c not in META_COLS]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def save_pr_curve(models: dict[str, tuple], y_true, Xva: pd.DataFrame,
                  prep: FeaturePreprocessor, best_name: str,
                  best_threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (model, _thr) in models.items():
        y_score = model.predict_proba(prep.transform(Xva))[:, 1]
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        lw = 2.6 if name == best_name else 1.6
        ax.plot(rec, prec, lw=lw,
                label=f"{name} (AP={average_precision_score(y_true, y_score):.3f})")
    bp = best_name
    ys = models[bp][0].predict_proba(prep.transform(Xva))[:, 1]
    prec, rec, _ = precision_recall_curve(y_true, ys)
    f1 = 2 * prec * rec / np.where(prec + rec == 0, 1.0, prec + rec)
    idx = int(np.argmax(f1))
    ax.scatter([rec[idx]], [prec[idx]], marker="o", s=70, color="k", zorder=5)
    ax.annotate(f"operating point\n(thr={best_threshold:.3f})",
                (rec[idx], prec[idx]), textcoords="offset points",
                xytext=(8, -12), fontsize=9)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves - validation period")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=150)
    plt.close(fig)


def save_confusion(y_true, y_pred, title: str, name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=["actual 0", "actual 1"],
                 columns=["pred 0", "pred 1"]).to_csv(
        TABLES_DIR / f"confusion_matrix_{name}.csv")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=13, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["pred 0", "pred 1"])
    ax.set_yticks([0, 1], ["actual 0", "actual 1"])
    ax.set_title(title)
    fig.colorbar(im, shrink=0.85)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)


def save_top10_bar(top: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    rows = top.sort_values("importance")
    ax.barh(rows["feature"], rows["importance"], color="#1f77b4")
    ax.set_xlabel("Permutation PR-AUC drop (validation)")
    ax.set_title("Top-10 features by model-agnostic importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top10_feature_importance.png", dpi=150)
    plt.close(fig)


def save_feature_distributions(top: pd.DataFrame, ds: pd.DataFrame,
                               train_idx: np.ndarray, val_idx: np.ndarray) -> None:
    feats = top["feature"].tolist()
    sub = ds.iloc[np.concatenate([train_idx, val_idx])]
    feat_dir = FIGURES_DIR / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    for c in feats:
        s = sub[c]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        vals = s.astype("float64")
        if vals.nunique() <= 2:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for label, color in ((0, "#7f7f7f"), (1, "#d62728")):
            part = vals[sub["bot_bought"] == label].dropna()
            if len(part):
                ax.hist(part, bins=30, alpha=0.55, color=color,
                        label=f"bot_bought={label}")
        ax.set_xlabel(interpretation(c))
        ax.set_ylabel("count")
        ax.set_title(c)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        safe = c.replace("/", "_").replace("\\", "_")
        fig.savefig(feat_dir / f"{safe}.png", dpi=150)
        plt.close(fig)


def save_tree_plot(model, prep: FeaturePreprocessor, name: str) -> None:
    try:
        fig, ax = plt.subplots(figsize=(18, 9))
        plot_tree(model, ax=ax, filled=True, rounded=True, fontsize=7,
                  feature_names=prep.get_feature_names_out(),
                  class_names=["0", "1"], max_depth=3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"decision_tree_{name}.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Tree plot unavailable: %s", exc)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def write_rules(top: pd.DataFrame, stability: pd.DataFrame,
                direction: dict[str, float]) -> None:
    lines = [
        "# Hypothesized Bot Selection Rules",
        "",
        "> Hypotheses reconstructed from the Phase-3 model. They describe what the "
        "model associates with a higher predicted probability of a bot purchase. "
        "They are NOT confirmed facts about the bot. Wording uses associations, "
        "never causation.",
        "",
    ]
    for i, row in top.head(10).iterrows():
        f = row["feature"]
        d = direction_word(direction.get(f, 0.0))
        srow = stability.loc[stability["feature"] == f]
        if len(srow):
            signs = [str(srow.iloc[0][c]) for c in
                     ("sign_train", "sign_validation", "sign_test")]
            agree = len({s for s in signs}) == 1
        else:
            agree = False
        imp = float(row["importance"])
        if float(row["rank"]) <= 3 and agree and imp > 0:
            conf = "High"
        elif float(row["rank"]) <= 6 and imp > 0:
            conf = "Medium"
        else:
            conf = "Low"
        lines += [
            f"## Rule {int(row['rank'])}",
            f"**Evidence:** rank {int(row['rank'])} of 10 by validation PR-AUC "
            f"permutation importance (drop {imp:.4f}).",
            f"**Feature:** `{f}`",
            f"**Direction:** {d} association",
            f"**Interpretation:** {interpretation(f)}. Higher values are "
            f"associated with a {'greater' if d == 'positive' else 'lower'} "
            f"model-predicted probability of a bot purchase.",
            f"**Confidence:** {conf}",
            "",
        ]
    lines += ["", "## Notes", "",
              "* Same-sign across train/validation/test strengthens confidence.",
              "* Rules below the top 3 are speculative and used only for direction.",
              ]
    (REPORTS_DIR / "hypothesized_bot_rules.md").write_text(
        "\n".join(lines), encoding="utf-8")


def write_model_card(split_summary: pd.DataFrame, final_name: str,
                     val: dict, test: dict, top: pd.DataFrame,
                     operating_threshold: float, feats: list[str]) -> None:
    lines = [
        "# Model Card - Solana Sniper Bot Predictor",
        "",
        "## Model Purpose",
        "Predict whether the target sniper bot purchases a newly deployed "
        "pump.fun token, using only information available at the deployment "
        "moment (t_decision).",
        "",
        "## Training Data",
        "Leakage-safe feature matrix `model_dataset.parquet` built in Phase 2 "
        f"from {split_summary['row_count'].sum()} token deployments "
        f"({int(split_summary['positive_count'].sum())} bought).",
        "",
        "## Feature Groups",
        "deployer history, wallet age/activity, deployment transaction, metadata, "
        "historical name/ticker reuse, temporal, and missingness indicators.",
        "",
        "## Target Definition",
        "`bot_bought = 1` if the target wallet holds/bought the token "
        "(label from Phase 2; see feature_engineering_report.md).",
        "",
        "## Leakage Prevention",
        "All 47 features registered as pre-decision in "
        "`feature_timestamp_audit.csv` and re-verified at Phase-3 load. "
        "Identifiers (token_id, deployer, deploy_slot) excluded from modeling.",
        "",
        "## Train/Validation/Test Periods",
        "Chronological 70/15/15 split fixed in Phase 2 "
        "(see `time_split_summary.csv`); reproduced exactly and verified.",
        "",
        "## Model Type",
        f"Final: **{final_name}** (trained on train only; hyperparameters "
        "selected on validation only).",
        "",
        "## Class Imbalance Handling",
        "class_weight='balanced' (sample weights for gradient boosting); "
        "validation/test never rebalanced.",
        "",
        "## Threshold Selection",
        f"Operating threshold {operating_threshold:.4f} = F1-maximizing point on "
        "the VALIDATION period only.",
        "",
        "## Validation Performance",
        _fmt_metrics(val),
        "",
        "## Held-Out Test Performance",
        _fmt_metrics(test),
        "",
        "## Top 10 Features",
        *[f"{int(r['rank'])}. `{r['feature']}` - {interpretation(r['feature'])}"
          for _, r in top.head(10).iterrows()],
        "",
        "## Limitations",
        "* Fit on synthetic fixture data; real competition data will change all numbers.",
        "* Associations only; no causal claims about the bot.",
        "* Rare-positive evaluation (PR metrics) - accuracy is misleading here.",
        "",
        "## Potential Distribution Shift",
        "The bot's behavior may change over time. See `feature_stability.csv` and "
        "`time_drift.csv` for the stability/drift analysis.",
        "",
    ]
    (REPORTS_DIR / "model_card.md").write_text("\n".join(lines), encoding="utf-8")


def _fmt_metrics(m: dict) -> str:
    return (f"PR-AUC {m['pr_auc']:.4f}, precision {m['precision']:.4f}, "
            f"recall {m['recall']:.4f}, F1 {m['f1']:.4f} at threshold "
            f"{m['threshold']:.4f} ({m['predicted_positives']:,}/{m['n']:,} "
            f"predicted positive).")


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
class Phase3Runner:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(RANDOM_SEED)
        self.report_lines: list[str] = []
        self.best: dict = {}

    def run(self) -> None:
        ds = load_dataset()
        feats = feature_columns(ds)
        logger.info("Dataset: %d rows, %d feature columns.", len(ds), len(feats))
        verify_leakage_safety(ds)
        parts = verify_split(ds)
        train, val, test = parts["train"], parts["validation"], parts["test"]

        train_idx = train.index.to_numpy()
        val_idx = val.index.to_numpy()

        Xtr, ytr = train[feats], train["bot_bought"]
        Xva, yva = val[feats], val["bot_bought"]
        Xte, yte = test[feats], test["bot_bought"]

        prep = FeaturePreprocessor(missing_indicators=True)
        prep.fit(Xtr, ytr)

        results: dict[str, list[dict]] = {}
        trained: dict[str, dict] = {}
        for kind, fname in (("logistic", "logistic_validation_metrics.csv"),
                            ("tree", "tree_validation_metrics.csv"),
                            ("forest", "ensemble_validation_metrics.csv"),
                            ("extratrees", "extratrees_validation_metrics.csv"),
                            ("gradient_boosting", "gb_validation_metrics.csv")):
            b = train_best(kind, prep, Xtr, ytr, Xva, yva, results)
            trained[kind] = b
            pd.DataFrame(results[kind]).to_csv(TABLES_DIR / fname, index=False)
            if kind == "tree":
                save_tree_plot(b["model"], prep, "validation")

        # ---- comparison + selection ---------------------------------------
        comp_rows = []
        for kind, b in trained.items():
            comp_rows.append({
                "model": kind,
                "precision": round(b["precision"], 4),
                "recall": round(b["recall"], 4),
                "f1": round(b["f1"], 4),
                "pr_auc": round(b["pr_auc"], 4),
                "threshold": round(b["threshold"], 4),
                "predicted_positives": b["predicted_positives"],
                "params": b["params"],
            })
        comp = pd.DataFrame(comp_rows).sort_values(
            ["pr_auc", "f1"], ascending=False).reset_index(drop=True)
        comp.insert(0, "rank", comp.index + 1)
        comp.to_csv(TABLES_DIR / "model_comparison.csv", index=False)
        logger.info("Model comparison:\n%s", comp.to_string(index=False))

        final_name = str(comp.iloc[0]["model"])
        self.best = trained[final_name]
        logger.info("Selected model: %s (validation PR-AUC %.4f).",
                    final_name, self.best["pr_auc"])

        # ---- threshold analysis (validation only) --------------------------
        y_val_score = self.best["model"].predict_proba(prep.transform(Xva))[:, 1]
        prec, rec, thr = precision_recall_curve(yva, y_val_score)
        grid = np.unique(np.concatenate([thr, np.linspace(0, 1, 401)]))
        thr_df = pd.DataFrame(threshold_sweep(yva, y_val_score, grid))
        thr_df.to_csv(TABLES_DIR / "threshold_analysis.csv", index=False)
        operating = select_operating_threshold(yva, y_val_score)
        op_f1 = float(thr_df.loc[thr_df["threshold"] == operating, "f1"].iloc[0])
        self.report_lines.append(
            f"Operating threshold (max F1 on validation): {operating:.4f} "
            f"(F1 {op_f1:.4f})")
        # keep comparison/validation numbers consistent with the operating point
        comp.loc[comp["model"] == final_name, "threshold"] = round(operating, 4)
        comp.to_csv(TABLES_DIR / "model_comparison.csv", index=False)

        # ---- final lock + single test evaluation ---------------------------
        final_pipeline = Pipeline([("prep", prep), ("clf", self.best["model"])])
        joblib.dump(final_pipeline, MODELS_DIR / "final_pipeline.joblib")
        joblib.dump(self.best["model"], MODELS_DIR / "final_model.joblib")
        joblib.dump(prep, MODELS_DIR / "preprocessor.joblib")

        # verify pipeline reproduces training-time transform
        Xtr_manual = prep.transform(Xtr)
        Xtr_pipe = final_pipeline.named_steps["prep"].transform(Xtr)
        pd.testing.assert_frame_equal(Xtr_manual, Xtr_pipe)

        y_te_score = final_pipeline.predict_proba(Xte)[:, 1]
        test_metrics = metrics_at(yte, y_te_score, operating)
        test_metrics["threshold"] = operating
        pd.DataFrame([test_metrics]).to_csv(
            TABLES_DIR / "final_test_metrics.csv", index=False)
        save_confusion(yva, (y_val_score >= operating).astype(int),
                       "Confusion matrix - validation", "validation")
        save_confusion(yte, (y_te_score >= operating).astype(int),
                       "Confusion matrix - test (held out)", "test")

        # ---- importance + direction ----------------------------------------
        Xva_pp = prep.transform(Xva)
        drop_val = permutation_pr_drop(self.best["model"], Xva_pp, yva.to_numpy(),
                                       self.rng)
        y_tr_score = self.best["model"].predict_proba(
            prep.transform(Xtr))[:, 1]
        direction = feature_direction(prep.transform(Xtr), y_tr_score, self.rng)
        if hasattr(self.best["model"], "feature_importances_"):
            gain = dict(zip(Xva_pp.columns,
                            self.best["model"].feature_importances_))
        else:
            gain = {}

        top_rows = []
        for i, (f, imp) in enumerate(
                sorted(drop_val.items(), key=lambda kv: kv[1], reverse=True)):
            if imp < 0:
                imp = 0.0
            top_rows.append({
                "rank": i + 1,
                "feature": f,
                "importance": round(imp, 6),
                "tree_gain": round(gain.get(f, float("nan")), 6) if gain else "",
                "direction": direction_word(direction.get(f, 0.0)),
                "feature_group": feature_group(f),
                "interpretation": interpretation(f),
            })
        top_all = pd.DataFrame(top_rows)
        top10 = top_all.head(10)
        top10.to_csv(TABLES_DIR / "top10_features.csv", index=False)
        top_all.to_csv(TABLES_DIR / "feature_importance_all.csv", index=False)
        save_top10_bar(top10)

        # ---- stability (locked model, per split) ----------------------------
        stab_rows = []
        splits = {"train": (train[feats], train["bot_bought"]),
                  "validation": (val[feats], val["bot_bought"]),
                  "test": (test[feats], test["bot_bought"])}
        per_split_drop: dict[str, dict] = {}
        for name, (X, y) in splits.items():
            Xpp = prep.transform(X)
            drop = permutation_pr_drop(self.best["model"], Xpp, y.to_numpy(),
                                       self.rng, n_repeats=10)
            per_split_drop[name] = drop
            y_score = self.best["model"].predict_proba(Xpp)[:, 1]
            direction_split = feature_direction(Xpp, y_score, self.rng)
            for f in top_all["feature"]:
                stab_rows.append({
                    "feature": f,
                    "split": name,
                    "importance": round(drop.get(f, 0.0), 6),
                    "direction": direction_word(direction_split.get(f, 0.0)),
                })
        stab = pd.pivot_table(pd.DataFrame(stab_rows),
                              index="feature", columns="split",
                              values="importance").reset_index()
        stab.columns.name = None
        stab = stab.rename(columns={"train": "importance_train",
                                    "validation": "importance_validation",
                                    "test": "importance_test"})
        sign_rows = pd.DataFrame(stab_rows)
        for c, src in (("sign_train", "train"), ("sign_validation", "validation"),
                       ("sign_test", "test")):
            sign_map = dict(zip(sign_rows.loc[sign_rows["split"] == src, "feature"],
                                sign_rows.loc[sign_rows["split"] == src, "direction"]))
            stab[c] = stab["feature"].map(sign_map)
        stab.to_csv(TABLES_DIR / "feature_stability.csv", index=False)

        # ---- time drift (test period only, locked model) --------------------
        drift_rows = []
        te_order = test.sort_values("deploy_time")
        n3 = len(te_order)
        for k, (a, b) in enumerate(zip((0, n3 // 3, 2 * n3 // 3),
                                       (n3 // 3, 2 * n3 // 3, n3))):
            if a >= b:
                continue
            seg = te_order.iloc[a:b]
            ys = final_pipeline.predict_proba(seg[feats])[:, 1]
            m = metrics_at(seg["bot_bought"], ys, operating)
            drift_rows.append({"period": f"P{k + 1}",
                               "start": str(seg["deploy_time"].min()),
                               "end": str(seg["deploy_time"].max()),
                               **{k: round(v, 4) for k, v in m.items()
                                  if k in ("precision", "recall", "f1", "pr_auc")},
                               "n": m["n"], "actual_positives": m["actual_positives"]})
        pd.DataFrame(drift_rows).to_csv(TABLES_DIR / "time_drift.csv", index=False)

        # ---- distribution plots + reports ----------------------------------
        save_feature_distributions(top10, ds, train_idx, val_idx)
        save_pr_curve({k: (v["model"], v["threshold"]) for k, v in trained.items()},
                      yva, Xva, prep, final_name, operating)
        write_rules(top10, stab, direction)
        split_summary = pd.read_csv(SPLIT_PATH)
        write_model_card(split_summary, final_name, metrics_at(
            yva, y_val_score, operating), test_metrics, top10, operating, feats)

        self._write_report(ds, parts, comp, top10, test_metrics, operating,
                           final_name)
        logger.info("Phase 3 complete. Final model: %s", final_name)

    def _write_report(self, ds, parts, comp, top10, test_metrics,
                      operating, final_name) -> None:
        lines = [
            "# Phase 3 Report - Model Training + Bot Reverse Engineering", "",
            f"Generated: {pd.Timestamp.now('UTC').isoformat()}", "",
            f"Dataset rows: {len(ds):,}; features: {len(feature_columns(ds))}.",
            "Leakage checks: PASSED (all features pre-decision, identifiers "
            "excluded).", "",
            "## Chronological Split (Phase-2 boundaries, verified)", "",
            "| Split | Rows | Positive | Negative | Positive Rate |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name in ("train", "validation", "test"):
            p = parts[name]
            pos = int(p["bot_bought"].sum())
            lines.append(f"| {name} | {len(p):,} | {pos:,} | {len(p) - pos:,} "
                         f"| {pos / len(p):.4f} |")
        lines += ["", "## Model Comparison (validation)", "",
                  "| Model | PR-AUC | Precision | Recall | F1 | Threshold | Pred+ |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, r in comp.iterrows():
            lines.append(f"| {r['model']} | {r['pr_auc']:.4f} | {r['precision']:.4f} "
                         f"| {r['recall']:.4f} | {r['f1']:.4f} | {r['threshold']:.4f} "
                         f"| {int(r['predicted_positives']):,} |")
        lines += ["", "## Final Model Selection", "",
                  f"Selected: **{final_name}** by validation PR-AUC "
                  f"({comp.iloc[0]['pr_auc']:.4f}), with "
                  f"F1 {comp.iloc[0]['f1']:.4f} at threshold {operating:.4f}.",
                  "Test set was NOT used for selection.", "",
                  "## Held-Out Test (single evaluation)", "",
                  f"PR-AUC {test_metrics['pr_auc']:.4f}, precision "
                  f"{test_metrics['precision']:.4f}, recall "
                  f"{test_metrics['recall']:.4f}, F1 {test_metrics['f1']:.4f} "
                  f"at threshold {operating:.4f} "
                  f"({test_metrics['predicted_positives']:,}/"
                  f"{test_metrics['n']:,} predicted positive).", "",
                  "## Top-10 Features", "",
        ]
        for _, r in top10.iterrows():
            lines.append(f"{int(r['rank'])}. `{r['feature']}` "
                         f"(drop {r['importance']:.4f}, {r['direction']}) - "
                         f"{interpretation(r['feature'])}")
        lines += ["", "Stability and drift: see `feature_stability.csv` and "
                      "`time_drift.csv`.", "",
                  "Reproduce: `python -m src.modeling`",
        ]
        (REPORTS_DIR / "modeling_report.md").write_text("\n".join(lines),
                                                        encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 - model training + "
                                                 "bot reverse engineering")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        Phase3Runner().run()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("Phase 3 failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
