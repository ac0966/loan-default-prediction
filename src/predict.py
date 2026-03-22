"""
predict.py
----------
Production-style prediction pipeline for scoring new loan applications.

Once we have selected the best model, this module wraps it in a clean interface
that can be called from a downstream system — a loan processing API, a bank
employee portal, or a batch scoring job that runs overnight.

The key design decision: we return probabilities, not binary decisions. The bank
sets its own risk threshold based on its commercial strategy. A bank with a lot of
capital to deploy might accept applicants up to 35% default probability. A more
conservative institution might draw the line at 15%. The model does the scoring;
the business makes the decision.

Author: Loan Default Prediction Project
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import logging
import warnings

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str):
    """
    Load a saved model from disk.

    Parameters
    ----------
    model_path : path to a .pkl file saved by train.train_all_models()
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = joblib.load(path)
    logger.info(f"Model loaded from {path}")
    return model


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------

def assign_risk_tier(probability: float) -> str:
    """
    Map a default probability to a human-readable risk tier.

    These thresholds are illustrative starting points. In a real deployment,
    the credit risk team would calibrate them against historical loss data and
    the bank's target non-performing loan ratio.

      Low Risk    < 10% — strong candidates for standard approval
      Medium Risk 10-25% — approve with standard terms, possibly monitor
      High Risk   25-50% — requires manual underwriter review
      Very High Risk > 50% — strong case for decline
    """
    if probability < 0.10:
        return "Low Risk"
    elif probability < 0.25:
        return "Medium Risk"
    elif probability < 0.50:
        return "High Risk"
    else:
        return "Very High Risk"


def get_recommendation(probability: float, threshold: float) -> str:
    """
    Translate a probability into a business recommendation.

    Parameters
    ----------
    probability : predicted default probability (0 to 1)
    threshold   : the bank's chosen approval cutoff
    """
    if probability < threshold * 0.5:
        return "Auto Approve"
    elif probability < threshold:
        return "Approve with Monitoring"
    elif probability < threshold * 1.5:
        return "Refer to Underwriter"
    else:
        return "Decline"


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def predict_batch(
    model,
    X: pd.DataFrame,
    threshold: float = 0.30,
    include_sk_id: pd.Series = None,
) -> pd.DataFrame:
    """
    Score a batch of pre-processed loan applications.

    Parameters
    ----------
    model        : trained sklearn-compatible classifier with predict_proba()
    X            : preprocessed feature DataFrame (after feature_engineering.prepare_features)
    threshold    : default probability above which we flag an application (default: 0.30)
    include_sk_id: optional Series of application IDs to include in the output

    Returns
    -------
    pd.DataFrame with columns:
        SK_ID_CURR (if provided), default_probability, predicted_default,
        risk_tier, recommendation
    """
    if not hasattr(model, "predict_proba"):
        raise AttributeError("The model must support predict_proba() for probability output.")

    probabilities  = model.predict_proba(X)[:, 1]
    predictions    = (probabilities >= threshold).astype(int)
    risk_tiers     = [assign_risk_tier(p) for p in probabilities]
    recommendations = [get_recommendation(p, threshold) for p in probabilities]

    results = pd.DataFrame({
        "default_probability": probabilities.round(4),
        "predicted_default":   predictions,
        "risk_tier":           risk_tiers,
        "recommendation":      recommendations,
    })

    if include_sk_id is not None:
        results.insert(0, "SK_ID_CURR", include_sk_id.values)

    flagged = predictions.sum()
    logger.info(
        f"Scored {len(predictions)} applications. "
        f"{flagged} flagged ({flagged/len(predictions)*100:.1f}%) at threshold {threshold}."
    )
    return results


# ---------------------------------------------------------------------------
# Portfolio summary
# ---------------------------------------------------------------------------

def summarise_portfolio(results: pd.DataFrame) -> dict:
    """
    Produce a portfolio-level summary of a batch scoring run.

    This is what a credit risk manager would look at after running the overnight
    batch job — the headline numbers that tell them whether today's application
    pool looks typical or unusual.
    """
    total      = len(results)
    flagged    = int(results["predicted_default"].sum())
    avg_prob   = results["default_probability"].mean()
    tier_dist  = results["risk_tier"].value_counts().to_dict()
    action_dist = results["recommendation"].value_counts().to_dict()

    summary = {
        "total_applications":     total,
        "flagged_for_review":     flagged,
        "flag_rate":              f"{flagged / total * 100:.1f}%",
        "avg_default_probability": f"{avg_prob:.4f}",
        "risk_tier_distribution": tier_dist,
        "recommendation_breakdown": action_dist,
    }

    logger.info("Portfolio summary:")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    return summary


# ---------------------------------------------------------------------------
# Threshold sensitivity analysis
# ---------------------------------------------------------------------------

def threshold_sensitivity(
    model,
    X: pd.DataFrame,
    y_true: np.ndarray,
    thresholds: list = None,
) -> pd.DataFrame:
    """
    Show how key business metrics change as the approval threshold shifts.

    This table is extremely useful for the bank's credit committee. Rather than
    presenting a single operating point, we show the full trade-off between:
      - Flag rate: what proportion of applicants we decline or refer
      - Default capture rate (recall): how many true defaulters we catch
      - False alarm rate: how many good customers we unnecessarily flag

    Parameters
    ----------
    model      : trained classifier
    X          : feature DataFrame
    y_true     : true labels
    thresholds : list of probability cutoffs to evaluate (default: 0.05 to 0.70)
    """
    from sklearn.metrics import recall_score, precision_score, f1_score

    if thresholds is None:
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]

    probabilities = model.predict_proba(X)[:, 1]
    rows = []

    for t in thresholds:
        preds = (probabilities >= t).astype(int)
        rows.append({
            "Threshold":        t,
            "Flag Rate":        f"{preds.mean()*100:.1f}%",
            "Recall (Default)": round(recall_score(y_true, preds, zero_division=0),    3),
            "Precision (Default)": round(precision_score(y_true, preds, zero_division=0), 3),
            "F1 (Default)":     round(f1_score(y_true, preds, zero_division=0),        3),
        })

    return pd.DataFrame(rows)
