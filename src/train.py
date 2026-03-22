"""
train.py
--------
Model training, hyperparameter tuning, and cross-validation.

We compare four algorithms, each chosen for a specific reason:

  Logistic Regression
      The essential baseline. Fully interpretable — you can read the coefficients
      and give a precise, auditable explanation for any decision. Required by many
      financial regulators. Works well when the relationship between features and
      default risk is roughly linear, which is partially true for our ratio features.

  Random Forest
      Handles non-linearity naturally, doesn't need scaling, and is tolerant of
      noisy or correlated features. Because it averages over many trees, it rarely
      overfits catastrophically — important when working with real-world messy data.

  XGBoost
      Gradient boosting builds trees sequentially; each tree corrects the mistakes
      of the previous one. This makes it particularly good at capturing subtle
      interactions between features. It has dominated tabular ML competitions for
      a decade for good reason.

  LightGBM
      Does what XGBoost does, but uses leaf-wise rather than level-wise tree growth.
      This makes it faster on large datasets and often gives marginally better accuracy.
      It is especially good at learning from rare but informative patterns — exactly
      what matters when only 8% of the dataset represents the minority class.

Author: Loan Default Prediction Project
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb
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
# Class imbalance handling
# ---------------------------------------------------------------------------

def apply_smote(X: pd.DataFrame, y: np.ndarray, random_state: int = 42) -> tuple:
    """
    Balance the training data using SMOTE (Synthetic Minority Oversampling Technique).

    In raw form the dataset has roughly 92% non-defaulters and 8% defaulters.
    If we trained directly on this, the model would quickly learn that always predicting
    'no default' gives 92% accuracy — which is completely useless for the bank.

    SMOTE creates artificial minority-class examples by interpolating between real
    minority examples in feature space. This is better than simply duplicating existing
    defaulters because it introduces genuine variation, which helps the model generalise.

    Important: SMOTE should only ever be applied to the training set, never the test set.
    The test set must reflect the real-world distribution.
    """
    logger.info(f"Class counts before SMOTE -> 0: {(y==0).sum()}, 1: {(y==1).sum()}")
    sm = SMOTE(random_state=random_state, k_neighbors=5)
    X_res, y_res = sm.fit_resample(X, y)
    logger.info(f"Class counts after SMOTE  -> 0: {(y_res==0).sum()}, 1: {(y_res==1).sum()}")
    return X_res, y_res


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

def get_model_configs() -> dict:
    """
    Define each model and its hyperparameter search space.

    The search spaces were chosen based on practical experience:
    - Logistic Regression: C controls regularisation strength; smaller values mean
      more regularisation, which is usually helpful with many correlated features.
    - Random Forest: tree depth and leaf size control overfitting. More trees help
      up to a point, after which the improvement is marginal.
    - XGBoost/LightGBM: learning rate and n_estimators are inversely related — lower
      learning rate needs more trees. subsample and colsample_bytree add stochasticity
      that acts as a regulariser.
    """
    configs = {
        "Logistic Regression": {
            "model": LogisticRegression(
                max_iter=1500,
                random_state=42,
                class_weight="balanced",
            ),
            "params": {
                "C":       [0.001, 0.01, 0.1, 1.0, 5.0, 10.0],
                "solver":  ["lbfgs", "saga"],
                "penalty": ["l2"],
            },
            "needs_scaling": True,
        },
        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=42,
                n_jobs=-1,
                class_weight="balanced",
            ),
            "params": {
                "n_estimators":    [100, 200, 300, 500],
                "max_depth":       [5, 8, 12, 16, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf":  [1, 2, 4],
                "max_features":    ["sqrt", "log2"],
            },
            "needs_scaling": False,
        },
        "XGBoost": {
            "model": xgb.XGBClassifier(
                random_state=42,
                n_jobs=-1,
                eval_metric="auc",
                verbosity=0,
                use_label_encoder=False,
            ),
            "params": {
                "n_estimators":    [100, 200, 300, 400],
                "max_depth":       [3, 4, 5, 6, 7],
                "learning_rate":   [0.01, 0.05, 0.1, 0.15, 0.2],
                "subsample":       [0.6, 0.7, 0.8, 0.9],
                "colsample_bytree":[0.6, 0.7, 0.8, 0.9],
                "reg_alpha":       [0, 0.05, 0.1, 0.5],
                "reg_lambda":      [0.5, 1.0, 1.5, 2.0],
                "scale_pos_weight":[1, 5, 10, 12],
            },
            "needs_scaling": False,
        },
        "LightGBM": {
            "model": lgb.LGBMClassifier(
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            "params": {
                "n_estimators":    [100, 200, 300, 400],
                "max_depth":       [3, 5, 7, 10, -1],
                "learning_rate":   [0.01, 0.05, 0.1, 0.15],
                "num_leaves":      [20, 31, 50, 80, 100],
                "min_child_samples":[10, 20, 30, 50],
                "subsample":       [0.6, 0.7, 0.8, 0.9],
                "colsample_bytree":[0.6, 0.7, 0.8, 0.9],
                "class_weight":    ["balanced", None],
                "reg_alpha":       [0, 0.1, 0.3, 0.5],
                "reg_lambda":      [0, 0.5, 1.0, 2.0],
            },
            "needs_scaling": False,
        },
    }
    return configs


# ---------------------------------------------------------------------------
# Single model training
# ---------------------------------------------------------------------------

def train_single_model(
    X: pd.DataFrame,
    y: np.ndarray,
    model_name: str,
    config: dict,
    n_splits: int = 5,
    n_iter: int = 25,
    random_state: int = 42,
) -> tuple:
    """
    Train one model using RandomizedSearchCV with stratified k-fold cross-validation.

    Why RandomizedSearchCV instead of GridSearchCV?
    Grid search evaluates every possible combination, which becomes computationally
    prohibitive for models like XGBoost with 8+ hyperparameters. Randomly sampling
    25 combinations gets you 90% of the way to the optimal parameters in a fraction
    of the time. The marginal improvement from trying all 10,000+ combinations rarely
    justifies the compute cost.

    Why stratified k-fold?
    With imbalanced classes, random splitting risks creating a fold that is almost
    entirely non-defaulters. Stratified splitting preserves the class ratio in every
    fold, giving a more reliable estimate of out-of-sample performance.
    """
    logger.info(f"Training {model_name} (n_iter={n_iter}, cv={n_splits}) ...")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        estimator         = config["model"],
        param_distributions = config["params"],
        n_iter            = n_iter,
        scoring           = "roc_auc",
        cv                = cv,
        n_jobs            = -1,
        random_state      = random_state,
        verbose           = 0,
        refit             = True,
    )

    search.fit(X, y)

    logger.info(f"  {model_name}  |  Best CV ROC-AUC: {search.best_score_:.4f}")
    logger.info(f"  Best params: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.best_score_


# ---------------------------------------------------------------------------
# Train all models
# ---------------------------------------------------------------------------

def train_all_models(
    X: pd.DataFrame,
    y: np.ndarray,
    X_scaled: pd.DataFrame = None,
    models_dir: str = "models",
    use_smote: bool = True,
    n_iter: int = 25,
    random_state: int = 42,
) -> dict:
    """
    Train all four models, save them to disk, and return a results dictionary.

    Parameters
    ----------
    X          : feature DataFrame (unscaled, for tree models)
    y          : target array
    X_scaled   : scaled feature DataFrame for Logistic Regression (optional)
    models_dir : directory to save trained model files
    use_smote  : whether to apply SMOTE before training
    n_iter     : number of RandomizedSearchCV iterations per model
    random_state : reproducibility seed

    Returns
    -------
    dict with model names as keys, each containing:
        'model'        : fitted estimator
        'best_params'  : best hyperparameters found
        'cv_roc_auc'   : best cross-validation ROC-AUC score
        'needs_scaling': whether this model used scaled features
    """
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    # Apply SMOTE to the training data
    if use_smote:
        X_bal, y_bal = apply_smote(X, y, random_state)
        if X_scaled is not None:
            X_scaled_bal, _ = apply_smote(X_scaled, y, random_state)
    else:
        X_bal, y_bal         = X, y
        X_scaled_bal         = X_scaled

    configs = get_model_configs()
    results = {}

    for model_name, config in configs.items():
        # Logistic Regression gets the scaled version of the data
        X_train = X_scaled_bal if (config["needs_scaling"] and X_scaled is not None) else X_bal

        best_model, best_params, cv_score = train_single_model(
            X_train, y_bal, model_name, config,
            n_iter=n_iter, random_state=random_state,
        )

        results[model_name] = {
            "model":         best_model,
            "best_params":   best_params,
            "cv_roc_auc":    cv_score,
            "needs_scaling": config["needs_scaling"],
        }

        # Persist the trained model so it can be loaded for inference later
        safe_name  = model_name.lower().replace(" ", "_")
        model_file = models_path / f"{safe_name}.pkl"
        joblib.dump(best_model, model_file)
        logger.info(f"  Saved to {model_file}")

    logger.info("All models trained and saved.")
    return results
