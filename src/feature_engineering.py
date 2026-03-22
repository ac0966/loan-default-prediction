"""
feature_engineering.py
-----------------------
All feature creation, outlier handling, imputation, encoding, and scaling.

The philosophy here is to build features that a loan officer would intuitively
understand. Income-to-loan ratios, employment stability, payment history patterns
— these are concepts that make sense in the real world, which means they tend to
generalise better than purely mathematical transformations.

Author: Loan Default Prediction Project
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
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
# Feature creation
# ---------------------------------------------------------------------------

def create_application_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features directly from the application table columns.

    Every feature here has a clear business story. We are not multiplying columns
    together at random — each ratio captures something specific about whether a
    person can realistically afford this loan.
    """
    df = df.copy()

    # --- Loan affordability ratios ---
    # How much of the applicant's annual income does the total credit represent?
    # A ratio of 5+ means they are borrowing five years of income — that is a stretch.
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1e-6)

    # Monthly repayment as a fraction of monthly income.
    # Above 0.4 is typically considered the danger zone in retail lending.
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1e-6)

    # Implied loan term in months (total credit / monthly payment).
    # Longer terms reduce monthly burden but increase total interest paid.
    df["CREDIT_TERM_MONTHS"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1e-6)

    # Are they borrowing roughly the price of the goods, or significantly more/less?
    df["GOODS_PRICE_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + 1e-6)

    # --- Age and employment ---
    # DAYS_BIRTH and DAYS_EMPLOYED are stored as negative numbers (days before application).
    df["AGE_YEARS"]      = (-df["DAYS_BIRTH"]) / 365.0
    df["YEARS_EMPLOYED"] = (-df["DAYS_EMPLOYED"].replace(365243, np.nan)) / 365.0

    # How much of their working life have they spent in their current job?
    # Someone who has been with the same employer for 60% of their career is
    # much more stable than someone who just started last month.
    df["EMPLOYMENT_AGE_RATIO"] = df["YEARS_EMPLOYED"] / (df["AGE_YEARS"] + 1e-6)

    # Days since registered at their current address.
    df["YEARS_AT_REGISTRATION"] = (-df["DAYS_REGISTRATION"]) / 365.0

    # Days since the ID document was changed — frequent changes can be a flag.
    df["YEARS_ID_PUBLISH"] = (-df["DAYS_ID_PUBLISH"]) / 365.0

    # --- Household financial pressure ---
    # More dependants on the same income = tighter budget.
    df["INCOME_PER_FAMILY_MEMBER"] = (
        df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"].replace(0, 1)
    )

    # Children as a fraction of total family members.
    df["CHILDREN_FAMILY_RATIO"] = (
        df["CNT_CHILDREN"] / df["CNT_FAM_MEMBERS"].replace(0, 1)
    ).clip(0, 1)

    # --- Asset ownership ---
    # A simple score: 0, 1, or 2 based on car and property ownership.
    # Collateral matters. Someone who owns assets is a fundamentally different risk.
    df["ASSET_OWNERSHIP_SCORE"] = (
        (df["FLAG_OWN_CAR"]    == "Y").astype(int) +
        (df["FLAG_OWN_REALTY"] == "Y").astype(int)
    )

    # --- Document submission ---
    # How many of the optional supporting documents did the applicant provide?
    # Clients who submit more documents tend to be more serious and transparent.
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    if doc_cols:
        df["DOCS_SUBMITTED_COUNT"] = df[doc_cols].sum(axis=1)

    # --- External credit scores ---
    # EXT_SOURCE_1/2/3 are third-party credit scores already in the data.
    # We create summary statistics across all three because each covers a different
    # aspect of creditworthiness.
    ext_cols = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
    if ext_cols:
        df["EXT_SOURCE_MEAN"]    = df[ext_cols].mean(axis=1)
        df["EXT_SOURCE_MIN"]     = df[ext_cols].min(axis=1)
        df["EXT_SOURCE_STD"]     = df[ext_cols].std(axis=1).fillna(0)
        # Product of all three — a multiplicative penalty for any low score.
        df["EXT_SOURCE_PRODUCT"] = (
            df["EXT_SOURCE_1"].fillna(0.5) *
            df["EXT_SOURCE_2"].fillna(0.5) *
            df["EXT_SOURCE_3"].fillna(0.5)
        )

    # --- Contact completeness ---
    # Clients who provide more contact information are easier to reach if there is a problem.
    phone_cols = ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
                  "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]
    existing_phone_cols = [c for c in phone_cols if c in df.columns]
    if existing_phone_cols:
        df["CONTACT_COMPLETENESS"] = (
            df[existing_phone_cols].sum(axis=1) / len(existing_phone_cols)
        )

    # --- Enquiry recency ---
    # How many credit enquiries were made in the recent past?
    # A spike in enquiries suggests someone is urgently seeking credit from multiple sources.
    enquiry_cols = {
        "AMT_REQ_CREDIT_BUREAU_HOUR":  "req_last_hour",
        "AMT_REQ_CREDIT_BUREAU_DAY":   "req_last_day",
        "AMT_REQ_CREDIT_BUREAU_WEEK":  "req_last_week",
        "AMT_REQ_CREDIT_BUREAU_MON":   "req_last_month",
        "AMT_REQ_CREDIT_BUREAU_QRT":   "req_last_quarter",
        "AMT_REQ_CREDIT_BUREAU_YEAR":  "req_last_year",
    }
    existing_enq = [c for c in enquiry_cols if c in df.columns]
    if existing_enq:
        df["TOTAL_RECENT_ENQUIRIES"] = df[existing_enq].sum(axis=1)

    logger.info(f"Application features created. Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Outlier handling
# ---------------------------------------------------------------------------

def cap_outliers(df: pd.DataFrame,
                 cols: list,
                 lower_pct: float = 0.01,
                 upper_pct: float = 0.99) -> pd.DataFrame:
    """
    Winsorise (cap) extreme values at the given percentile boundaries.

    We are not removing outlier rows — just preventing a single extreme data point
    from distorting the model. A client reporting an annual income of 100 million
    would otherwise dominate every income-based feature.
    """
    df = df.copy()
    for col in cols:
        if col in df.columns and df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            lo = df[col].quantile(lower_pct)
            hi = df[col].quantile(upper_pct)
            df[col] = df[col].clip(lo, hi)
    return df


# ---------------------------------------------------------------------------
# Missing value imputation
# ---------------------------------------------------------------------------

def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values with sensible defaults.

    Strategy: median for numeric columns (robust to outliers), most frequent
    value for categorical columns (avoids introducing a new category).

    We deliberately keep this simple. Fancier methods like KNN or iterative
    imputation would take much longer and rarely improve final model performance
    by more than 1-2% on a dataset this size.
    """
    df = df.copy()

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if num_cols:
        num_imputer = SimpleImputer(strategy="median")
        df[num_cols] = num_imputer.fit_transform(df[num_cols])

    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    remaining = df.isnull().sum().sum()
    logger.info(f"Imputation done. Remaining nulls: {remaining}")
    return df


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode all categorical columns into numeric form.

    Binary columns (exactly 2 unique values) get 0/1 label encoding.
    Low-cardinality columns (3-10 unique values) get one-hot encoded.
    High-cardinality columns (11+ unique values) get integer label encoded
    since one-hot encoding them would add hundreds of nearly useless columns.
    """
    df = df.copy()

    object_cols = df.select_dtypes("object").columns.tolist()

    for col in object_cols:
        n_unique = df[col].nunique(dropna=False)

        if n_unique <= 2:
            # Binary: simple 0/1 mapping
            df[col] = df[col].fillna("Unknown")
            df[col] = (df[col] == df[col].dropna().unique()[0]).astype(int)

        elif n_unique <= 10:
            # Low cardinality: one-hot encode
            dummies = pd.get_dummies(df[col].fillna("Unknown"),
                                     prefix=col, drop_first=True, dtype=int)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)

        else:
            # High cardinality: integer label encode
            df[col] = df[col].fillna("Unknown").astype("category").cat.codes

    logger.info(f"Encoding done. Shape after encoding: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def prepare_features(
    df: pd.DataFrame,
    target_col: str = "TARGET",
    scale_for_linear: bool = False,
) -> tuple:
    """
    Run the full feature preparation pipeline from a merged DataFrame.

    Steps:
      1. Separate the target variable.
      2. Create engineered application features.
      3. Cap outliers on continuous columns.
      4. Impute missing values.
      5. Encode categorical columns.
      6. Optionally scale features for Logistic Regression.

    Parameters
    ----------
    df              : merged DataFrame from data_loader.load_and_merge_all()
    target_col      : name of the target column (default 'TARGET')
    scale_for_linear: if True, returns an additional scaled X for Logistic Regression

    Returns
    -------
    X        : feature DataFrame (unscaled, for tree models)
    y        : target array
    X_scaled : scaled feature DataFrame (only returned if scale_for_linear=True)
    scaler   : fitted StandardScaler (only returned if scale_for_linear=True)
    """
    logger.info("Starting feature preparation pipeline ...")

    # Pull out the target and drop the ID
    y  = df[target_col].values
    df = df.drop(columns=[c for c in ["SK_ID_CURR", target_col] if c in df.columns])

    # Step 1: Create new application-level features
    df = create_application_features(df)

    # Step 2: Cap outliers on continuous numerical columns only
    #         (skip binary flag columns with nunique == 2)
    num_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
    cont_cols = [c for c in num_cols if df[c].nunique() > 10]
    df        = cap_outliers(df, cont_cols)

    # Step 3: Impute missing values
    df = impute_missing_values(df)

    # Step 4: Encode categoricals
    df = encode_categoricals(df)

    # Step 5: Clean column names so LightGBM does not reject them.
    # One-hot encoding can produce names like "ORGANIZATION_TYPE_Business Entity (Type 1)"
    # which contain characters that break LightGBM's internal JSON parser.
    # We replace every problematic character with an underscore.
    import re
    df.columns = [
        re.sub(r'[^A-Za-z0-9_]', '_', col) for col in df.columns
    ]
    # Collapse any sequence of multiple underscores down to one (keeps names readable)
    df.columns = [
        re.sub(r'_+', '_', col).strip('_') for col in df.columns
    ]

    X = df
    logger.info(f"Feature preparation complete. X shape: {X.shape}")

    if scale_for_linear:
        scaler   = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index,
        )
        logger.info("Scaling applied for linear model.")
        return X, y, X_scaled, scaler

    return X, y
