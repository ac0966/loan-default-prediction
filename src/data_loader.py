"""
data_loader.py
--------------
Handles loading and merging all five Home Credit datasets into a single
modelling-ready DataFrame.

The merge strategy: application_train.csv is the base table. Every other dataset
is aggregated at the SK_ID_CURR level (one row per loan application) and then
left-joined in. Left join is important here because not every applicant will have
records in every supplementary file, and we don't want to silently lose rows.

Author: Loan Default Prediction Project
"""

import pandas as pd
import numpy as np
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
# Individual loaders / aggregators
# ---------------------------------------------------------------------------

def load_application_data(data_dir: Path) -> pd.DataFrame:
    """
    Load the main application training table.

    This is the spine of the whole project. One row equals one loan application,
    and the TARGET column (1 = defaulted, 0 = repaid) is what we are predicting.
    """
    filepath = data_dir / "application_train.csv"
    logger.info(f"Loading application data from {filepath} ...")
    df = pd.read_csv(filepath)
    logger.info(f"  -> application_train shape: {df.shape}")
    return df


def aggregate_bureau(data_dir: Path) -> pd.DataFrame:
    """
    Aggregate bureau.csv to one row per SK_ID_CURR.

    Bureau records capture everything a client has ever borrowed from any institution
    that reports to the credit bureau. We are interested in:
      - How many loans they have had (volume of credit history)
      - How much of it is currently active vs closed
      - Whether any of it is overdue right now
      - Their total outstanding debt relative to total credit granted
    """
    logger.info("Aggregating bureau data ...")
    bureau = pd.read_csv(data_dir / "bureau.csv")

    agg = bureau.groupby("SK_ID_CURR").agg(
        bureau_loan_count        = ("SK_ID_BUREAU",            "count"),
        bureau_active_loans      = ("CREDIT_ACTIVE",           lambda x: (x == "Active").sum()),
        bureau_closed_loans      = ("CREDIT_ACTIVE",           lambda x: (x == "Closed").sum()),
        bureau_avg_days_credit   = ("DAYS_CREDIT",             "mean"),
        bureau_total_credit_sum  = ("AMT_CREDIT_SUM",          "sum"),
        bureau_avg_credit_sum    = ("AMT_CREDIT_SUM",          "mean"),
        bureau_total_debt        = ("AMT_CREDIT_SUM_DEBT",     "sum"),
        bureau_avg_debt          = ("AMT_CREDIT_SUM_DEBT",     "mean"),
        bureau_total_overdue     = ("AMT_CREDIT_SUM_OVERDUE",  "sum"),
        bureau_overdue_count     = ("AMT_CREDIT_SUM_OVERDUE",  lambda x: (x > 0).sum()),
        bureau_avg_days_enddate  = ("DAYS_CREDIT_ENDDATE",     "mean"),
        bureau_prolonged_count   = ("CNT_CREDIT_PROLONG",      "sum"),
    ).reset_index()

    # Debt-to-credit ratio: how loaded is the client on their existing credit?
    # Clipped at 1 because values above 1 are data anomalies (likely NaN propagation).
    agg["bureau_debt_credit_ratio"] = (
        agg["bureau_total_debt"] / (agg["bureau_total_credit_sum"] + 1e-6)
    ).clip(0, 1)

    # Active loan ratio: what share of all past credit is still open?
    agg["bureau_active_ratio"] = (
        agg["bureau_active_loans"] / (agg["bureau_loan_count"] + 1e-6)
    ).clip(0, 1)

    logger.info(f"  -> bureau aggregated shape: {agg.shape}")
    return agg


def aggregate_previous_applications(data_dir: Path) -> pd.DataFrame:
    """
    Aggregate previous_application.csv to one row per SK_ID_CURR.

    A client's history with Home Credit itself is very telling. Someone who has been
    refused multiple times, or who tends to cancel their own applications, is behaving
    differently from someone with a clean track record of approvals.
    """
    logger.info("Aggregating previous application data ...")
    prev = pd.read_csv(data_dir / "previous_application.csv")

    agg = prev.groupby("SK_ID_CURR").agg(
        prev_app_count          = ("SK_ID_PREV",             "count"),
        prev_approved_count     = ("NAME_CONTRACT_STATUS",   lambda x: (x == "Approved").sum()),
        prev_refused_count      = ("NAME_CONTRACT_STATUS",   lambda x: (x == "Refused").sum()),
        prev_cancelled_count    = ("NAME_CONTRACT_STATUS",   lambda x: (x == "Canceled").sum()),
        prev_avg_loan_amount    = ("AMT_APPLICATION",        "mean"),
        prev_avg_credit_amount  = ("AMT_CREDIT",             "mean"),
        prev_avg_down_payment   = ("AMT_DOWN_PAYMENT",       "mean"),
        prev_avg_days_decision  = ("DAYS_DECISION",          "mean"),
        prev_consumer_loans     = ("NAME_CONTRACT_TYPE",     lambda x: (x == "Consumer loans").sum()),
        prev_cash_loans         = ("NAME_CONTRACT_TYPE",     lambda x: (x == "Cash loans").sum()),
        prev_revolving_loans    = ("NAME_CONTRACT_TYPE",     lambda x: (x == "Revolving loans").sum()),
        prev_max_loan_amount    = ("AMT_APPLICATION",        "max"),
    ).reset_index()

    # What proportion of previous applications were approved?
    agg["prev_approval_rate"] = (
        agg["prev_approved_count"] / (agg["prev_app_count"] + 1e-6)
    ).clip(0, 1)

    # Did the lender consistently give less credit than was asked for?
    agg["prev_credit_application_ratio"] = (
        agg["prev_avg_credit_amount"] / (agg["prev_avg_loan_amount"] + 1e-6)
    ).clip(0, 5)

    logger.info(f"  -> previous applications aggregated shape: {agg.shape}")
    return agg


def aggregate_installments(data_dir: Path) -> pd.DataFrame:
    """
    Aggregate installments_payments.csv to one row per SK_ID_CURR.

    Payment history is arguably the most direct signal available. If a client has
    consistently paid late or paid less than the scheduled amount on previous loans,
    that behaviour almost always resurfaces on the next one.
    """
    logger.info("Aggregating installments data ...")
    inst = pd.read_csv(data_dir / "installments_payments.csv")

    # Payment delay in days: positive = paid late, negative = paid early.
    inst["payment_delay_days"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]

    # Payment ratio: how much of the scheduled amount was actually paid?
    inst["payment_ratio"] = (
        inst["AMT_PAYMENT"] / (inst["AMT_INSTALMENT"] + 1e-6)
    ).clip(0, 5)

    # Binary flag: 1 if less than the scheduled amount was paid.
    inst["was_underpaid"] = (inst["AMT_PAYMENT"] < inst["AMT_INSTALMENT"]).astype(int)

    agg = inst.groupby("SK_ID_CURR").agg(
        inst_total_payments      = ("NUM_INSTALMENT_NUMBER",  "count"),
        inst_avg_payment_delay   = ("payment_delay_days",     "mean"),
        inst_max_payment_delay   = ("payment_delay_days",     "max"),
        inst_late_payment_count  = ("payment_delay_days",     lambda x: (x > 0).sum()),
        inst_avg_payment_ratio   = ("payment_ratio",          "mean"),
        inst_min_payment_ratio   = ("payment_ratio",          "min"),
        inst_underpaid_count     = ("was_underpaid",          "sum"),
        inst_avg_instalment_amt  = ("AMT_INSTALMENT",         "mean"),
        inst_avg_paid_amt        = ("AMT_PAYMENT",            "mean"),
        inst_total_shortfall     = ("AMT_INSTALMENT",         lambda x: (
            (inst.loc[x.index, "AMT_INSTALMENT"] - inst.loc[x.index, "AMT_PAYMENT"])
            .clip(lower=0).sum()
        )),
    ).reset_index()

    # What share of all payments were made late?
    agg["inst_late_payment_rate"] = (
        agg["inst_late_payment_count"] / (agg["inst_total_payments"] + 1e-6)
    ).clip(0, 1)

    logger.info(f"  -> installments aggregated shape: {agg.shape}")
    return agg


def aggregate_credit_card(data_dir: Path) -> pd.DataFrame:
    """
    Aggregate credit_card_balance.csv to one row per SK_ID_CURR.

    Credit card behaviour reveals financial stress in ways that instalment loans don't.
    Someone who is maxed out every month, or who only ever pays the minimum, is in a
    very different financial position from someone who pays their balance in full.

    We also look at balance trends: a balance that is growing over the last few months
    relative to the historical average is a warning sign even if the current balance
    is not catastrophically high.
    """
    logger.info("Aggregating credit card data ...")
    cc = pd.read_csv(data_dir / "credit_card_balance.csv")

    # Credit utilization: what fraction of the limit is being used?
    cc["utilization_rate"] = (
        cc["AMT_BALANCE"] / (cc["AMT_CREDIT_LIMIT_ACTUAL"] + 1e-6)
    ).clip(0, 1)

    # Minimum payment coverage: how does the minimum required compare to actual drawings?
    cc["min_payment_coverage"] = (
        cc["AMT_INST_MIN_REGULARITY"] / (cc["AMT_DRAWINGS_CURRENT"] + 1e-6)
    ).clip(0, 10)

    agg = cc.groupby("SK_ID_CURR").agg(
        cc_months_on_record     = ("MONTHS_BALANCE",            "count"),
        cc_avg_balance          = ("AMT_BALANCE",               "mean"),
        cc_max_balance          = ("AMT_BALANCE",               "max"),
        cc_avg_credit_limit     = ("AMT_CREDIT_LIMIT_ACTUAL",   "mean"),
        cc_avg_utilization      = ("utilization_rate",          "mean"),
        cc_max_utilization      = ("utilization_rate",          "max"),
        cc_avg_drawings         = ("AMT_DRAWINGS_CURRENT",      "mean"),
        cc_total_drawings       = ("AMT_DRAWINGS_CURRENT",      "sum"),
        cc_avg_payment          = ("AMT_PAYMENT_CURRENT",       "mean"),
        cc_overdue_months_count = ("SK_DPD",                    lambda x: (x > 0).sum()),
        cc_avg_dpd              = ("SK_DPD",                    "mean"),
        cc_max_dpd              = ("SK_DPD",                    "max"),
        cc_avg_min_pmt_coverage = ("min_payment_coverage",      "mean"),
    ).reset_index()

    # Balance growth: compare the most recent 3 months to the overall average.
    # A ratio above 1 means the balance is growing — a financial stress indicator.
    cc_sorted  = cc.sort_values("MONTHS_BALANCE", ascending=False)
    cc_recent  = (
        cc_sorted
        .groupby("SK_ID_CURR")
        .head(3)
        .groupby("SK_ID_CURR")["AMT_BALANCE"]
        .mean()
        .reset_index()
        .rename(columns={"AMT_BALANCE": "cc_recent_3m_avg_balance"})
    )
    agg = agg.merge(cc_recent, on="SK_ID_CURR", how="left")
    agg["cc_balance_growth_ratio"] = (
        agg["cc_recent_3m_avg_balance"] / (agg["cc_avg_balance"] + 1e-6)
    ).clip(0, 5)

    # Overdue rate: what proportion of the months on record had any days past due?
    agg["cc_overdue_rate"] = (
        agg["cc_overdue_months_count"] / (agg["cc_months_on_record"] + 1e-6)
    ).clip(0, 1)

    logger.info(f"  -> credit card aggregated shape: {agg.shape}")
    return agg


# ---------------------------------------------------------------------------
# Master merge function
# ---------------------------------------------------------------------------

def load_and_merge_all(data_dir: str) -> pd.DataFrame:
    """
    Load all five datasets, aggregate the supplementary ones, and merge everything
    into a single DataFrame indexed by SK_ID_CURR.

    All supplementary tables are left-joined so we never lose application rows.
    Clients who have no bureau records, no previous applications, etc. will simply
    have NaN values for those feature groups — which we handle in feature_engineering.py.

    Parameters
    ----------
    data_dir : str
        Path to the folder containing all raw CSV files.

    Returns
    -------
    pd.DataFrame
        One row per loan application, with all engineered aggregation features attached.
    """
    data_path = Path(data_dir)

    df       = load_application_data(data_path)
    bureau   = aggregate_bureau(data_path)
    prev_app = aggregate_previous_applications(data_path)
    inst     = aggregate_installments(data_path)
    cc       = aggregate_credit_card(data_path)

    logger.info("Merging all datasets into single DataFrame ...")
    df = df.merge(bureau,   on="SK_ID_CURR", how="left")
    df = df.merge(prev_app, on="SK_ID_CURR", how="left")
    df = df.merge(inst,     on="SK_ID_CURR", how="left")
    df = df.merge(cc,       on="SK_ID_CURR", how="left")

    logger.info(f"Final merged dataset shape: {df.shape}")
    logger.info(f"Target distribution:\n{df['TARGET'].value_counts(normalize=True).round(4)}")
    return df
