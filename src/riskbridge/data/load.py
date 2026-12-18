"""Load and clean the SBA 7(a) public loan file.

The raw file is a quarterly FOIA extract. This module keeps only the columns
needed for application-time credit risk, removes borrower identity, and maps
the raw codes to stable, documented categories.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from riskbridge.config import Config

RAW_COLUMNS = [
    "ApprovalDate",
    "ApprovalFY",
    "GrossApproval",
    "SBAGuaranteedApproval",
    "InitialInterestRate",
    "TermInMonths",
    "NaicsCode",
    "BusinessType",
    "BusinessAge",
    "LoanStatus",
    "GrossChargeOffAmount",
    "RevolverStatus",
    "JobsSupported",
    "CollateralInd",
    "ProcessingMethod",
    "BorrState",
    "FranchiseCode",
    "FixedorVariableInterestInd",
]

NUMERIC_FEATURES = [
    "log_amount",
    "term_months",
    "initial_rate",
    "guarantee_ratio",
    "jobs_per_100k",
    "fixed_rate",
    "collateral",
    "revolver",
    "franchise",
]

CATEGORICAL_FEATURES = [
    "business_age",
    "business_type",
    "processing_method",
    "sector",
    "region",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PII_COLUMNS = {
    "BorrName",
    "BorrStreet",
    "BorrCity",
    "BorrZip",
    "BankName",
    "BankStreet",
    "BankCity",
    "BankZip",
    "LocationID",
    "BankFDICNumber",
    "BankNCUANumber",
}

STATE_REGION = {
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"),
    **dict.fromkeys(
        ["DE", "FL", "GA", "MD", "NC", "SC", "VA", "DC", "WV", "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
        "South",
    ),
    **dict.fromkeys(
        ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"],
        "West",
    ),
    **dict.fromkeys(["PR", "VI", "GU", "AS", "MP"], "Territories"),
}

SECTOR_NAMES = {
    "11": "Agriculture",
    "21": "Mining",
    "22": "Utilities",
    "23": "Construction",
    "31": "Manufacturing",
    "32": "Manufacturing",
    "33": "Manufacturing",
    "42": "Wholesale trade",
    "44": "Retail trade",
    "45": "Retail trade",
    "48": "Transportation",
    "49": "Warehousing",
    "51": "Information",
    "52": "Finance and insurance",
    "53": "Real estate",
    "54": "Professional services",
    "55": "Management",
    "56": "Administrative services",
    "61": "Education",
    "62": "Health care",
    "71": "Arts and recreation",
    "72": "Accommodation and food",
    "81": "Other services",
    "92": "Public administration",
}

KNOWN_PROCESSING = {
    "SBA Express Program",
    "Preferred Lenders Program",
    "7a General",
    "Small Loan Advantage Initiative",
    "Patriot Express Loans",
    "Community Express",
    "Community Advantage Initiative",
    "Rural Loan Initiative",
}

AGE_MAP = {
    "Startup, Loan Funds will Open Business": "Startup",
    "New, Less than 1 Year old": "Startup",
    "New Business or 2 years or less": "Startup",
    "Less than 3 years old but at least 2": "2-3 years",
    "Less than 4 years old but at least 3": "3-4 years",
    "Less than 5 years old but at least 4": "4-5 years",
    "Existing, 5 or more years": "5+ years",
    "Existing or more than 2 years old": "2+ years (unspecified)",
    "Change of Ownership": "Change of ownership",
    "Unanswered": "Unknown",
}

TYPE_MAP = {
    "CORPORATION": "Corporation",
    "INDIVIDUAL": "Individual",
    "PARTNERSHIP": "Partnership",
}

BUSINESS_AGE_ORDER = [
    "Startup",
    "2-3 years",
    "3-4 years",
    "4-5 years",
    "5+ years",
    "2+ years (unspecified)",
    "Change of ownership",
    "Unknown",
]


def _sector(naics: pd.Series) -> pd.Series:
    code = naics.astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(6)
    prefix = code.str[:2]
    return prefix.map(SECTOR_NAMES).fillna("Other").astype("string")


def clean_loans(raw: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Clean a raw SBA extract into an application-time modelling panel."""
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"raw file is missing required columns: {missing}")
    if PII_COLUMNS & set(raw.columns):
        raw = raw.drop(columns=sorted(PII_COLUMNS & set(raw.columns)))

    frame = raw[RAW_COLUMNS].copy()
    frame["status"] = (
        frame["LoanStatus"].astype("string").str.replace(" ", "", regex=False).str.upper()
    )
    frame = frame[frame["status"].isin(["PIF", "CHGOFF"])].copy()
    frame["target"] = (frame["status"] == "CHGOFF").astype("int8")

    for column in ["GrossApproval", "SBAGuaranteedApproval", "InitialInterestRate", "TermInMonths", "JobsSupported"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["ApprovalFY"] = pd.to_numeric(frame["ApprovalFY"], errors="coerce").astype("Int64")
    frame["ApprovalDate"] = pd.to_datetime(frame["ApprovalDate"], errors="coerce")

    data = config.data
    frame = frame[
        frame["GrossApproval"].between(data.min_amount, data.max_amount)
        & frame["TermInMonths"].between(data.min_term_months, data.max_term_months)
        & frame["InitialInterestRate"].between(0.0, data.max_rate)
        & frame["ApprovalFY"].between(data.train_fy[0], data.test_fy[1])
        & frame["ApprovalDate"].notna()
    ].copy()

    frame["split"] = "unused"
    frame.loc[frame["ApprovalFY"].between(*data.train_fy), "split"] = "train"
    frame.loc[frame["ApprovalFY"].between(*data.validation_fy), "split"] = "validation"
    frame.loc[frame["ApprovalFY"].between(*data.test_fy), "split"] = "test"
    frame = frame[frame["split"] != "unused"].copy()

    frame = frame.sort_values(
        ["ApprovalDate", "GrossApproval", "TermInMonths", "BorrState"], kind="mergesort"
    ).reset_index(drop=True)
    frame["loan_id"] = [f"RB-{index:07d}" for index in range(len(frame))]

    frame["approval_year"] = frame["ApprovalFY"].astype("int16")
    frame["gross_approval"] = frame["GrossApproval"].astype("float64")
    frame["term_months"] = frame["TermInMonths"].astype("float64")
    frame["initial_rate"] = frame["InitialInterestRate"].astype("float64")
    frame["guarantee_ratio"] = (
        frame["SBAGuaranteedApproval"] / frame["GrossApproval"]
    ).clip(0.0, 1.0)
    frame["log_amount"] = np.log1p(frame["gross_approval"])
    frame["jobs_per_100k"] = (
        frame["JobsSupported"].fillna(0.0) / (frame["gross_approval"] / 100_000.0)
    ).clip(0.0, 100.0)
    frame["fixed_rate"] = (frame["FixedorVariableInterestInd"] == "F").astype("int8")
    frame["collateral"] = (frame["CollateralInd"] == "Y").astype("int8")
    frame["revolver"] = (frame["RevolverStatus"] == "Y").astype("int8")
    frame["franchise"] = frame["FranchiseCode"].notna().astype("int8")

    frame["business_age"] = (
        frame["BusinessAge"].map(AGE_MAP).fillna("Unknown").astype("string")
    )
    frame["business_type"] = (
        frame["BusinessType"].map(TYPE_MAP).fillna("Unknown").astype("string")
    )
    frame["processing_method"] = (
        frame["ProcessingMethod"]
        .where(frame["ProcessingMethod"].isin(KNOWN_PROCESSING), "Other")
        .fillna("Other")
        .astype("string")
    )
    frame["sector"] = _sector(frame["NaicsCode"])
    frame["region"] = frame["BorrState"].map(STATE_REGION).fillna("Other").astype("string")

    frame["lgd_observed"] = np.where(
        frame["target"] == 1,
        (frame["GrossChargeOffAmount"] / frame["GrossApproval"]).clip(0.0, 1.5),
        np.nan,
    )

    keep = [
        "loan_id",
        "approval_year",
        "split",
        "target",
        "gross_approval",
        "term_months",
        "initial_rate",
        "guarantee_ratio",
        "log_amount",
        "jobs_per_100k",
        "fixed_rate",
        "collateral",
        "revolver",
        "franchise",
        "business_age",
        "business_type",
        "processing_method",
        "sector",
        "region",
        "lgd_observed",
    ]
    panel = frame[keep].copy()
    for column in CATEGORICAL_FEATURES:
        panel[column] = panel[column].astype("category")
    return panel


def build_panel(config: Config, force: bool = False) -> pd.DataFrame:
    """Build the cleaned panel and cache it as parquet."""
    if config.processed_data_path.exists() and not force:
        return pd.read_parquet(config.processed_data_path)
    if not config.raw_data_path.exists():
        raise FileNotFoundError(
            f"raw file not found: {config.raw_data_path}. "
            "Download the SBA 7(a) FOIA CSV first; see data/README.md."
        )
    raw = pd.read_csv(config.raw_data_path, usecols=RAW_COLUMNS, low_memory=False)
    panel = clean_loans(raw, config)
    config.processed_data_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(config.processed_data_path, index=False)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the cleaned SBA loan panel.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = Config.load(args.config)
    config.ensure_directories()
    panel = build_panel(config, force=args.force)
    print(f"rows: {len(panel):,}")
    print(panel.groupby("split", observed=True)["target"].agg(["size", "mean"]).to_string())
    print(f"Wrote {config.processed_data_path}")


if __name__ == "__main__":
    main()
