"""
data_pipeline.py
----------------
PUBG Data Cleaning & Feature Engineering Pipeline

This module contains all data transformation functions used in the
PUBG Player Behaviour Analysis project. Each function is independently
testable and has a clearly defined contract (inputs, outputs, side effects).

Author : Mahnoor Ahmed Khan (24I-2540)
"""

import numpy as np
import pandas as pd



# Section 1 — Data Loading & Structural Validation


REQUIRED_COLUMNS = [
    "assists", "boosts", "damageDealt", "DBNOs", "headshotKills", "heals",
    "killPlace", "killPoints", "kills", "killStreaks", "longestKill",
    "matchDuration", "matchType", "maxPlace", "numGroups", "rankPoints",
    "revives", "rideDistance", "roadKills", "swimDistance", "teamKills",
    "vehicleDestroys", "walkDistance", "weaponsAcquired", "winPoints",
    "winPlacePerc",
]

NUMERIC_COLUMNS = [c for c in REQUIRED_COLUMNS if c != "matchType"]

def clean_pubg_data(df):
    try:
        # Check if essential columns exist (System Evaluation)
        required_columns = ['kills', 'damageDealt', 'winPlacePerc']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing critical column: {col}")

        # Handle Negative Values (QA Logic)
        df = df[(df['kills'] >= 0) & (df['damageDealt'] >= 0)]
        
        # Handle Nulls
        df['winPlacePerc'] = df['winPlacePerc'].fillna(0)
        
        return df
    except Exception as e:
        print(f"Data Pipeline Error: {e}")
        return None

def validate_schema(df: pd.DataFrame) -> list[str]:
    """
    Check that all required columns are present in the dataframe.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    list[str]
        List of column names that are missing. Empty list means the schema
        is valid.
    """
    return [col for col in REQUIRED_COLUMNS if col not in df.columns]


 
# Section 2 — Type Enforcement
 

def enforce_numeric_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce all numeric columns to float, turning any non-parseable value
    into NaN rather than raising an exception.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Copy of df with numeric columns cast to float64.
    """
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


 
# Section 3 — Categorical Standardisation
 

MATCH_TYPE_MAP = {
    "solo-fpp":  "solo",
    "duo-fpp":   "duo",
    "squad-fpp": "squad",
}


def standardise_match_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise the matchType column:
      - strip whitespace
      - convert to lowercase
      - merge FPP variants with their TPP equivalents

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Copy of df with matchType standardised.

    Raises
    ------
    KeyError
        If matchType column is absent.
    """
    if "matchType" not in df.columns:
        raise KeyError("Column 'matchType' not found in dataframe.")

    df = df.copy()
    df["matchType"] = (
        df["matchType"]
        .str.lower()
        .str.strip()
        .replace(MATCH_TYPE_MAP)
    )
    return df


 
# Section 4 — Impossible Value Removal
 

def remove_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace logically impossible values with NaN:
      - rankPoints < 0  (cannot have a negative rank score)
      - winPlacePerc > 1  (it is a ratio bounded by [0, 1])

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Copy of df with impossible values nulled.
    """
    df = df.copy()
    if "rankPoints" in df.columns:
        df.loc[df["rankPoints"] < 0, "rankPoints"] = np.nan
    if "winPlacePerc" in df.columns:
        df.loc[df["winPlacePerc"] > 1, "winPlacePerc"] = 1.0
    return df


 
# Section 5 — Missing Value Imputation
 

def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values with domain-appropriate defaults:
      - rankPoints  → 0   (standard value for unranked/new players)
      - winPlacePerc → median  (preserves central tendency of placement)

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Copy of df with specified columns imputed.
    """
    df = df.copy()
    fill_values = {}

    if "rankPoints" in df.columns:
        fill_values["rankPoints"] = 0

    if "winPlacePerc" in df.columns:
        median_val = df["winPlacePerc"].median()
        fill_values["winPlacePerc"] = median_val

    df.fillna(fill_values, inplace=True)
    return df


 
# Section 6 — Feature Engineering
 

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create three derived features that capture player behaviour dimensions
    not directly available in the raw dataset:

      totalDistance  = walkDistance + rideDistance + swimDistance
          Represents total map traversal regardless of transport mode.

      headshotRate   = headshotKills / kills   (0 if kills == 0)
          Measures aiming precision; a high rate indicates skilled marksmanship.

      itemsUsed      = heals + boosts
          Captures survivability focus — players who consume items stay alive.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Copy of df with three new columns appended.

    Raises
    ------
    KeyError
        If any required source column is absent.
    """
    required = ["walkDistance", "rideDistance", "swimDistance",
                "kills", "headshotKills", "heals", "boosts"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Cannot engineer features — missing columns: {missing}")

    df = df.copy()
    df["totalDistance"] = (
        df["walkDistance"] + df["rideDistance"] + df["swimDistance"]
    )
    df["headshotRate"] = np.where(
        df["kills"] > 0,
        df["headshotKills"] / df["kills"],
        0.0,
    )
    df["itemsUsed"] = df["heals"] + df["boosts"]
    return df


 
# Section 7 — Full Pipeline
 

def run_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the complete cleaning and feature engineering pipeline in order:

      1. enforce_numeric_types
      2. standardise_match_type
      3. remove_impossible_values
      4. impute_missing_values
      5. engineer_features

    Parameters
    ----------
    df : pd.DataFrame  (raw PUBG data)

    Returns
    -------
    pd.DataFrame  (clean, analysis-ready)
    """
    df = enforce_numeric_types(df)
    df = standardise_match_type(df)
    df = remove_impossible_values(df)
    df = impute_missing_values(df)
    df = engineer_features(df)
    return df
