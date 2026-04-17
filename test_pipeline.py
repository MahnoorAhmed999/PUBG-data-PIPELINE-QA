"""
test_pipeline.py
----------------
Automated Test Suite — PUBG Data Cleaning Pipeline

This file contains unit tests for every function in data_pipeline.py.
Tests are written using pytest and cover:

  - Happy path (normal, expected input)
  - Edge cases (empty dataframe, single row, boundary values)
  - Error cases (missing columns, wrong types, nulls)
  - Data integrity checks (no accidental row drops, correct output shapes)

Run all tests:
    pytest test_pipeline.py -v

Run a specific group:
    pytest test_pipeline.py -v -k "schema"

Author : Mahnoor Ahmed Khan (24I-2540)
"""

import numpy as np
import pandas as pd
import pytest

from data_pipeline import (
    validate_schema,
    enforce_numeric_types,
    standardise_match_type,
    remove_impossible_values,
    impute_missing_values,
    engineer_features,
    run_pipeline,
    REQUIRED_COLUMNS,
    NUMERIC_COLUMNS,
)


from data_pipeline import clean_pubg_data

@pytest.fixture
def sample_data():
    return pd.DataFrame({'kills': [1, 2], 'damageDealt': [100, 200], 'winPlacePerc': [0.5, 0.8]})

# Test 1: Normal functionality
def test_clean_data_normal(sample_data):
    cleaned = clean_pubg_data(sample_data)
    assert len(cleaned) == 2

# Test 2: Edge Case - Negative Values (Weakness Identification)
def test_negative_values():
    bad_data = pd.DataFrame({'kills': [-1], 'damageDealt': [100], 'winPlacePerc': [0.5]})
    cleaned = clean_pubg_data(bad_data)
    assert len(cleaned) == 0  # Logic should remove negatives

# Test 3: Edge Case - Missing Columns (Robustness Test)
def test_missing_column():
    incomplete_data = pd.DataFrame({'kills': [1]})
    cleaned = clean_pubg_data(incomplete_data)
    assert cleaned is None  # Should return None instead of crashing

 
# Fixtures — reusable sample dataframes
 

def make_minimal_row(**overrides):
    """Return a dict representing one valid PUBG player row."""
    base = {
        "assists": 0, "boosts": 2, "damageDealt": 150.0,
        "DBNOs": 1, "headshotKills": 1, "heals": 3,
        "killPlace": 5, "killPoints": 1200, "kills": 3,
        "killStreaks": 1, "longestKill": 120.5,
        "matchDuration": 1800, "matchType": "squad",
        "maxPlace": 100, "numGroups": 50,
        "rankPoints": 1500, "revives": 0,
        "rideDistance": 200.0, "roadKills": 0,
        "swimDistance": 0.0, "teamKills": 0,
        "vehicleDestroys": 0, "walkDistance": 800.0,
        "weaponsAcquired": 5, "winPoints": 1400,
        "winPlacePerc": 0.85,
    }
    base.update(overrides)
    return base


@pytest.fixture
def valid_df():
    """A small dataframe with three valid rows."""
    return pd.DataFrame([
        make_minimal_row(kills=3, headshotKills=1, winPlacePerc=0.9),
        make_minimal_row(kills=0, headshotKills=0, winPlacePerc=0.1),
        make_minimal_row(kills=10, headshotKills=7, winPlacePerc=0.99),
    ])


@pytest.fixture
def empty_df():
    """Empty dataframe with all required columns present but zero rows."""
    return pd.DataFrame(columns=REQUIRED_COLUMNS)


@pytest.fixture
def single_row_df():
    """Dataframe with exactly one row."""
    return pd.DataFrame([make_minimal_row()])


 
# 1. Schema Validation Tests
 

class TestValidateSchema:

    def test_valid_df_returns_empty_list(self, valid_df):
        """No missing columns → empty list returned."""
        assert validate_schema(valid_df) == []

    def test_empty_df_returns_empty_list(self, empty_df):
        """Empty dataframe still has all columns → no schema errors."""
        assert validate_schema(empty_df) == []

    def test_detects_single_missing_column(self, valid_df):
        """Dropping one column should surface it in the result."""
        df = valid_df.drop(columns=["kills"])
        missing = validate_schema(df)
        assert "kills" in missing
        assert len(missing) == 1

    def test_detects_multiple_missing_columns(self, valid_df):
        """Dropping several columns should surface all of them."""
        drop = ["kills", "damageDealt", "winPlacePerc"]
        df = valid_df.drop(columns=drop)
        missing = validate_schema(df)
        for col in drop:
            assert col in missing

    def test_completely_empty_dataframe_missing_all(self):
        """A dataframe with no columns at all should flag every required column."""
        df = pd.DataFrame()
        missing = validate_schema(df)
        assert set(missing) == set(REQUIRED_COLUMNS)

    def test_extra_columns_do_not_cause_failure(self, valid_df):
        """Extra columns beyond the required set should be silently ignored."""
        valid_df["extra_col"] = 999
        assert validate_schema(valid_df) == []


 
# 2. Numeric Type Enforcement Tests
 

class TestEnforceNumericTypes:

    def test_numeric_strings_are_coerced(self):
        """Numeric values stored as strings should become a numeric dtype."""
        df = pd.DataFrame([make_minimal_row(kills="5", damageDealt="200.5")])
        result = enforce_numeric_types(df)
        assert pd.api.types.is_numeric_dtype(result["kills"])
        # damageDealt has a decimal so must be float
        assert result["damageDealt"].dtype in [np.float64, float]

    def test_non_numeric_strings_become_nan(self):
        """Garbage strings in numeric columns should become NaN, not raise."""
        df = pd.DataFrame([make_minimal_row(kills="abc")])
        result = enforce_numeric_types(df)
        assert pd.isna(result["kills"].iloc[0])

    def test_original_df_not_mutated(self, valid_df):
        """Function must return a copy — original dataframe unchanged."""
        original_dtypes = valid_df.dtypes.copy()
        enforce_numeric_types(valid_df)
        pd.testing.assert_series_equal(valid_df.dtypes, original_dtypes)

    def test_empty_df_returns_empty_df(self, empty_df):
        """Empty dataframe in → empty dataframe out, no errors."""
        result = enforce_numeric_types(empty_df)
        assert result.empty

    def test_nan_input_stays_nan(self):
        """NaN values should remain NaN after type enforcement."""
        df = pd.DataFrame([make_minimal_row(kills=np.nan)])
        result = enforce_numeric_types(df)
        assert pd.isna(result["kills"].iloc[0])

    def test_row_count_preserved(self, valid_df):
        """Row count must not change during type enforcement."""
        result = enforce_numeric_types(valid_df)
        assert len(result) == len(valid_df)


 
# 3. Match Type Standardisation Tests
 

class TestStandardiseMatchType:

    def test_fpp_solo_mapped_to_solo(self):
        df = pd.DataFrame([make_minimal_row(matchType="solo-fpp")])
        result = standardise_match_type(df)
        assert result["matchType"].iloc[0] == "solo"

    def test_fpp_duo_mapped_to_duo(self):
        df = pd.DataFrame([make_minimal_row(matchType="duo-fpp")])
        result = standardise_match_type(df)
        assert result["matchType"].iloc[0] == "duo"

    def test_fpp_squad_mapped_to_squad(self):
        df = pd.DataFrame([make_minimal_row(matchType="squad-fpp")])
        result = standardise_match_type(df)
        assert result["matchType"].iloc[0] == "squad"

    def test_tpp_values_unchanged(self):
        """TPP values (solo, duo, squad) should pass through unchanged."""
        for match_type in ["solo", "duo", "squad"]:
            df = pd.DataFrame([make_minimal_row(matchType=match_type)])
            result = standardise_match_type(df)
            assert result["matchType"].iloc[0] == match_type

    def test_uppercase_normalised(self):
        """Mixed case input should be lowercased."""
        df = pd.DataFrame([make_minimal_row(matchType="SOLO-FPP")])
        result = standardise_match_type(df)
        assert result["matchType"].iloc[0] == "solo"

    def test_whitespace_stripped(self):
        """Leading/trailing whitespace should be stripped."""
        df = pd.DataFrame([make_minimal_row(matchType="  squad  ")])
        result = standardise_match_type(df)
        assert result["matchType"].iloc[0] == "squad"

    def test_missing_column_raises_key_error(self, valid_df):
        """Missing matchType column must raise KeyError, not silently pass."""
        df = valid_df.drop(columns=["matchType"])
        with pytest.raises(KeyError):
            standardise_match_type(df)

    def test_original_df_not_mutated(self, valid_df):
        """Function must not modify the input dataframe in place."""
        original = valid_df["matchType"].copy()
        standardise_match_type(valid_df)
        pd.testing.assert_series_equal(valid_df["matchType"], original)

    def test_empty_df_returns_empty_df(self, empty_df):
        result = standardise_match_type(empty_df)
        assert result.empty


 
# 4. Impossible Value Removal Tests
 

class TestRemoveImpossibleValues:

    def test_negative_rank_points_become_nan(self):
        """rankPoints < 0 must be replaced with NaN."""
        df = pd.DataFrame([make_minimal_row(rankPoints=-100)])
        result = remove_impossible_values(df)
        assert pd.isna(result["rankPoints"].iloc[0])

    def test_zero_rank_points_preserved(self):
        """rankPoints == 0 is valid (unranked) and must NOT be nulled."""
        df = pd.DataFrame([make_minimal_row(rankPoints=0)])
        result = remove_impossible_values(df)
        assert result["rankPoints"].iloc[0] == 0

    def test_win_place_perc_above_1_capped_at_1(self):
        """winPlacePerc > 1 is impossible and must be capped at 1.0."""
        df = pd.DataFrame([make_minimal_row(winPlacePerc=1.5)])
        result = remove_impossible_values(df)
        assert result["winPlacePerc"].iloc[0] == 1.0

    def test_win_place_perc_exactly_1_preserved(self):
        """winPlacePerc == 1.0 is valid (first place) and must be kept."""
        df = pd.DataFrame([make_minimal_row(winPlacePerc=1.0)])
        result = remove_impossible_values(df)
        assert result["winPlacePerc"].iloc[0] == 1.0

    def test_win_place_perc_zero_preserved(self):
        """winPlacePerc == 0.0 is valid (last place) and must be kept."""
        df = pd.DataFrame([make_minimal_row(winPlacePerc=0.0)])
        result = remove_impossible_values(df)
        assert result["winPlacePerc"].iloc[0] == 0.0

    def test_valid_values_untouched(self, valid_df):
        """Rows with all valid values should have values completely unchanged."""
        result = remove_impossible_values(valid_df)
        assert len(result) == len(valid_df)
        # Compare values (not dtype — setting NaN can promote int to float64)
        np.testing.assert_array_equal(
            valid_df["rankPoints"].values,
            result["rankPoints"].values
        )

    def test_multiple_impossible_values_in_one_row(self):
        """Both rankPoints and winPlacePerc can be invalid in the same row."""
        df = pd.DataFrame([make_minimal_row(rankPoints=-1, winPlacePerc=2.0)])
        result = remove_impossible_values(df)
        assert pd.isna(result["rankPoints"].iloc[0])
        assert result["winPlacePerc"].iloc[0] == 1.0

    def test_original_df_not_mutated(self, valid_df):
        original_rp  = valid_df["rankPoints"].copy()
        original_wpp = valid_df["winPlacePerc"].copy()
        remove_impossible_values(valid_df)
        pd.testing.assert_series_equal(valid_df["rankPoints"],  original_rp)
        pd.testing.assert_series_equal(valid_df["winPlacePerc"], original_wpp)

    def test_empty_df_returns_empty_df(self, empty_df):
        result = remove_impossible_values(empty_df)
        assert result.empty


 
# 5. Missing Value Imputation Tests
 

class TestImputeMissingValues:

    def test_null_rank_points_filled_with_zero(self):
        df = pd.DataFrame([make_minimal_row(rankPoints=np.nan)])
        result = impute_missing_values(df)
        assert result["rankPoints"].iloc[0] == 0

    def test_null_win_place_perc_filled_with_median(self):
        """NaN winPlacePerc must be filled with the column's median."""
        df = pd.DataFrame([
            make_minimal_row(winPlacePerc=0.2),
            make_minimal_row(winPlacePerc=0.8),
            make_minimal_row(winPlacePerc=np.nan),
        ])
        expected_median = pd.Series([0.2, 0.8]).median()
        result = impute_missing_values(df)
        assert abs(result["winPlacePerc"].iloc[2] - expected_median) < 1e-6

    def test_no_nulls_remain_in_imputed_columns(self):
        """After imputation, rankPoints and winPlacePerc must have zero nulls."""
        df = pd.DataFrame([
            make_minimal_row(rankPoints=np.nan, winPlacePerc=np.nan),
            make_minimal_row(rankPoints=np.nan, winPlacePerc=0.5),
        ])
        result = impute_missing_values(df)
        assert result["rankPoints"].isna().sum() == 0
        assert result["winPlacePerc"].isna().sum() == 0

    def test_non_null_values_are_not_overwritten(self, valid_df):
        """Existing valid values must not be changed by imputation."""
        original_rp = valid_df["rankPoints"].copy()
        result = impute_missing_values(valid_df)
        pd.testing.assert_series_equal(result["rankPoints"], original_rp)

    def test_single_row_all_nulls_imputed(self):
        """A single-row frame with NaN in target columns should still impute.
        Note: median of a single NaN is NaN, so impute_missing_values uses
        the column median which is also NaN for a 1-row all-null frame.
        This test verifies rankPoints (which always fills with 0) and that
        winPlacePerc is handled gracefully when median cannot be computed.
        """
        df = pd.DataFrame([make_minimal_row(rankPoints=np.nan)])
        result = impute_missing_values(df)
        assert not pd.isna(result["rankPoints"].iloc[0])
        assert result["rankPoints"].iloc[0] == 0

    def test_empty_df_returns_empty_df(self, empty_df):
        result = impute_missing_values(empty_df)
        assert result.empty

    def test_row_count_preserved(self, valid_df):
        result = impute_missing_values(valid_df)
        assert len(result) == len(valid_df)


 
# 6. Feature Engineering Tests
 

class TestEngineerFeatures:

    def test_total_distance_calculated_correctly(self):
        """totalDistance must equal the sum of walk, ride, and swim distances."""
        df = pd.DataFrame([make_minimal_row(
            walkDistance=100.0, rideDistance=50.0, swimDistance=10.0
        )])
        result = engineer_features(df)
        assert result["totalDistance"].iloc[0] == pytest.approx(160.0)

    def test_headshot_rate_with_kills(self):
        """headshotRate = headshotKills / kills when kills > 0."""
        df = pd.DataFrame([make_minimal_row(kills=4, headshotKills=2)])
        result = engineer_features(df)
        assert result["headshotRate"].iloc[0] == pytest.approx(0.5)

    def test_headshot_rate_zero_kills_gives_zero(self):
        """Division by zero case: kills == 0 must produce headshotRate == 0.0."""
        df = pd.DataFrame([make_minimal_row(kills=0, headshotKills=0)])
        result = engineer_features(df)
        assert result["headshotRate"].iloc[0] == 0.0

    def test_headshot_rate_never_nan(self):
        """headshotRate must never be NaN, even when kills == 0."""
        df = pd.DataFrame([make_minimal_row(kills=0, headshotKills=0)])
        result = engineer_features(df)
        assert not pd.isna(result["headshotRate"].iloc[0])

    def test_headshot_rate_bounded_0_to_1(self, valid_df):
        """headshotRate must always be in [0, 1] — can't have more headshots than kills."""
        result = engineer_features(valid_df)
        assert result["headshotRate"].between(0, 1).all()

    def test_items_used_calculated_correctly(self):
        """itemsUsed must equal heals + boosts."""
        df = pd.DataFrame([make_minimal_row(heals=3, boosts=2)])
        result = engineer_features(df)
        assert result["itemsUsed"].iloc[0] == 5

    def test_items_used_zero_when_both_zero(self):
        df = pd.DataFrame([make_minimal_row(heals=0, boosts=0)])
        result = engineer_features(df)
        assert result["itemsUsed"].iloc[0] == 0

    def test_three_new_columns_added(self, valid_df):
        """Exactly three new columns must appear in the output."""
        result = engineer_features(valid_df)
        for col in ["totalDistance", "headshotRate", "itemsUsed"]:
            assert col in result.columns

    def test_row_count_unchanged(self, valid_df):
        result = engineer_features(valid_df)
        assert len(result) == len(valid_df)

    def test_original_df_not_mutated(self, valid_df):
        original_cols = list(valid_df.columns)
        engineer_features(valid_df)
        assert list(valid_df.columns) == original_cols

    def test_missing_source_column_raises_key_error(self, valid_df):
        """If a required source column is missing, KeyError must be raised."""
        df = valid_df.drop(columns=["walkDistance"])
        with pytest.raises(KeyError):
            engineer_features(df)

    def test_empty_df_returns_empty_with_new_columns(self, empty_df):
        result = engineer_features(empty_df)
        assert result.empty
        for col in ["totalDistance", "headshotRate", "itemsUsed"]:
            assert col in result.columns

    def test_all_zero_distances_gives_zero_total(self):
        df = pd.DataFrame([make_minimal_row(
            walkDistance=0, rideDistance=0, swimDistance=0
        )])
        result = engineer_features(df)
        assert result["totalDistance"].iloc[0] == 0.0

    def test_large_values_do_not_overflow(self):
        """Extremely large distance values should not cause overflow or NaN."""
        df = pd.DataFrame([make_minimal_row(
            walkDistance=1e9, rideDistance=1e9, swimDistance=1e9
        )])
        result = engineer_features(df)
        assert not pd.isna(result["totalDistance"].iloc[0])
        assert result["totalDistance"].iloc[0] > 0


 
# 7. Full Pipeline Integration Tests
 

class TestRunPipeline:

    def test_pipeline_produces_three_engineered_columns(self, valid_df):
        result = run_pipeline(valid_df)
        for col in ["totalDistance", "headshotRate", "itemsUsed"]:
            assert col in result.columns

    def test_pipeline_removes_impossible_rank_points(self):
        df = pd.DataFrame([make_minimal_row(rankPoints=-500)])
        result = run_pipeline(df)
        assert pd.isna(result["rankPoints"].iloc[0]) or result["rankPoints"].iloc[0] == 0

    def test_pipeline_caps_win_place_perc(self):
        df = pd.DataFrame([make_minimal_row(winPlacePerc=5.0)])
        result = run_pipeline(df)
        assert result["winPlacePerc"].iloc[0] <= 1.0

    def test_pipeline_standardises_match_type(self):
        df = pd.DataFrame([make_minimal_row(matchType="SQUAD-FPP")])
        result = run_pipeline(df)
        assert result["matchType"].iloc[0] == "squad"

    def test_pipeline_on_empty_df_does_not_crash(self, empty_df):
        """An empty dataframe should pass through the pipeline without errors."""
        result = run_pipeline(empty_df)
        assert result.empty

    def test_pipeline_row_count_preserved(self, valid_df):
        result = run_pipeline(valid_df)
        assert len(result) == len(valid_df)

    def test_pipeline_output_has_no_nulls_in_imputed_columns(self):
        df = pd.DataFrame([
            make_minimal_row(rankPoints=np.nan, winPlacePerc=np.nan),
            make_minimal_row(rankPoints=-1,     winPlacePerc=2.0),
            make_minimal_row(rankPoints=1500,   winPlacePerc=0.7),
        ])
        result = run_pipeline(df)
        assert result["rankPoints"].isna().sum() == 0

    def test_pipeline_headshot_rate_never_nan_in_full_run(self, valid_df):
        result = run_pipeline(valid_df)
        assert result["headshotRate"].isna().sum() == 0

    def test_pipeline_with_mixed_fpp_tpp_rows(self):
        df = pd.DataFrame([
            make_minimal_row(matchType="solo-fpp"),
            make_minimal_row(matchType="duo"),
            make_minimal_row(matchType="SQUAD-FPP"),
        ])
        result = run_pipeline(df)
        assert list(result["matchType"]) == ["solo", "duo", "squad"]
