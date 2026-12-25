# tests/test_process.py
"""
Unit tests for src/data/process.py

We test the functions in isolation using synthetic dataframes.
No file I/O, no external services — these tests run anywhere in ~1 second.
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

# Make src importable when running from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data.process import handle_missing_values, remove_outliers, validate_output


# ── Fixtures ──────────────────────────────────────────────────────────────────
# A pytest fixture is a reusable piece of test setup. Instead of building
# a dataframe inside every test function, we define it once here and
# inject it by name as a function argument.

@pytest.fixture
def clean_df():
    """A minimal valid housing dataframe with no issues."""
    return pd.DataFrame({
        "price":      [300000, 400000, 500000, 350000, 450000],
        "sqft":       [1200,   1500,   1800,   1300,   1600],
        "bedrooms":   [2,      3,      4,      2,      3],
        "bathrooms":  [1.0,    2.0,    2.5,    1.5,    2.0],
        "location":   ["Urban","Suburb","Downtown","Rural","Urban"],
        "year_built": [1990,   2000,   2010,   1985,   2005],
        "condition":  ["Good", "Good", "Excellent", "Fair", "Good"],
    })


@pytest.fixture
def df_with_missing(clean_df):
    """The clean dataframe with some values set to NaN."""
    df = clean_df.copy()
    df.loc[0, "sqft"] = np.nan
    df.loc[2, "condition"] = np.nan
    return df


@pytest.fixture
def df_with_outliers(clean_df):
    """The clean dataframe with an extreme price outlier appended."""
    outlier = clean_df.iloc[[0]].copy()
    outlier["price"] = 999_000_000   # absurdly high
    return pd.concat([clean_df, outlier], ignore_index=True)


# ── Tests: handle_missing_values ─────────────────────────────────────────────

class TestHandleMissingValues:

    def test_no_missing_returns_unchanged(self, clean_df):
        """When there are no missing values, the dataframe is returned as-is."""
        result = handle_missing_values(clean_df)
        assert result.isnull().sum().sum() == 0
        assert result.shape == clean_df.shape

    def test_numeric_missing_filled_with_median(self, df_with_missing):
        """Missing numeric values must be filled (not dropped)."""
        result = handle_missing_values(df_with_missing)
        assert result["sqft"].isnull().sum() == 0

    def test_categorical_missing_filled_with_mode(self, df_with_missing):
        """Missing categorical values must be filled (not dropped)."""
        result = handle_missing_values(df_with_missing)
        assert result["condition"].isnull().sum() == 0

    def test_row_count_preserved(self, df_with_missing):
        """Imputation must never drop rows."""
        result = handle_missing_values(df_with_missing)
        assert len(result) == len(df_with_missing)


# ── Tests: remove_outliers ────────────────────────────────────────────────────

class TestRemoveOutliers:

    def test_extreme_outlier_removed(self, df_with_outliers):
        """A price of $999M should be removed by IQR method."""
        result = remove_outliers(df_with_outliers, target_col="price")
        assert result["price"].max() < 999_000_000

    def test_clean_data_unchanged(self, clean_df):
        """Data without outliers should come through with the same row count."""
        result = remove_outliers(clean_df, target_col="price")
        assert len(result) == len(clean_df)

    def test_output_is_not_empty(self, df_with_outliers):
        """Removing outliers must not empty the dataframe."""
        result = remove_outliers(df_with_outliers, target_col="price")
        assert len(result) > 0


# ── Tests: validate_output ────────────────────────────────────────────────────

class TestValidateOutput:

    def test_valid_df_passes(self, clean_df):
        """A clean dataframe should pass validation without raising."""
        validate_output(clean_df)   # should not raise

    def test_empty_df_raises(self):
        """An empty dataframe must fail validation."""
        with pytest.raises(AssertionError):
            validate_output(pd.DataFrame())

    def test_missing_price_column_raises(self, clean_df):
        """A dataframe without the target column must fail."""
        df_no_price = clean_df.drop(columns=["price"])
        with pytest.raises(AssertionError):
            validate_output(df_no_price)