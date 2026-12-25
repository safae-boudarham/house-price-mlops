# tests/test_features.py
"""
Unit tests for src/features/build_features.py

We test feature creation and preprocessor construction in isolation.
The preprocessor is fitted on synthetic data — no real dataset needed.
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.features.build_features import create_features, build_preprocessor


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "price":      [300000, 400000, 500000],
        "sqft":       [1200,   1500,   1800],
        "bedrooms":   [2,      3,      4],
        "bathrooms":  [1.0,    2.0,    2.5],
        "location":   ["Urban", "Suburb", "Downtown"],
        "year_built": [1990,   2000,   2010],
        "condition":  ["Good", "Good", "Excellent"],
    })


# ── Tests: create_features ────────────────────────────────────────────────────

class TestCreateFeatures:

    def test_house_age_column_created(self, sample_df):
        """create_features must add a 'house_age' column."""
        result = create_features(sample_df)
        assert "house_age" in result.columns

    def test_house_age_values_positive(self, sample_df):
        """All house_age values must be positive (no future-built houses)."""
        result = create_features(sample_df)
        assert (result["house_age"] >= 0).all()

    def test_house_age_correct_calculation(self, sample_df):
        """house_age = current_year - year_built."""
        result = create_features(sample_df)
        current_year = pd.Timestamp.now().year
        expected = current_year - sample_df["year_built"]
        pd.testing.assert_series_equal(
            result["house_age"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_no_price_per_sqft_column(self, sample_df):
        """price_per_sqft must NOT be created — it leaks the target."""
        result = create_features(sample_df)
        assert "price_per_sqft" not in result.columns

    def test_original_columns_preserved(self, sample_df):
        """All original columns must still be present after feature creation."""
        result = create_features(sample_df)
        for col in sample_df.columns:
            assert col in result.columns


# ── Tests: build_preprocessor ─────────────────────────────────────────────────

class TestBuildPreprocessor:

    def test_preprocessor_transforms_without_error(self, sample_df):
        """Fitting and transforming a valid dataframe must not raise."""
        df_feat = create_features(sample_df)
        X = df_feat.drop(columns=["price"])
        numerical = ["sqft", "bedrooms", "bathrooms", "house_age"]
        categorical = ["location", "condition"]
        preprocessor = build_preprocessor(numerical, categorical)
        result = preprocessor.fit_transform(X)
        assert result.shape[0] == len(X)

    def test_output_has_no_nan(self, sample_df):
        """Transformed output must contain no NaN values."""
        df_feat = create_features(sample_df)
        X = df_feat.drop(columns=["price"])
        numerical = ["sqft", "bedrooms", "bathrooms", "house_age"]
        categorical = ["location", "condition"]
        preprocessor = build_preprocessor(numerical, categorical)
        result = preprocessor.fit_transform(X)
        assert not np.isnan(result).any()

    def test_unseen_category_does_not_raise(self, sample_df):
        """
        OneHotEncoder with handle_unknown='ignore' must not raise on
        a category never seen during fit (e.g., a new location type).
        This is the critical production safety property.
        """
        df_feat = create_features(sample_df)
        X = df_feat.drop(columns=["price"])
        numerical = ["sqft", "bedrooms", "bathrooms", "house_age"]
        categorical = ["location", "condition"]
        preprocessor = build_preprocessor(numerical, categorical)
        preprocessor.fit(X)

        # Create a row with an unseen location
        unseen = X.iloc[[0]].copy()
        unseen["location"] = "MarsColony"
        result = preprocessor.transform(unseen)
        assert not np.isnan(result).any()