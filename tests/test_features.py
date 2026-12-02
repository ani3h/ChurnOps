import numpy as np
import pandas as pd
import pytest

from churn.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    clean_data,
    load_data,
    split_features_target,
)


def test_fixture_mimics_raw_csv_quirks(raw_df):
    # Guard: the synthetic data must contain the blanks the cleaning code is meant to handle.
    assert (raw_df["TotalCharges"].str.strip() == "").sum() >= 1
    assert set(raw_df[TARGET]) == {"Yes", "No"}


def test_clean_data_drops_id_and_encodes_label(raw_df):
    cleaned = clean_data(raw_df)

    assert ID_COLUMN not in cleaned.columns
    assert set(cleaned[TARGET].unique()) == {0, 1}
    assert cleaned[TARGET].sum() == (raw_df[TARGET] == "Yes").sum()
    assert len(cleaned) == len(raw_df)


def test_clean_data_coerces_blank_total_charges_to_nan(raw_df):
    cleaned = clean_data(raw_df)

    n_blank = (raw_df["TotalCharges"].str.strip() == "").sum()
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() == n_blank
    # blanks only occur for brand-new customers
    assert (cleaned.loc[cleaned["TotalCharges"].isna(), "tenure"] == 0).all()


def test_clean_data_does_not_mutate_input(raw_df):
    before = raw_df.copy(deep=True)
    clean_data(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_clean_data_strips_whitespace_in_categoricals(raw_df):
    dirty = raw_df.copy()
    dirty["Contract"] = " " + dirty["Contract"] + "  "

    cleaned = clean_data(dirty)

    assert set(cleaned["Contract"]) == set(raw_df["Contract"])


def test_clean_data_rejects_missing_columns(raw_df):
    with pytest.raises(ValueError, match="missing required columns.*tenure"):
        clean_data(raw_df.drop(columns=["tenure"]))


def test_clean_data_rejects_unexpected_label(raw_df):
    bad = raw_df.copy()
    bad.loc[0, TARGET] = "Maybe"
    with pytest.raises(ValueError, match="Maybe"):
        clean_data(bad)


def test_split_features_target_uses_training_column_order(raw_df):
    X, y = split_features_target(clean_data(raw_df))

    assert list(X.columns) == FEATURE_COLUMNS
    assert TARGET not in X.columns
    assert y.name == TARGET


def test_feature_lists_are_disjoint_and_complete():
    assert not set(NUMERIC_FEATURES) & set(CATEGORICAL_FEATURES)
    assert FEATURE_COLUMNS == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(FEATURE_COLUMNS) == 19


def test_preprocessor_outputs_finite_numeric_matrix(raw_df):
    X, _ = split_features_target(clean_data(raw_df))

    out = build_preprocessor().fit_transform(X)

    assert out.shape[0] == len(X)
    assert out.shape[1] > len(FEATURE_COLUMNS)  # one-hot expands categoricals
    assert np.isfinite(out).all()  # blank TotalCharges were imputed, nothing left as NaN


def test_blank_total_charges_is_imputed_as_zero(raw_df):
    X, _ = split_features_target(clean_data(raw_df))
    preprocessor = build_preprocessor().fit(X)

    row = X.iloc[[10]].copy()
    blank, zero = row.copy(), row.copy()
    blank["TotalCharges"] = np.nan
    zero["TotalCharges"] = 0.0

    np.testing.assert_allclose(preprocessor.transform(blank), preprocessor.transform(zero))


def test_preprocessor_ignores_unseen_categories(raw_df):
    X, _ = split_features_target(clean_data(raw_df))
    preprocessor = build_preprocessor().fit(X)

    row = X.iloc[[0]].copy()
    row["PaymentMethod"] = "Carrier pigeon"

    assert np.isfinite(preprocessor.transform(row)).all()


def test_load_data_reads_and_cleans_csv(csv_path, raw_df):
    df = load_data(csv_path)

    assert len(df) == len(raw_df)
    assert ID_COLUMN not in df.columns
    assert set(df[TARGET].unique()) == {0, 1}


def test_load_data_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="telco_churn.csv"):
        load_data(tmp_path / "telco_churn.csv")
