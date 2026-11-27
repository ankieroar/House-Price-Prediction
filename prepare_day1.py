from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA = Path(__file__).resolve().parent / "data"
DATE, AGE, MRT, STORES, LAT, LON = FEATURES = [
    "X1 transaction date", "X2 house age", "X3 distance to the nearest MRT station",
    "X4 number of convenience stores", "X5 latitude", "X6 longitude",
]
TARGET = "Y house price of unit area"


def prepare_splits():
    """Validate the source CSV and return X_train, y_train, X_test, y_test."""
    raw = pd.read_csv(DATA / "real_estate.csv")
    numeric = raw[["No", *FEATURES, TARGET]].apply(pd.to_numeric, errors="coerce")
    valid = (
        np.isfinite(numeric).all(axis=1)
        & numeric[DATE].gt(0) & numeric[TARGET].gt(0)
        & numeric[AGE].ge(0) & numeric[MRT].ge(0)
        & numeric[STORES].ge(0) & numeric[STORES].mod(1).eq(0)
        & numeric[LAT].between(-90, 90) & numeric[LON].between(-180, 180)
    )
    clean = numeric.loc[valid].drop_duplicates(subset=[*FEATURES, TARGET])
    if clean["No"].duplicated().any():
        raise ValueError("Conflicting transactions share an ID")
    groups = clean.groupby([LAT, LON], sort=True).ngroup()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(clean, groups=groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    assert len(train) + len(test) == len(clean)

    X = clean[FEATURES]
    y = clean[TARGET]
    print(f"Raw {len(raw)}, invalid {(~valid).sum()}, duplicates {valid.sum()-len(clean)}, kept {len(clean)}")
    return X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = prepare_splits()
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        locations = X[[LAT, LON]].drop_duplicates().shape[0]
        print(f"{name}: X {X.shape}, y {y.shape}, locations {locations}")
        print(pd.concat([X.head(), y.head()], axis=1).to_string())
