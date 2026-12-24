import pandas as pd


def london(t: pd.Series) -> pd.Series:
    return t.dt.tz_convert("Europe/London")


def first_per(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.sort_values("entry_time").groupby(keys, sort=False).head(1)
