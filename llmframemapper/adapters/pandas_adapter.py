# llmframemapper/adapters/pandas_adapter.py

import pandas as pd

class PandasAdapter:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def get_row(self, index: int) -> pd.Series:
        return self.df.iloc[index]