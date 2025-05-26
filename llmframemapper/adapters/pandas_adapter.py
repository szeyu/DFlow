# llmframemapper/adapters/pandas_adapter.py

import pandas as pd

class PandasAdapter:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def iter_rows(self):
        return self.df.iterrows()

    def set_value(self, index, column, value):
        self.df.loc[index, column] = value

    def add_column(self, column, default=None):
        if column not in self.df.columns:
            self.df[column] = default

    def get_dataframe(self):
        return self.df