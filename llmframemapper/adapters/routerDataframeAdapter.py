# llmframemapper/adapters/routerDataframeAdapter.py

import pandas as pd

from .pandas_adapter import PandasAdapter

class RouterDataframeAdapter:
    def __init__(self, df):
        if isinstance(df, pd.DataFrame):
            self.adapter = PandasAdapter(df)
        else:
            raise ValueError('Unsupported DataFrame type')

    def iter_rows(self):
        return self.adapter.iter_rows()

    def set_value(self, index, column, value):
        self.adapter.set_value(index, column, value)

    def add_column(self, column, default=None):
        self.adapter.add_column(column, default)