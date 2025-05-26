# llmframemapper/core.py

import pandas as pd
import asyncio
from .providers import RouterLLM
from .utils.formatter import format_prompt

class LLMFrameMapper:
    def __init__(self, api_keys: dict):
        self.api_keys = api_keys
        self.router_llm = RouterLLM(api_keys)

    def map_column(
            self,
            df: pd.DataFrame,
            input_columns: list[str],
            output_column: str,
            prompt_template: str,
            provider: str,
            model: str,
            system_prompt: str = None,
            ) -> pd.DataFrame:
        async def _async_map():
            for index, row in df.iterrows():
                prompt = format_prompt(prompt_template, input_columns, row)
                response = await self.router_llm.get_llm_response(provider, model, prompt)
                df.loc[index, output_column] = response
            return df
        
        return asyncio.run(_async_map())
