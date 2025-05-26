# llmframemapper/core.py

import pandas as pd
import asyncio
from .providers import RouterLLM
from .utils.formatter import format_prompt
from .adapters.routerDataframeAdapter import RouterDataframeAdapter

class LLMFrameMapper:
    def __init__(self, api_keys: dict):
        self.api_keys = api_keys
        self.router_llm = RouterLLM(api_keys)

    def map_column(
            self,
            df,
            input_columns: list[str],
            output_column: str,
            prompt_template: str,
            provider: str,
            model: str,
            system_prompt: str = None,
            ):
        async def _async_map():
            adapter = RouterDataframeAdapter(df)
            adapter.add_column(output_column)
            
            for index, row in adapter.iter_rows():
                print(f"Debug - Index: {index}, Row type: {type(row)}")
                print(f"Debug - Row content: {row}")
                print(f"Debug - Input columns: {input_columns}")
                
                prompt = format_prompt(prompt_template, input_columns, row)
                print(f"Debug - Generated prompt: '{prompt}'")
                
                if not prompt or prompt.strip() == "":
                    raise ValueError(f"Generated prompt is empty for row {index}")
                
                response = await self.router_llm.get_llm_response(provider, model, prompt)
                adapter.set_value(index, output_column, response)
            
            return df
        
        return asyncio.run(_async_map())
