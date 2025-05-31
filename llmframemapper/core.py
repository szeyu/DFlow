# llmframemapper/core.py

import json
import os
import pandas as pd
import asyncio
from .providers import RouterLLM
from .utils.formatter import format_prompt
from .adapters.routerDataframeAdapter import RouterDataframeAdapter
from typing import Optional, Dict
    
class ColumnMetadata:
    def __init__(self, name: str, metadata: dict = None):
        self.name = name
        self.metadata = metadata if metadata is not None else {}

    def set_metadata(self, key: str, value: str):
        self.metadata[key] = value

    def get_metadata(self, key: str) -> str:
        return self.metadata.get(key, "")

    def to_dict(self):
        return {
            "name": self.name,
            "metadata": self.metadata
        }   

class DataFrameFlow:
    def __init__(self, df = None, api_keys: dict[str, str] = None):
        self.api_keys = api_keys
        self.router_llm = RouterLLM(api_keys)
        self.df = df
        self.column_metadata = {}
        self.flow_history = []
        
        if df is not None:
            for column in df.columns:
                self.column_metadata[column] = ColumnMetadata(name=column)
                
    def get_dataframe(self) -> pd.DataFrame:
        """Return the current dataframe"""
        return self.df
    
    def get_column_metadata(self, column: str) -> Optional[ColumnMetadata]:
        """Get metadata for a specific column"""
        return self.column_metadata.get(column)
    
    def get_all_metadata(self) -> Dict[str, ColumnMetadata]:
        """Get metadata for all columns"""
        return self.column_metadata
    
    def set_column_description(self, column: str, description: str):
        """Set description for a column"""
        if column in self.column_metadata:
            self.column_metadata[column].set_metadata("description", description)
        else:
            self.column_metadata[column] = ColumnMetadata(name=column)
            self.column_metadata[column].set_metadata("description", description)
        return self
        
    def flow(self, input_columns: list[str] = None,
        output_column:     
        str = None, prompt_template: str = None, provider: str = None, 
        model: str = None, 
        system_prompt: Optional[str] = None, **kwargs):

        working_df = self.df if self.df is None else self.df
        if working_df is None:
            raise ValueError("No dataframe provided. Either pass a dataframe to flow() or initialize with one.")
        
        async def _async_map():
            # Initialize metadata for existing columns
            for column in working_df.columns:
                if column not in self.column_metadata:
                    self.column_metadata[column] = ColumnMetadata(name=column)
            
            adapter = RouterDataframeAdapter(working_df)
            adapter.add_column(output_column)
            
            for index, row in adapter.iter_rows():
                prompt = format_prompt(prompt_template, input_columns, row)
                
                if not prompt or prompt.strip() == "":
                    raise ValueError(f"Generated prompt is empty for row {index}")
                
                response = await self.router_llm.get_llm_response(provider, model, prompt)
                adapter.set_value(index, output_column, response)
            
            # Record metadata for the new column
            self.column_metadata[output_column] = ColumnMetadata(
                name=output_column,
                metadata={
                    "source_columns": input_columns,
                    "prompt_template": prompt_template,
                    "provider": provider,
                    "model": model,
                    "system_prompt": system_prompt,
                })
            
            # Record flow history
            flow_step = {
                "input_columns": input_columns,
                "output_column": output_column,
                "prompt_template": prompt_template,
                "provider": provider,
                "model": model,
                "system_prompt": system_prompt
            }
            self.flow_history.append(flow_step)
            
            # Save metadata to file
            self._save_metadata()
            
            return working_df
        
        result_df = asyncio.run(_async_map())
        self.df = result_df
        return self  # Return self for method chaining
    
    def _save_metadata(self):
        """Save metadata to a JSON file"""
        metadata = {
            "columns": {col: meta.to_dict() for col, meta in self.column_metadata.items()},
            "flow_history": self.flow_history
        }
        
        with open(".llmframemapper.json", "w") as f:
            json.dump(metadata, f, indent=2)
    
    def load_metadata(self, filepath=".llmframemapper.json"):
        """Load metadata from a JSON file"""
        if not os.path.exists(filepath):
            return self
            
        with open(filepath, "r") as f:
            metadata = json.load(f)
            
        # Restore column metadata
        for col, meta_dict in metadata.get("columns", {}).items():
            self.column_metadata[col] = ColumnMetadata(
                name=meta_dict.get("name"),
                description=meta_dict.get("description"),
                source_columns=meta_dict.get("source_columns"),
                prompt_template=meta_dict.get("prompt_template"),
                provider=meta_dict.get("provider"),
                model=meta_dict.get("model"),
                system_prompt=meta_dict.get("system_prompt"),
            )
            
        # Restore flow history
        self.flow_history = metadata.get("flow_history", [])
        
        return self
