# llmframemapper/core.py

import datetime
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
                cleaned_response = self._clean_llm_output(response)
                adapter.set_value(index, output_column, cleaned_response)
            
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
                "action": "flow",
                "timestamp": datetime.datetime.now().isoformat(),
                "input_columns": input_columns,
                "output_column": output_column,
                "prompt_template": prompt_template,
                "provider": provider,
                "model": model,
                "system_prompt": system_prompt
            }
            self.flow_history.append(flow_step)
            
            self._save_metadata()
            
            return working_df
        
        result_df = asyncio.run(_async_map())
        self.df = result_df
        self._save_flow_data(self.df)
        return self  # Return self for method chaining
    
    def _save_metadata(self):
        """Save metadata to a JSON file"""
        metadata = {
            "columns_data": {col: meta.to_dict() for col, meta in self.column_metadata.items()},
            "flow_history": self.flow_history
        }
        
        with open(".llmframemapper.json", "w") as f:
            json.dump(metadata, f, indent=2)
    
    def _save_flow_data(self, df = None, output_path: Optional[str]="flow_result.json"):
        
        df.to_json(output_path, orient='records', indent=4)
        print(f"Flow data saved to {output_path}")
        
    def _save_extract_data(self, df = None, output_path: Optional[str]="extract_result.json"):
        
        df.to_json(output_path, orient='records', indent=4)
        print(f"Extract data saved to {output_path}")
    
    def _clean_llm_output(self, text):
        """Clean LLM output by removing extra whitespace, newlines, etc."""
        if text is None:
            return None
        
        text = str(text)
        text = text.strip()
        
        while text and text[-1] in ['.', ',', '!', '?', ';', ':', '\n']:
            text = text[:-1]
        
        return text.strip()

    def extract(self, prompt: str, provider: str = None, model: str = None, mode: str = "auto"):
        """
        Extract data from the DataFrame based on a natural language query.
        Uses an LLM to convert natural language to SQL or pandas code.
        
        Args:
            prompt: Natural language query describing what data to extract
            provider: LLM provider to use (defaults to last used provider)
            model: Model to use (defaults to last used model)
            mode: Extraction mode - "sql", "pandas", or "auto" (default)
            
        Returns:
            self: for method chaining
        """
        return asyncio.run(self._async_extract(prompt, provider, model, mode))
    
    async def _async_extract(self, prompt: str, provider: str = None, model: str = None, mode: str = "auto"):
        """
        Asynchronous method to extract data from the DataFrame based on a natural language query.
        Uses an LLM to convert natural language to SQL or pandas code.
        
        Args:
            prompt: Natural language query describing what data to extract
            provider: LLM provider to use (defaults to last used provider)
            model: Model to use (defaults to last used model)
            mode: Extraction mode - "sql", "pandas", or "auto" (default)
            
        Returns:
            self: for method chaining
        """
        
        import sqlite3
        import pandas as pd
        import pandasql as sqldf
        
        if self.df is None:
            raise ValueError("No DataFrame available to extract from")
        
        # Use the last used provider/model if not specified
        if provider is None and self.flow_history:
            provider = self.flow_history[-1].get("provider")
        if model is None and self.flow_history:
            model = self.flow_history[-1].get("model")
        
        if not provider or not model:
            raise ValueError("Provider and model must be specified for extract operation")
        
        # Create system prompts based on the mode
        if mode == "sql" or (mode == "auto" and "sql" in prompt.lower()):
            system_prompt = """
            You are a data extraction assistant that converts natural language to SQL.
            The user has a pandas DataFrame that they want to query using SQL syntax.
            Write a SQL query that addresses their request.
            Respond ONLY with valid SQL code without any explanation or commentary.
            Use 'df' as the table name in your SQL query.
            """
            output_format = "sql"
        else:
            system_prompt = """
            You are a pandas data extraction assistant. Convert natural language to pandas code.
            Respond ONLY with valid Python pandas code without explanations or formatting.
            The DataFrame is named 'df'.
            Your code should perform filtering, grouping, or other operations as requested.
            Simply return executable pandas code that produces the requested result.
            """
            output_format = "pandas"
        
        sample_values = {col: self.df[col].dropna().unique()[:3].tolist() for col in self.df.columns}
        
        # Create a prompt that includes DataFrame information
        df_info = f"""
        DataFrame Information:
        - Shape: {self.df.shape}
        - Columns: {list(self.df.columns)}
        - Data types: {self.df.dtypes.to_dict()}
        - Sample data (first 3 rows): {sample_values}
        
        Based on this DataFrame, {prompt}
        """
        
        # Get code from LLM
        code_response = await self.router_llm.get_llm_response(
            provider=provider,
            model=model,
            prompt=df_info,
            system_prompt=system_prompt
        )
        
        # Clean up the response (remove markdown formatting if present)
        code = code_response.strip()
        if code.startswith('```'):
            code = '\n'.join(code.split('\n')[1:-1])
        code = code.strip('`')
        if code.startswith('sql') or code.startswith('python'):
            code = '\n'.join(code.split('\n')[1:])
        
        try:
            if output_format == "sql":
                # Use pandasql to execute SQL query
                try:
                    result_df = sqldf(code, {"df": self.df})
                except ImportError:
                    # Fallback if pandasql is not available
                    conn = sqlite3.connect(':memory:')
                    self.df.to_sql('df', conn, index=False)
                    result_df = pd.read_sql_query(code, conn)
                    conn.close()
            elif output_format == "pandas":
                safe_builtins = {
                    "len": len, "range": range, "str": str, "int": int, "float": float,
                    "bool": bool, "list": list, "dict": dict, "tuple": tuple, "set": set, "sum": sum,
                }

                safe_globals = {
                    "__builtins__": safe_builtins,
                    "pd": pd,
                    "df": self.df,
                }
    
                try:
                    result_df = eval(code, safe_globals)
                    print(f"Direct evaluation successful, shape: {result_df.shape if isinstance(result_df, pd.DataFrame) else 'not a DataFrame'}")
                            
                except Exception as eval_error:
                    print(f"Direct eval failed: {eval_error}, trying exec approach")
                    
                    # Fallback to exec with full builtins
                    local_vars = {"df": self.df.copy(), "pd": pd}
                    
                    # Add a line to capture the result
                    modified_code = code
                    if not any(x in code for x in ["=", "def ", "if ", "for "]):
                        modified_code = f"result = {code}"
                    
                    print(f"Executing code: {modified_code}")
                    # Use actual __builtins__ to ensure proper execution
                    exec(modified_code, safe_globals, local_vars)
                    
                    print(f"Local vars after exec: {list(local_vars.keys())}")
                    
                    if "result" in local_vars and isinstance(local_vars["result"], pd.DataFrame):
                        result_df = local_vars["result"]
                        print(f"Found result DataFrame with shape: {result_df.shape}")
                    else:
                        print("Exec approach failed, using original DataFrame")
                        result_df = self.df
            
            # Record the extraction in flow history
            extraction_step = {
                "action": "extract",
                "timestamp": datetime.datetime.now().isoformat(),
                "prompt": prompt,
                "generated_code": code,
                "output_format": output_format,
                "provider": provider,
                "model": model
            }
            self.flow_history.append(extraction_step)
            
            self._save_metadata()
            
            # Update the DataFrame
            self.df = result_df
            self._save_extract_data(self.df)
            
            print(f"Generated code: {code}")
            print(f"Original DataFrame shape: {self.df.shape}")
            print(f"Filtered DataFrame shape: {result_df.shape}")
            return self
            
        except Exception as e:
            raise ValueError(f"Error in extraction: {str(e)}\nGenerated code was: {code}")
    
    def visualize(self, extract_output="csv", flow_output="html", metadata_output="html"):
        """
        Generate all visualizations (extract data, flow history, and metadata).
        
        Args:
            extract_output: Format for extract visualization ("csv", "excel", "html")
            flow_output: Output format for flow visualization (only "html" supported)
            metadata_output: Output format for metadata visualization (only "html" supported)
        
        Returns:
            self: for method chaining
        """
        self.visualize_extract(extract_output)
        self.visualize_flow()
        self.visualize_metadata()
        
        print("All visualizations generated successfully")
        return self

    def visualize_extract(self, output_format="csv", output_path=None):
        """
        Visualize the extracted data results.
        
        Args:
            output_format: Format to export data ("csv", "excel", "html")
            output_path: Path to save the output file (defaults to "extract_visualization.<format>")
        
        Returns:
            self: for method chaining
        """
        if self.df is None:
            print("No data to visualize")
            return self
            
        if not output_path:
            output_path = f"extract_visualization.{output_format}"
        
        if output_format == "csv":
            self.df.to_csv(output_path, index=False)
        elif output_format == "excel":
            try:
                self.df.to_excel(output_path, index=False)
            except ImportError:
                print("openpyxl is required for Excel export. Install with: pip install openpyxl")
                return self
        elif output_format == "html":
            html_table = self.df.to_html(index=False)
            with open(output_path, "w") as f:
                f.write(f"""
                <html>
                <head>
                    <title>DataFrameFlow Extract Visualization</title>
                    <style>
                        table {{ border-collapse: collapse; width: 100%; }}
                        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                        th {{ background-color: #f2f2f2; }}
                        tr:nth-child(even) {{ background-color: #f9f9f9; }}
                    </style>
                </head>
                <body>
                    <h2>Extract Results Visualization</h2>
                    {html_table}
                </body>
                </html>
                """)
        else:
            print(f"Unknown output format: {output_format}. Supported formats: csv, excel, html")
            
        print(f"Extract visualization saved to {output_path}")
        return self
    
    def visualize_flow(self, output_path="flow_visualization.html"):
        """
        Visualize the flow history showing column mappings in a graph with action nodes.
        
        Args:
            output_path: Path to save the HTML visualization
        
        Returns:
            self: for method chaining
        """
        try:
            import networkx as nx
            from pyvis.network import Network
        except ImportError:
            print("Required libraries not found. Install with: pip install networkx pyvis")
            return self
        
        # Create a directed graph
        G = nx.DiGraph()
        
        node_colors = {
            "input": "#6baed6",    # Light blue for input columns
            "output": "#74c476",   # Green for output columns
            "action": "#fd8d3c",   # Orange for action nodes
            "extract": "#9e9ac8"   # Purple for extract nodes
        }
        
        # Identify the flow steps
        flow_steps = [s for s in self.flow_history if s["action"] == "flow"]
        extract_steps = [s for s in self.flow_history if s["action"] == "extract"]
        
        if not flow_steps:
            print("No flow history to visualize")
            return self
        
        # Add input column node (review)
        input_col = flow_steps[0].get("input_columns", ["unknown"])[0]
        G.add_node(input_col, title=f"Input Column: {input_col}", 
                group=1, color=node_colors["input"], shape="circle")
        
        # Create a sequential flow with action nodes
        for i, step in enumerate(flow_steps):
            action_id = f"action_{i+1}"
            output_col = step.get("output_column", f"output_{i+1}")
            provider = step.get("provider", "unknown")
            prompt = step.get("prompt_template", "")
            
            # Add action node
            action_label = f"Flow {i+1}"
            G.add_node(action_id, title=f"Action: {prompt}...", 
                    label=action_label, group=2, color=node_colors["action"], 
                    shape="box")
            
            # Add output column node if it's new
            if output_col not in G.nodes():
                G.add_node(output_col, title=f"Column: {output_col}", 
                        group=3, color=node_colors["output"], shape="circle")
            
            # Create appropriate edges
            if i == 0:
                # First step: input column -> action -> output column
                G.add_edge(input_col, action_id, title="Input for transformation")
                G.add_edge(action_id, output_col, title=f"Provider: {provider}")
            else:
                # Next steps: previous output -> action -> new output
                prev_output = flow_steps[i-1].get("output_column", f"output_{i}")
                G.add_edge(prev_output, action_id, title="Input for transformation")
                G.add_edge(action_id, output_col, title=f"Provider: {provider}")
        
        # Add extract node if it exists
        if extract_steps:
            extract = extract_steps[-1]
            extract_node = "EXTRACT"
            G.add_node(extract_node, title=f"Extract: {extract.get('prompt', 'N/A')}...", 
                    group=4, color=node_colors["extract"], shape="box")
            
            
            last_output = flow_steps[-1].get("output_column", "unknown")
            G.add_edge(last_output, extract_node, title=f"Data filtered with: {extract.get('generated_code', 'N/A')}...")
        
        net = Network(height="600px", width="100%", directed=True, notebook=False)
        
        net.from_nx(G)
        
        net.set_options("""
        {
            "nodes": {
                "font": {
                    "size": 14,
                    "face": "Arial"
                },
                "borderWidth": 2
            },
            "edges": {
                "arrows": {
                    "to": {
                        "enabled": true,
                        "scaleFactor": 0.5
                    }
                },
                "font": {
                    "size": 12
                },
                "color": {
                    "inherit": false
                },
                "smooth": {
                    "enabled": true,
                    "type": "curvedCW",
                    "roundness": 0.2
                }
            },
            "physics": {
                "hierarchicalRepulsion": {
                    "centralGravity": 0.2,
                    "springLength": 150,
                    "springConstant": 0.05,
                    "nodeDistance": 190
                },
                "maxVelocity": 50,
                "solver": "hierarchicalRepulsion",
                "timestep": 0.5,
                "stabilization": {
                    "enabled": true,
                    "iterations": 1000
                }
            },
            "layout": {
                "hierarchical": {
                    "enabled": true,
                    "sortMethod": "directed",
                    "direction": "LR",
                    "levelSeparation": 250
                }
            }
        }
        """)
        
        net.save_graph(output_path)
        print(f"Flow visualization saved to {output_path}")
        return self

    def visualize_metadata(self, output_path="metadata_visualization.html"):
        """
        Visualize the metadata in a readable format.
        
        Args:
            output_path: Path to save the HTML visualization
        
        Returns:
            self: for method chaining
        """
        column_sections = []
        
        for col_name, metadata in self.column_metadata.items():
            # Create card for each column
            meta_dict = metadata.to_dict()
            
            # Format source columns and other metadata
            metadata_rows = []
            for key, value in meta_dict.get("metadata", {}).items():
                if key == "source_columns" and isinstance(value, list):
                    value_str = ", ".join(value)
                elif value is None:
                    value_str = "None"
                else:
                    value_str = str(value)
                
                metadata_rows.append(f"<tr><td>{key}</td><td>{value_str}</td></tr>")
            
            metadata_table = f"""
            <table class="metadata-table">
                <tr>
                    <th>Property</th>
                    <th>Value</th>
                </tr>
                {"".join(metadata_rows)}
            </table>
            """
            
            column_sections.append(f"""
            <div class="column-card">
                <h3>{col_name}</h3>
                {metadata_table}
            </div>
            """)
        
        # Collect flow history information
        flow_sections = []
        for i, step in enumerate(self.flow_history):
            step_type = step.get("action", "unknown")
            
            if step_type == "flow":
                flow_sections.append(f"""
                <div class="flow-step">
                    <h4>Step {i+1}: Flow</h4>
                    <p><strong>Timestamp:</strong> {step.get("timestamp", "N/A")}</p>
                    <p><strong>Input Columns:</strong> {', '.join(step.get("input_columns", []))}</p>
                    <p><strong>Output Column:</strong> {step.get("output_column", "N/A")}</p>
                    <p><strong>Provider/Model:</strong> {step.get("provider", "N/A")}/{step.get("model", "N/A")}</p>
                    <p><strong>Prompt Template:</strong> {step.get("prompt_template", "N/A")}</p>
                </div>
                """)
            elif step_type == "extract":
                flow_sections.append(f"""
                <div class="extract-step">
                    <h4>Step {i+1}: Extract</h4>
                    <p><strong>Timestamp:</strong> {step.get("timestamp", "N/A")}</p>
                    <p><strong>Prompt:</strong> {step.get("prompt", "N/A")}</p>
                    <p><strong>Generated Code:</strong> <code>{step.get("generated_code", "N/A")}</code></p>
                    <p><strong>Provider/Model:</strong> {step.get("provider", "N/A")}/{step.get("model", "N/A")}</p>
                </div>
                """)
        
        # Create the final HTML
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>DataFrameFlow Metadata Visualization</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    line-height: 1.6;
                    margin: 20px;
                    color: #333;
                }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #2980b9; border-bottom: 1px solid #eee; padding-bottom: 10px; }}
                h3 {{ color: #3498db; }}
                .column-card {{
                    border: 1px solid #ddd;
                    border-radius: 5px;
                    padding: 15px;
                    margin-bottom: 20px;
                    background-color: #f9f9f9;
                }}
                .metadata-table {{
                    width: 100%;
                    border-collapse: collapse;
                }}
                .metadata-table th, .metadata-table td {{
                    border: 1px solid #ddd;
                    padding: 8px;
                    text-align: left;
                }}
                .metadata-table th {{
                    background-color: #f2f2f2;
                }}
                .flow-step, .extract-step {{
                    border: 1px solid #ddd;
                    border-radius: 5px;
                    padding: 15px;
                    margin-bottom: 15px;
                }}
                .flow-step {{
                    background-color: #e8f4f8;
                }}
                .extract-step {{
                    background-color: #e8f8e8;
                }}
                code {{
                    background-color: #f5f5f5;
                    padding: 3px 5px;
                    border-radius: 3px;
                    font-family: monospace;
                }}
            </style>
        </head>
        <body>
            <h1>DataFrameFlow Metadata Visualization</h1>
            
            <h2>Column Metadata</h2>
            <div class="columns-container">
                {"".join(column_sections)}
            </div>
            
            <h2>Flow History</h2>
            <div class="flow-container">
                {"".join(flow_sections)}
            </div>
        </body>
        </html>
        """
        
        with open(output_path, "w") as f:
            f.write(html_content)
        
        print(f"Metadata visualization saved to {output_path}")
        return self