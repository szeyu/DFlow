# llmframemapper/providers/geminiClient.py

import google.generativeai as genai

class GeminiClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    def get_llm_response(self, model: str, prompt: str) -> str:
        pass