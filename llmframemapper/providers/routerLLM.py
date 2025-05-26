# llmframemapper/providers/routerLLM.py

from .openaiClient import OpenAIClient
from .geminiClient import GeminiClient

class RouterLLM:
    def __init__(self, api_keys: dict):
        self.api_keys = api_keys
        self.openai = OpenAIClient(api_keys["openai"])
        self.gemini = GeminiClient(api_keys["gemini"])

    def get_llm_response(self, provider: str, model: str, prompt: str) -> str:
        if provider == "openai":
            return self.openai.get_llm_response(model, prompt)
        elif provider == "gemini":
            return self.gemini.get_llm_response(model, prompt)
        else:
            raise ValueError(f"Provider {provider} not supported")