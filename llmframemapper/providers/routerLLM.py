# llmframemapper/providers/routerLLM.py

from .openaiClient import OpenAIClient
from .geminiClient import GeminiClient
from .deepseekTCClient import DeepSeekTCClient

class RouterLLM:
    def __init__(self, api_keys: dict):
        self.api_keys = api_keys
        self.openai = OpenAIClient(api_keys["openai"])
        self.gemini = GeminiClient(api_keys["gemini"])
        self.deepseek_tc = DeepSeekTCClient(api_keys["deepseek_tc"])
    async def get_llm_response(
            self,
            provider: str,
            model: str,
            prompt: str,
            system_prompt: str = "You are a helpful assistant",
            **kwargs
            ) -> str:
        if provider == "openai":
            return self.openai.get_llm_response(model, prompt, system_prompt)
        elif provider == "gemini":
            return await self.gemini.get_llm_response(model, prompt, system_prompt, **kwargs)
        elif provider == "deepseek_tc":
            return self.deepseek_tc.get_llm_response(model, prompt, system_prompt)
        else:
            raise ValueError(f"Provider {provider} not supported")