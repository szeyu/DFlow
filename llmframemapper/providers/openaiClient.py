# llmframemapper/providers/openai.py

import openai

class OpenAIClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=self.api_key)

    async def get_llm_response(
            self,
            model: str,
            prompt: str,
            system_prompt: str = "You are a helpful assistant",
            ) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
