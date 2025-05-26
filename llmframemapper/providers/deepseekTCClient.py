# llmframemapper/providers/deepseekTCClient.py

import requests

class DeepSeekTCClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = 'https://api.lkeap.tencentcloud.com/v1/chat/completions'

    async def get_llm_response(
            self, 
            model: str, 
            prompt: str,
            system_prompt: str = "You are a helpful assistant",
            ) -> str:
        content = None
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}'
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.9
        }
        response = requests.post(self.base_url, headers=headers, json=payload)
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            return content
        else:
            raise Exception(f"Error {response.status_code}: {response.text}")