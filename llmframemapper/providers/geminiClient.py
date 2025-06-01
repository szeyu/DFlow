# llmframemapper/providers/geminiClient.py

import google.generativeai as genai
class GeminiClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        genai.configure(api_key=self.api_key)
    
    async def get_llm_response(
            self,
            model: str,
            prompt: str,
            system_prompt: str = "You are a helpful assistant",
            **kwargs
            ) -> str:
        # Configure the model
        generation_config = {}
        if "temperature" in kwargs:
            generation_config["temperature"] = kwargs["temperature"]
        if "top_p" in kwargs:
            generation_config["top_p"] = kwargs["top_p"]
        if "top_k" in kwargs:
            generation_config["top_k"] = kwargs["top_k"]
        if "max_output_tokens" in kwargs:
            generation_config["max_output_tokens"] = kwargs["max_output_tokens"]
        
        # Initialize the model
        gemini_model = genai.GenerativeModel(
            model_name=model,
            generation_config=generation_config
        )
        
        # Create the chat session with system prompt
        chat = gemini_model.start_chat(history=[
            {"role": "user", "parts": [system_prompt]},
            {"role": "model", "parts": ["I'll help you as a helpful assistant."]}
        ])
        
        # Send the prompt and get response
        response = chat.send_message(prompt)
        return response.text