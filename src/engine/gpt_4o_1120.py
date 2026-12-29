import os
import time
import openai
from openai import OpenAI
from utils.register import register_class
from .base_engine import Engine


@register_class(alias="Engine.GPT4o_1120")
class GPT_1120Engine(Engine):
    def __init__(
        self,
        openai_api_key=None,
        openai_api_base=None,
        openai_model_name="gpt-4o-2024-11-20",
        temperature=0.0,
        max_tokens=16384,
    ):
        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("openai_api_key or OPENAI_API_KEY environment variable is required")
        api_base = openai_api_base or os.environ.get("OPENAI_API_BASE")

        self.model_path = openai_model_name or "gpt-4o-2024-11-20"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=api_key, base_url=api_base) if api_base else OpenAI(api_key=api_key)

    def get_response(self, messages, flag=1):
        for attempt in range(5):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_path,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content or ""
            except openai.RateLimitError:
                time.sleep(10 * (attempt + 1))
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"GPT_1120Engine error: {e}, retrying...")
                time.sleep(3 * (attempt + 1))
        return ""
