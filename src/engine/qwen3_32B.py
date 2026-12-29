import os
import asyncio
from typing import List, Optional
from openai import AsyncOpenAI
from utils.register import register_class, registry
from utils.utils_func import vllm_api_url1, vllm_api_url2
from .base_engine import Engine


class OpenAICompatibleVLLMEngine(Engine):
    """Generic async OpenAI-compatible / vLLM client engine configurable via environment variables."""

    def __init__(
        self,
        model_name: str,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = 16384,
        disable_thinking: bool = True,
    ):
        self.model_path = model_name
        self.model_name = model_name
        self.base_url = base_url or vllm_api_url1["base_url"]
        self.api_key = api_key or vllm_api_url1["api_key"]
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    async def get_response(self, messages, semaphore: Optional[asyncio.Semaphore] = None, stop: Optional[List[str]] = None):
        sem = semaphore or asyncio.Semaphore(1)
        extra_body = {"repetition_penalty": 1.0, "top_k": 20, "include_stop_str_in_output": True}
        if self.disable_thinking:
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with sem:
                    chat_completion = await self.client.chat.completions.create(
                        messages=messages,
                        model=self.model_name,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        max_tokens=self.max_tokens,
                        stop=stop,
                        extra_body=extra_body,
                        timeout=1500,
                    )
                    return chat_completion.choices[0].message.content or ""
            except Exception as e:
                print(f"Generate Response Error ({self.model_name}): {e}, retry {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1:
                    return ""
                await asyncio.sleep(1 * (attempt + 1))
        return ""

    async def get_response_with_tool(self, prompt: str, semaphore: Optional[asyncio.Semaphore] = None, stop: Optional[List[str]] = None) -> str:
        sem = semaphore or asyncio.Semaphore(1)
        extra_body = {"repetition_penalty": 1.0, "top_k": 20, "include_stop_str_in_output": True}
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with sem:
                    response = await self.client.completions.create(
                        model=self.model_name,
                        prompt=prompt,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        max_tokens=self.max_tokens,
                        stop=stop,
                        extra_body=extra_body,
                        timeout=1500,
                    )
                    text = response.choices[0].text or ""
                    if stop and response.choices[0].finish_reason == "stop":
                        if "<tool_call>" in text and "</tool_call>" in stop and not text.rstrip().endswith("</tool_call>"):
                            text += "</tool_call>"
                    return text
            except Exception as e:
                print(f"Generate Completion Error ({self.model_name}): {e}, retry {attempt + 1}/{max_retries}")
                if attempt == max_retries - 1:
                    return ""
                await asyncio.sleep(1 * (attempt + 1))
        return ""


@register_class(alias="Engine.qwen3_32B")
class qwen3_32BEngine(OpenAICompatibleVLLMEngine):
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(qwen3_32BEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        model_name = os.environ.get("VLLM_MODEL_NAME", "Qwen3-32B")
        super().__init__(
            model_name=model_name,
            base_url=vllm_api_url1["base_url"],
            api_key=vllm_api_url1["api_key"],
            temperature=float(os.environ.get("VLLM_TEMPERATURE", "0.7")),
            top_p=float(os.environ.get("VLLM_TOP_P", "0.8")),
            max_tokens=int(os.environ.get("VLLM_MAX_TOKENS", "32768")),
            disable_thinking=True,
        )


# Register baseline model aliases via configurable OpenAI-compatible vLLM endpoints
for _alias, _default_model in [
    ("Engine.qwen3_4B", "Qwen3-4B"),
    ("Engine.qwen3_8B", "Qwen3-8B"),
    ("Engine.qwen3_14B", "Qwen3-14B"),
    ("Engine.qwen2_5_7B", "Qwen2.5-7B-Instruct"),
    ("Engine.GLM9B", "glm-4-9b-chat"),
    ("Engine.gemma12b", "gemma-3-12b-it"),
    ("Engine.ministral8B", "Ministral-8B-Instruct-2410"),
    ("Engine.chatlaw2", "ChatLaw2-MoE"),
    ("Engine.lawllm", "LawLLM-7B"),
    ("Engine.InternLM3", "internlm3-8b-instruct"),
    ("Engine.LLaMa3_3", "Llama-3.3-70B-Instruct"),
    ("Engine.Deepseekv3", "deepseek-chat"),
]:
    registry.register(
        _alias,
        lambda _m=_default_model: OpenAICompatibleVLLMEngine(
            model_name=os.environ.get("VLLM_AGENT_MODEL_NAME", _m),
            base_url=vllm_api_url2["base_url"],
            api_key=vllm_api_url2["api_key"],
        ),
    )
