"""Optional role-specific OpenAI-compatible engine (e.g., heterogeneous DeepVerifier)."""
import asyncio
import json
import os
from openai import AsyncOpenAI


class RoleEngine:
    _clients = {}

    def __init__(self, role: str):
        self.role = role
        prefix = f"LT_{role.upper()}_"
        self.model = os.environ.get(prefix + "MODEL") or os.environ.get("VLLM_MODEL_NAME", "Qwen3-32B")
        self.model_path = self.model
        self.url = os.environ.get(prefix + "BASE_URL") or os.environ.get("VLLM_BASE_URL", "http://localhost:19001/v1")
        self.mode = os.environ.get(prefix + "TOOL_MODE", "completion")
        self.temperature = float(os.environ.get(prefix + "TEMPERATURE", "0.0" if role == "tool" else "0.7"))
        self.top_p = float(os.environ.get(prefix + "TOP_P", "1.0" if role == "tool" else "0.8"))
        self.max_tokens = int(os.environ.get(prefix + "MAX_TOKENS", "4096" if role == "tool" else "16384"))
        self.extra = json.loads(os.environ.get(prefix + "EXTRA_BODY", "{}"))
        key = os.environ.get(prefix + "API_KEY") or os.environ.get("VLLM_API_KEY", "EMPTY")
        cache_key = (role, self.url, key)
        if cache_key not in self._clients:
            self._clients[cache_key] = AsyncOpenAI(base_url=self.url, api_key=key, max_retries=2, timeout=1500)
        self.client = self._clients[cache_key]

    async def _call(self, semaphore=None, *, messages=None, prompt=None, stop=None):
        sem = semaphore or asyncio.Semaphore(1)
        kw = dict(model=self.model, temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens)
        if stop:
            kw["stop"] = stop
        if self.extra:
            kw["extra_body"] = self.extra
        async with sem:
            if prompt is not None and self.mode == "completion":
                result = await self.client.completions.create(prompt=prompt, **kw)
                text = result.choices[0].text or ""
            else:
                if prompt is not None:
                    messages = [dict(role="user", content=prompt)]
                result = await self.client.chat.completions.create(messages=messages, **kw)
                text = result.choices[0].message.content or ""
        if prompt is not None and stop and result.choices[0].finish_reason == "stop":
            if "<tool_call>" in text and "</tool_call>" in stop and not text.rstrip().endswith("</tool_call>"):
                text += "</tool_call>"
        return text

    async def get_response(self, messages, semaphore=None, stop=None, **kwargs):
        return await self._call(semaphore, messages=messages, stop=stop)

    async def get_response_with_tool(self, prompt, semaphore=None, stop=None, **kwargs):
        return await self._call(semaphore, prompt=prompt, stop=stop)
