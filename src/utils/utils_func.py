import asyncio
import json
import os
from openai import AsyncOpenAI, OpenAI

# Environment / role simulator vLLM endpoint
vllm_api_url1 = {
    "base_url": os.environ.get("VLLM_BASE_URL", "http://localhost:19001/v1"),
    "api_key": os.environ.get("VLLM_API_KEY", "EMPTY"),
}

# Optional separate task-agent vLLM endpoint
vllm_api_url2 = {
    "base_url": os.environ.get("VLLM_AGENT_BASE_URL", vllm_api_url1["base_url"]),
    "api_key": os.environ.get("VLLM_AGENT_API_KEY", vllm_api_url1["api_key"]),
}

# OpenAI-compatible judge configuration (for J1-EVAL scoring)
api_key = os.environ.get("OPENAI_API_KEY", "")
api_base = os.environ.get("OPENAI_API_BASE", "")


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_json(data, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


async def get_completion_extract(semaphore: asyncio.Semaphore, prompt, history, flag=0):
    """Helper LLM call used by KQ/LC environment trackers and LLM-backed checking tools."""
    messages = [{"role": "system", "content": "你是一个得力的助手。"}]
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        messages.append({"role": "assistant", "content": h[1]})
    messages.append({"role": "user", "content": prompt})

    extract_url = os.environ.get("EXTRACT_BASE_URL", vllm_api_url1["base_url"])
    extract_key = os.environ.get("EXTRACT_API_KEY", vllm_api_url1["api_key"])
    extract_model = os.environ.get("EXTRACT_MODEL_NAME", os.environ.get("VLLM_MODEL_NAME", "Qwen3-32B"))

    client = AsyncOpenAI(api_key=extract_key, base_url=extract_url)
    sem = semaphore or asyncio.Semaphore(1)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            async with sem:
                chat_completion = await client.chat.completions.create(
                    messages=messages,
                    model=extract_model,
                    max_tokens=4096,
                    temperature=0.0,
                )
                response = chat_completion.choices[0].message.content or ""
                history.append((prompt, response))
                return response, history
        except Exception as e:
            print(f"get_completion_extract error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(1 * (attempt + 1))
    return "", history


def get_completion(prompt, history, flag=0):
    """GPT-4o judge call used by J1-EVAL benchmark evaluators."""
    judge_key = os.environ.get("OPENAI_API_KEY", api_key)
    judge_base = os.environ.get("OPENAI_API_BASE", api_base)
    judge_model = os.environ.get("JUDGE_MODEL_NAME", "gpt-4o")
    if not judge_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Export OPENAI_API_KEY before running J1-EVAL scoring.")

    client = OpenAI(api_key=judge_key, base_url=judge_base) if judge_base else OpenAI(api_key=judge_key)
    messages = [{"role": "system", "content": "你是一个得力的助手。"}]
    for h in history:
        messages.append({"role": "user", "content": h[0]})
        messages.append({"role": "assistant", "content": h[1]})
    messages.append({"role": "user", "content": prompt})

    kwargs = {
        "messages": messages,
        "model": judge_model,
        "max_tokens": 4096,
        "temperature": 0,
    }
    if flag == 1:
        kwargs["response_format"] = {"type": "json_object"}

    max_retries = 3
    for attempt in range(max_retries):
        try:
            chat_completion = client.chat.completions.create(**kwargs)
            response = chat_completion.choices[0].message.content or ""
            history.append((prompt, response))
            return response, history
        except Exception as e:
            print(f"get_completion judge error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                raise
    return "", history
