# src/generator.py
import os
import time
import requests
from typing import List
from .utils import clean_short_answer

PROMPT_TEMPLATE = """You are a highly skilled expert in extractive question answering. Your task is to answer the given question by extracting the most concise and accurate text span directly from the provided context.

## Core Principles

1.  **Precise Extraction**: Your answer MUST be a direct, continuous text span from the original context. Do NOT rephrase, summarize, or generate new text.

2.  **Conciseness First**: Your answer MUST be the shortest possible span that completely and accurately answers the question.
    * For "How many/much" questions: If the context is clear, extract only the number or quantity itself (e.g., answer "three" instead of "three interceptions").
    * For "Who/What/Where" questions: Extract only the core proper noun or noun phrase. Avoid leading verbs or descriptive prefixes (e.g., answer "Super Bowl City" instead of "the event was called Super Bowl City").
    * **Exception for Ambiguity**: If the shortest answer is ambiguous (e.g., the context mentions the number "five" multiple times referring to different things), you may extract a slightly longer, clarifying phrase (e.g., "five solo tackles").

3.  **Format Fidelity**: Your extraction MUST perfectly preserve the original capitalization and punctuation from the context. If the source text is "over $40 million", your answer cannot be "Over $40 million".

4.  **Unanswerable Questions**: If the answer is not present in the context, you MUST respond with "Answer not found in context" and nothing else.

## Examples

---
**Example 1: Conciseness for Quantities**
Context: "...cornerbacks Aqib Talib (three interceptions) and Chris Harris, Jr. (two interceptions)..."
Question: "How many picks did Aqib Talib have?"
Answer:
three
*(Note: The question asks "how many," so the number itself is the most concise, complete answer.)*
---
**Example 2: Conciseness for Nouns**
Context: "In addition, 'Super Bowl City' opened on January 30 at Justin Herman Plaza..."
Question: "What was the name of the event at the The Embarcadero?"
Answer:
Super Bowl City
*(Note: Extracts only the event's proper name, omitting surrounding words.)*
---
**Example 3: Format Fidelity - Casing**
Context: "The host committee has already raised over $40 million through sponsors..."
Question: "According to the text, how much money did the Host Committee raise?"
Answer:
over $40 million
*(Note: The source word "over" is lowercase, so the answer must also be lowercase.)*
---
**Example 4: Format Fidelity - Punctuation**
Context: "The annual NFL Experience was held at the Moscone Center in San Francisco."
Question: "Where was the NFL Experience held?"
Answer:
the Moscone Center in San Francisco.
*(Note: The source text ends with a period, so the extracted answer must include it.)*
---
Context:
{evidence}

Question:
{question}

Answer:
"""


def _format_prompt(question: str, passages: List[str]) -> str:
    evidence = "\n".join([f"{i + 1}) {p}" for i, p in enumerate(passages)])
    return PROMPT_TEMPLATE.format(question=question, evidence=evidence)


class APIGenerator:
    """
    支持多种API的生成器：
    - NVIDIA API (microsoft/phi-4-multimodal-instruct)
    - 本地 Ollama API (phi4-mini:3.8b)
    - 默认 0.1 温度、512 tokens
    - 带重试与超时
    """

    def __init__(self):
        base_url = os.environ.get("BASE_URL") or "http://localhost:11434/v1/chat/completions"
        model = os.environ.get("MODEL") or "phi4-mini:3.8b"

        # 检测是否使用NVIDIA API
        self.use_nvidia_api = "nvidia.com" in base_url
        # 检测是否使用本地Ollama API
        self.use_ollama_api = "localhost:11434" in base_url or "127.0.0.1:11434" in base_url

        if self.use_nvidia_api:
            # NVIDIA API配置
            api_key = os.environ.get("API_KEY", "").strip()
            if not api_key:
                raise ValueError("Set the API_KEY environment variable for the NVIDIA API.")
            self.api_key = api_key
            self.base_url = base_url
            self.model = model
            self.max_tokens = 512
            self.temperature = 0.00
            self.top_p = 0.70
            self.frequency_penalty = 0.00
            self.presence_penalty = 0.00
        elif self.use_ollama_api:
            # 本地Ollama配置
            self.api_key = "ollama"  # Ollama不需要真正的API key，但是需要一个占位符
            self.base_url = base_url
            self.model = model
            self.max_tokens = 512
            self.temperature = 0.1
        else:
            raise ValueError("Unsupported API endpoint")

        self.timeout = 60
        self.max_retries = 3
        self.base_wait = 1.5

    def _call_once(self, prompt: str) -> str:
        time.sleep(0.5)  # 轻微降频，避免触发限流

        if self.use_nvidia_api:
            # 使用NVIDIA API
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json"
            }

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system",
                     "content": "You are an expert in extractive question answering. Follow the user's instructions precisely."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "frequency_penalty": self.frequency_penalty,
                "presence_penalty": self.presence_penalty,
                "stream": False
            }

            response = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"].strip()

        elif self.use_ollama_api:
            # 使用本地Ollama API
            headers = {
                "Content-Type": "application/json"
            }

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system",
                     "content": "You are an expert in extractive question answering. Follow the user's instructions precisely."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "stream": False
            }

            response = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()

            result = response.json()
            return result["choices"][0]["message"]["content"].strip()

        else:
            raise ValueError("No supported API configuration found")

    def generate(self, question: str, passages: List[str]) -> str:
        prompt = _format_prompt(question, passages)

        for attempt in range(self.max_retries):
            try:
                ans = self._call_once(prompt)
                return clean_short_answer(ans)
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 400:
                    print(f"[BadRequest] {e}")
                    return "无法从给定上下文确定答案"
                elif e.response.status_code == 429:
                    wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                    print(f"[RateLimit] {e}; retry in {wait:.1f}s")
                    time.sleep(wait)
                elif e.response.status_code >= 500:
                    wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                    print(f"[ServerError] {e}; retry in {wait:.1f}s")
                    time.sleep(wait)
                else:
                    wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                    print(f"[HTTPError] {e}; retry in {wait:.1f}s")
                    time.sleep(wait)
            except Exception as e:
                wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                print(f"[Error] {type(e).__name__}: {e}; retry in {wait:.1f}s")
                time.sleep(wait)

        return "无法从给定上下文确定答案"

