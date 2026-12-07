# src/generator.py
import os
import time
from typing import List
from openai import OpenAI, RateLimitError, APIError, BadRequestError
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
    evidence = "\n".join([f"{i+1}) {p}" for i, p in enumerate(passages)])
    return PROMPT_TEMPLATE.format(question=question, evidence=evidence)

class APIGenerator:
    """
    使用 阿里云 DashScope 的 OpenAI 兼容接口进行对话补全。
    - 非流式调用必须 extra_body={"enable_thinking": False}
    - 默认 0.1 温度、384 tokens
    - 带重试与超时
    """
    def __init__(self):
        # 仅修改：默认改为 DashScope 兼容接口与示例微调模型
        api_key = os.environ.get("API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set the API_KEY environment variable for the configured cloud API.")
        base_url = os.environ.get("BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        model = os.environ.get("MODEL") or "qwen3-8b-ft-202510051900-03ca"

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

        # 其他保持不变
        self.max_tokens = 384
        self.temperature = 0.1
        self.timeout = 60
        self.max_retries = 3
        self.base_wait = 1.5

    def _call_once(self, prompt: str) -> str:
        time.sleep(0.5)  # 轻微降频，避免触发限流
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an expert in extractive question answering. Follow the user's instructions precisely."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=False,
            extra_body={"enable_thinking": False},
            timeout=self.timeout,
        )
        return resp.choices[0].message.content.strip()

    def generate(self, question: str, passages: List[str]) -> str:
        prompt = _format_prompt(question, passages)

        for attempt in range(self.max_retries):
            try:
                ans = self._call_once(prompt)
                return clean_short_answer(ans)
            except BadRequestError as e:
                print(f"[BadRequest] {e}")        # 例如 prompt 过长/参数不被支持
                return "无法从给定上下文确定答案"
            except RateLimitError as e:
                wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                print(f"[RateLimit] {e}; retry in {wait:.1f}s")
                time.sleep(wait)
            except APIError as e:
                wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                print(f"[APIError 5xx] {e}; retry in {wait:.1f}s")
                time.sleep(wait)
            except Exception as e:
                wait = self.base_wait * (2 ** attempt) + 0.5 * attempt
                print(f"[Unknown] {e}; retry in {wait:.1f}s")
                time.sleep(wait)

        return "无法从给定上下文确定答案"