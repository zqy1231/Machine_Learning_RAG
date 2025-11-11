# create_dataset.py
import json
from typing import List
import os

# ==============================================================================
# Part 1: Logic adapted from Reference Code 1 (src/generator.py)
# 这部分定义了 User Prompt 的格式
# ==============================================================================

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
    """使用模板和提供的上下文/问题来格式化 User Prompt"""
    evidence = "\n".join([f"{i + 1}) {p}" for i, p in enumerate(passages)])
    return PROMPT_TEMPLATE.format(question=question, evidence=evidence)

# System Prompt 的内容是固定的, 来自参考代码1的 _call_once 函数
SYSTEM_PROMPT_CONTENT = "You are an expert in extractive question answering. Follow the user's instructions precisely."


# ==============================================================================
# Part 2: Main script logic to build the dataset
# 这部分是构建数据集的核心逻辑
# ==============================================================================

def create_dataset_from_squad(input_file_path: str, output_file_path: str):
    """
    读取 SQuAD v1.1 格式的文件, 并为模型微调创建一个 JSONL 数据集。

    Args:
        input_file_path (str): SQuAD v1.1 JSON 数据集文件的路径。
        output_file_path (str): 输出的 .jsonl 文件的路径。
    """
    print(f"正在从 '{input_file_path}' 创建数据集...")

    if not os.path.exists(input_file_path):
        print(f"错误: 在 '{input_file_path}' 找不到输入文件。")
        print("请确保 SQuAD 数据文件与此脚本位于同一目录中。")
        return

    record_count = 0
    try:
        with open(input_file_path, 'r', encoding='utf-8') as infile, \
             open(output_file_path, 'w', encoding='utf-8') as outfile:

            squad_data = json.load(infile)

            for article in squad_data['data']:
                for paragraph in article['paragraphs']:
                    context = paragraph['context']

                    for qa in paragraph['qas']:
                        question = qa['question']

                        # 如果问题没有答案，则跳过
                        if not qa.get('answers'):
                            continue

                        # 将标准答案作为 Assistant 的回复内容
                        # 这里我们简单地使用第一个标准答案
                        assistant_content = qa['answers'][0]['text']

                        # 使用参考代码1的逻辑格式化 User Prompt
                        # 注意: SQuAD 的 context 是单个字符串, 我们将其包装在列表中
                        user_content = _format_prompt(question, [context])

                        # 构建当前记录的 JSON 对象
                        record = {
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT_CONTENT},
                                {"role": "user", "content": user_content},
                                {"role": "assistant", "content": assistant_content}
                            ]
                        }

                        # 将 JSON 对象作为一行写入输出文件
                        outfile.write(json.dumps(record, ensure_ascii=False) + '\n')
                        record_count += 1

        print(f"成功创建 '{output_file_path}'，共包含 {record_count} 条记录。🎉")

    except json.JSONDecodeError:
        print(f"错误: 输入文件 '{input_file_path}' 不是有效的 JSON 格式。")
    except Exception as e:
        print(f"发生未知错误: {e}")


# ==============================================================================
# Part 3: Running the script
# ==============================================================================

if __name__ == '__main__':
    # **重要**: 你需要提供一个 SQuAD v1.1 格式的数据集文件。
    # 例如, 你可以从这里下载开发集:
    # https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
    # 下载后，将其重命名为 "dev-v1.1.json" 并与此脚本放在同一个文件夹下。

    INPUT_SQUAD_FILE = "dev-v1.1-528.json"
    OUTPUT_JSONL_FILE = "finetuning_dataset.jsonl"

    create_dataset_from_squad(INPUT_SQUAD_FILE, OUTPUT_JSONL_FILE)