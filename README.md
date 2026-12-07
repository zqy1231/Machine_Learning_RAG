# 机器学习RAG问答系统

这是一个基于检索增强生成(RAG)的问答系统，使用SQuAD v1.1数据集进行训练和评估。

## 📋 项目结构

```
Machine_Learning_RAG/
├── src/                     # 核心代码模块
│   ├── __init__.py         
│   ├── build_kb.py         # 知识库构建模块
│   ├── retriever.py        # 密集检索器(FAISS + SentenceTransformers)
│   ├── generator.py        # 文本生成器(阿里云DashScope API)
│   ├── rag.py             # RAG流水线主模块
│   └── utils.py           # 工具函数(MMR重排、文本处理等)
├── data/                   # 数据目录(可选)
├── index/                  # FAISS向量索引目录
│   ├── faiss.index        # FAISS索引文件
│   ├── chunks.jsonl       # 文本块数据
│   └── embeddings.npy     # 嵌入向量矩阵
├── dev-v1.1.json          # SQuAD v1.1完整验证集
├── dev-v1.1-528.json      # SQuAD v1.1小样本验证集(528条)
├── run_my_rag.py          # RAG推理主程序
├── evaluate-v1.1.py       # 评估脚本
└── README.md              # 项目文档
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 基础依赖包
pip install torch sentence-transformers faiss-cpu openai numpy tqdm

# 如果您有NVIDIA GPU，建议安装GPU版本以获得更好性能:
pip install faiss-gpu
# 或者安装支持CUDA的PyTorch版本:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. 环境变量配置

创建 `.env` 文件或设置环境变量：

```bash
# 硅基流动配置
export API_KEY="<your-siliconflow-api-key>"  # 使用自己新建的密钥，不要提交到 Git
export BASE_URL="https://api.siliconflow.cn/v1"
export MODEL="Qwen/Qwen2.5-7B-Instruct"  # 或其他支持的模型

# 检索模型配置(可选)
export RETRIEVER_MODEL="BAAI/bge-large-en-v1.5"
```

### 3. 数据准备

确保项目根目录有SQuAD数据文件：
- `dev-v1.1.json`: 完整验证集
- `dev-v1.1-528.json`: 小样本验证集

### 4. 运行流程

#### Step 1: 构建知识库索引

```bash
# 构建完整数据集索引(使用GPU加速)
python -m src.build_kb --dev_file dev-v1.1.json --index_dir index_full --device cuda

# 构建小样本索引(推荐用于快速测试)
python -m src.build_kb --dev_file dev-v1.1-528.json --index_dir index_528 --device cuda

# 如果没有GPU，可以使用CPU模式
python -m src.build_kb --dev_file dev-v1.1-528.json --index_dir index_528 --device cpu
```

**构建参数说明：**
- `--chunk_size`: 文本块大小(默认256字符)
- `--overlap`: 重叠字符数(默认50字符)
- `--retriever_model`: 嵌入模型名称(默认: BAAI/bge-large-en-v1.5)
- `--device`: 计算设备，cuda/cpu/auto(默认: cuda)

#### Step 2: 运行RAG推理

```bash
#macos
python run_my_rag.py --device mps

# 小样本推理(推荐用于快速测试, 使用GPU加速)
python run_my_rag.py --dev_file dev-v1.1-528.json --pred_file predictions_528.json --index_dir index_528 --device cuda --top_k 8

# 完整数据集推理
python run_my_rag.py --dev_file dev-v1.1.json --pred_file predictions_full.json --index_dir index_full --device cuda --top_k 8

# 如果没有GPU，使用CPU模式
python run_my_rag.py --dev_file dev-v1.1-528.json --pred_file predictions_528.json --index_dir index_528 --device cpu --top_k 8
```

**推理参数说明：**
- `--top_k`: 检索文档数量(建议6-10)
- `--retriever_model`: 检索模型名称
- `--device`: 计算设备，cuda/cpu/auto(默认: auto)
- `--max_new_tokens`: 生成最大token数

#### Step 3: 评估结果

```bash
# 评估小样本结果
python evaluate-v1.1.py dev-v1.1-528.json predictions_528.json

# 评估完整结果
python evaluate-v1.1.py dev-v1.1.json predictions_full.json
```

## ⚙️ 核心组件详解

### 1. 知识库构建 (build_kb.py)

- **文本分块**: 使用基于句子的滑动窗口分块
- **嵌入编码**: SentenceTransformers生成语义向量
- **索引构建**: FAISS IndexFlatIP进行余弦相似度检索
- **数据存储**: chunks.jsonl存储文本，embeddings.npy存储向量

### 2. 密集检索器 (retriever.py)

- **模型**: BAAI/bge-large-en-v1.5 (高性能嵌入模型)
- **检索策略**: FAISS相似度搜索 + MMR多样性重排
- **MMR参数**: lambda_mult=0.6 (平衡相关性和多样性)

### 3. 文本生成器 (generator.py)

- **API**: 阿里云DashScope兼容OpenAI接口
- **模型**: qwen3-8b (默认)
- **生成配置**: 
  - temperature=0.1 (轻微创造性)
  - max_tokens=384 (充足答案长度)
  - 指数退避重试机制

### 4. RAG流水线 (rag.py)

整合检索和生成，核心流程：
1. 问题编码和相似性检索
2. MMR重排序提升多样性
3. 上下文拼接(每段800字符)
4. 生成式问答

## 🎯 性能优化建议

### 检索优化
1. **更强嵌入模型**: 
   ```bash
   # 替换为更强的多语言模型
   --retriever_model "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
   ```

2. **调整检索参数**:
   ```bash
   --top_k 8  # 增加检索文档数
   ```

3. **优化分块策略**:
   ```bash
   --chunk_size 500 --overlap 100  # 更大块和重叠
   ```

### 生成优化
1. **模型升级**: 使用qwen-turbo或qwen-plus
2. **温度调整**: 根据任务调整创造性
3. **提示词工程**: 优化PROMPT_TEMPLATE

### 索引优化
1. **重建索引**: 参数修改后需重新构建
2. **分离索引**: 不同数据集使用独立索引目录

## 🐛 常见问题

### 1. 索引不匹配错误
**问题**: 切换数据集后检索结果异常
**解决**: 使用不同索引目录:
```bash
mkdir index_528 index_full
# 分别构建索引
```

### 2. API调用失败
**问题**: API key无效或配额用尽
**解决**: 检查环境变量和API配额

### 3. 内存不足
**问题**: FAISS索引加载失败或GPU内存不足
**解决**: 
- 减少batch_size参数
- 使用CPU模式: `--device cpu`
- 使用更小的嵌入模型

### 4. 编码错误
**问题**: Windows系统中文显示异常
**解决**: 
```bash
python -X utf8 your_script.py
```

## 🔧 进阶配置

### 自定义嵌入模型
```python
# 在retriever.py中替换模型，支持GPU加速
model = SentenceTransformer("your-custom-model", device="cuda")
```

### 自定义生成器
通过环境变量配置，不需要修改 Python 源代码：

- 硅基流动或阿里云 DashScope：设置 `API_KEY`、`BASE_URL` 和 `MODEL`，三者应属于同一服务。
- `generatorv2.py`：连接 NVIDIA 时设置对应的 `API_KEY`、`BASE_URL` 和 `MODEL`；默认的本地 Ollama 不需要 `API_KEY`。