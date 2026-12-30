<h1 align="center">
✨ LawThinker: A Deep Research Legal Agent <br/>
in Dynamic Environments
</h1>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)](https://www.python.org/downloads/release/python-3100/)
<br/>
**If you find our work useful, please ⭐ star this repository for the latest updates.**

</div>

## 🎥 Demo
https://github.com/user-attachments/assets/8582c18e-b631-4fae-94c0-d957111752f7

https://github.com/user-attachments/assets/f50823a6-0cc3-41bb-a2d3-6069b429b558


## 💡 Overview
Legal reasoning requires not only correct outcomes but also procedurally compliant reasoning processes. However, existing methods lack mechanisms to verify intermediate reasoning steps, allowing errors such as inapplicable statute citations to propagate undetected through the reasoning chain. To address this, we propose **LawThinker**, an autonomous legal research agent that adopts an Explore-Verify-Memorize strategy for dynamic judicial environments. The core idea is to enforce verification as an atomic operation after every knowledge exploration step. A DeepVerifier module examines each retrieval result along three dimensions of knowledge accuracy, fact-law relevance, and procedural compliance, with a memory module for cross-round knowledge reuse in long-horizon tasks. Experiments on the dynamic benchmark J1-EVAL show that LawThinker achieves an overall score of 63.2, outperforming workflow-based methods by 13.6 points on average, with particularly strong improvements on process-oriented metrics. Evaluations on five static benchmarks across Chinese, U.S., and Japanese jurisdictions further confirm its generalization capability.

## 🧩 Method
We propose **LawThinker**, an autonomous legal research agent designed for dynamic judicial environments. LawThinker adopts an **Explore-Verify-Memorize** strategy that integrates iterative knowledge exploration with explicit verification throughout the reasoning process. When encountering knowledge gaps, the agent autonomously retrieves relevant legal provisions, cases, and procedural rules from external knowledge bases. Each retrieval is immediately followed by a **DeepVerifier** module, which examines the accuracy of the retrieved content, its relevance to the case facts, and whether its use conforms to legal procedures. The structured verification results are fed back into the reasoning chain, allowing the agent to correct errors before they propagate to subsequent steps. To support long-horizon interactive tasks, a memory module persistently stores validated legal knowledge and key case context, enabling the agent to reuse verified information across multiple reasoning turns. 
  
<p align="center">
  <img src="figures/pipeline.png" width="95%" />
</p>

## 🧩 Tools
We design 15 legal tools spanning exploration, verification, and memorization, enabling the agent to navigate the legal knowledge space, validate intermediate reasoning steps, and reuse verified information across long-horizon tasks.

<p align="center">
  <img src="figures/tool.png" width="95%" />
</p>

## 🔧 Installation
### Environment Setup
```bash
# Create conda environment
conda create -n j1 python=3.10
conda activate j1

# Install requirements
pip install -r requirements.txt
```

## 📦 Data & Knowledge Base Preparation

### 1. Dynamic Benchmark Dataset (`J1-EVAL`)
Download the [J1-EVAL Dataset](https://huggingface.co/datasets/CimoInkPool/J1-Eval_Dataset) and place the 6 scenario JSONL files under `./src/data/case/`:
```text
src/data/case/
├── J1-Eval_KQ.jsonl
├── J1-Eval_LC.jsonl
├── J1-Eval_CD.jsonl
├── J1-Eval_DD.jsonl
├── J1-Eval_CI.jsonl
└── J1-Eval_CR.jsonl
```

### 2. Statute & Criminal Charge Dense Embeddings (`BAAI/bge-m3`)
The raw statute database (`src/data/knowledge/law/law.json`), Criminal Law provisions (`src/data/knowledge/crime/laws.txt`), charge hierarchy (`src/data/knowledge/crime/crime_list`), charge-article mapping (`src/data/knowledge/check/crime_law_dict.json`), document templates (`src/data/knowledge/template/`), and court procedural checklists (`src/data/knowledge/procedure/`) are included directly in this repository.

Generate the dense BGE-M3 embedding matrices (`.npy`) once before running inference:
```bash
python scripts/build_knowledge_embeddings.py --bge-model BAAI/bge-m3
```
*(You may also set `BGE_MODEL_PATH=/path/to/local/BAAI_bge-m3` to use a local checkpoint.)*

### 3. Case Retrieval Corpus Format & FAISS Index Construction (`CSITFun/SAILER_zh`)
LawThinker's `case_retrieval` tool queries two structure-aware legal case FAISS indices (`minshi` for civil judgments and `xingshi` for criminal judgments) stored under `CASE_KB_ROOT` (defaults to `./src/data/knowledge/case`).

#### Input Corpus Format (`JSONL`)
Prepare two UTF-8 JSONL files — `minshi.jsonl` (civil cases) and `xingshi.jsonl` (criminal cases) — where **each line is a JSON object with `case_name` and `content` fields**:
```json
{"case_name": "王某与李某民间借贷纠纷一审民事判决书", "content": "原告王某依据借条及银行转账凭证诉请被告李某偿还借款本金10万元及逾期利息。本院认为……依照《中华人民共和国民法典》第六百七十五条判决如下……"}
{"case_name": "陈某盗窃罪一审刑事判决书", "content": "公诉机关指控被告人陈某秘密窃取他人财物……本院认为，被告人陈某构成盗窃罪，依照《中华人民共和国刑法》第二百六十四条判处……"}
```

#### Build FAISS Indices
Use the provided script `scripts/build_case_index.py` to encode the JSONL corpora with `CSITFun/SAILER_zh` (`[CLS]` pooling + L2 normalization + `faiss.IndexFlatIP`) and produce `minshi.faiss`, `minshi.meta.jsonl`, `xingshi.faiss`, and `xingshi.meta.jsonl`:

```bash
# Option A: Build indices from your full civil and criminal JSONL corpora
python scripts/build_case_index.py \
    --civil-corpus ./src/data/knowledge/case/minshi.jsonl \
    --criminal-corpus ./src/data/knowledge/case/xingshi.jsonl \
    --output-dir ./src/data/knowledge/case \
    --encoder CSITFun/SAILER_zh

# Option B: Generate a minimal sample corpus & FAISS index to verify your environment
python scripts/build_case_index.py --create-sample --encoder CSITFun/SAILER_zh
```
*(Optional environment variables: `CASE_KB_ROOT` overrides `./src/data/knowledge/case`; `SAILER_MODEL_PATH` overrides `CSITFun/SAILER_zh`.)*

## 🏃 Quick Start

### 1. Model Inference
Serve `Qwen3-32B` (or another OpenAI-compatible vLLM / API endpoint) and run all 6 dynamic judicial scenarios in `J1-EVAL`:
```bash
export VLLM_BASE_URL="http://127.0.0.1:8000/v1"
export VLLM_API_KEY="EMPTY"
export VLLM_QWEN3_32B_MODEL="Qwen3-32B"

bash src/run_J1-ENVS.sh
```

### 2. Evaluation
Evaluate the generated multi-turn dialogue trajectories across all 6 scenarios (requires an OpenAI-compatible `gpt-4o` judge endpoint):
```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional custom endpoint
export EVAL_JUDGE_MODEL="gpt-4o-2024-11-20"           # optional judge model override

bash src/run_J1-Eval.sh
```

## 📄 License

This project is released under the [MIT License](LICENSE).
