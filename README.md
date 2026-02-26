# 🚀 NGU LLM Mini - Code Model  
### Built in Tamil Nadu 🇮🇳

NGU LLM Mini is a lightweight GPT-style transformer model trained from scratch on the CPython codebase to generate Python code.  
This project demonstrates how to build, train, and evaluate a decoder-only transformer using PyTorch.

---

## 📌 Features

- 🔥 Custom GPT-style architecture (decoder-only transformer)
- 🧠 Multi-Head Self Attention
- 📚 Trained on real-world Python source code (CPython repo)
- 📊 Validation loss + Perplexity tracking
- 🎛️ Temperature & Top-K sampling for generation
- ⚡ Runs on GPU (if available)

---

## 🏗️ Model Architecture

- Embedding Size: `384`
- Attention Heads: `6`
- Transformer Layers: `6`
- Block Size (Context Length): `128`
- Dropout: `0.1`
- Optimizer: `AdamW`
- Loss Function: `CrossEntropy`

Weight tying is used between token embeddings and output projection layer.

---

## 📂 Dataset

The model is trained on:

- Python files (`.py`) from the official CPython repository  
- Dataset truncated to 5M characters to avoid OOM

Source:
https://github.com/python/cpython

---

## ⚙️ Installation

```bash
pip install torch transformers
git clone https://github.com/python/cpython.git
