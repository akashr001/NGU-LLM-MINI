# ============================================
# NGU LLM MINI - CODE MODEL (Advanced Version)
# Built in Tamil Nadu 🇮🇳
# ============================================

!pip install transformers -q
!git clone https://github.com/python/cpython.git

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import time
from transformers import GPT2Tokenizer

# ============================================
# CONFIG
# ============================================

batch_size = 8
block_size = 128
max_iters = 3000
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'

n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.1

# ============================================
# LOAD MULTI-FILE DATA
# ============================================

text = ""

for root, dirs, files in os.walk("cpython"):
    for file in files:
        if file.endswith(".py"):
            try:
                with open(os.path.join(root, file), "r", encoding="utf-8", errors="ignore") as f:
                    text += f.read() + "\n\n"
            except:
                pass

# limit dataset to avoid OOM
text = text[:5_000_000]

print("Dataset size:", len(text))

# ============================================
# TOKENIZER
# ============================================

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

encoded = tokenizer(text, return_tensors="pt")["input_ids"][0]
vocab_size = tokenizer.vocab_size

data = encoded

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    dataset = train_data if split == 'train' else val_data
    ix = torch.randint(len(dataset) - block_size, (batch_size,))
    x = torch.stack([dataset[i:i+block_size] for i in ix])
    y = torch.stack([dataset[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# ============================================
# MODEL
# ============================================

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention()
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        logits = logits.view(B*T, C)
        targets = targets.view(B*T)
        loss = F.cross_entropy(logits, targets)
        return logits, loss

# ============================================
# TRAIN + VALIDATION
# ============================================

model = GPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

@torch.no_grad()
def evaluate():
    model.eval()
    losses = []
    for _ in range(50):
        xb, yb = get_batch("val")
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    val_loss = sum(losses) / len(losses)
    perplexity = math.exp(val_loss)
    return val_loss, perplexity

print("Total Parameters:",
      sum(p.numel() for p in model.parameters()) / 1e6,
      "Million")

start_time = time.time()

for step in range(max_iters):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 500 == 0:
        val_loss, perplexity = evaluate()
        print(f"Step {step}")
        print(f"Train Loss: {loss.item():.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Perplexity: {perplexity:.2f}")
        print("-" * 40)

print("Training Time (minutes):", (time.time()-start_time)/60)

# ============================================
# GENERATION WITH TEMPERATURE + TOP-K
# ============================================

def generate(prompt, max_new_tokens=100, temperature=1.0, top_k=50):
    model.eval()
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    idx = input_ids

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        # Top-k filtering
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('Inf')

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        idx = torch.cat((idx, next_token), dim=1)

    return tokenizer.decode(idx[0], skip_special_tokens=True)

# ============================================
# REAL-TIME TEST
# ============================================

prompt = "def calculate_sum(a, b):"
print("INPUT:\n", prompt)
print("\nOUTPUT (temperature=0.7):\n")
print(generate(prompt, temperature=0.7))

print("\nOUTPUT (temperature=1.3):\n")
print(generate(prompt, temperature=1.3))
