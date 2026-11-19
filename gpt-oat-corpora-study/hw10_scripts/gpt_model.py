# Author: Ryan Kamp
# Affiliation: Department of Computer Science, University of Cincinnati
# Location: Cincinnati, OH, USA
# GitHub: https://github.com/ryanjosephkamp
# Course: CS6078 Generative AI
# Assignment: Assignment 10 – GPT from Scratch
# Date: March 7, 2026
# gpt_model.py

"""Parameterized GPT model based on GA12A.py for the parametric study."""

import time
import os
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
from tqdm import tqdm


@dataclass
class GPTConfig:
    """Configuration for the GPT model and training."""
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    batch_size: int = 32
    block_size: int = 64
    vocab_size: int = 50304
    max_iters: int = 1000
    learning_rate: float = 1e-3
    eval_interval: int = 50
    device: str = "auto"

    def to_dict(self):
        return asdict(self)

    def get_device(self):
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with parameterized dimensions."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.n_embd = n_embd
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    """Feed-forward network with parameterized dimensions."""

    def __init__(self, n_embd):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """Transformer block with parameterized attention and MLP."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_embd = n_embd
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.mlp = MLP(n_embd)

    def forward(self, x):
        x = x + self.attn(F.layer_norm(x, (self.n_embd,)))
        x = x + self.mlp(F.layer_norm(x, (self.n_embd,)))
        return x


class GPT(nn.Module):
    """GPT model with configurable architecture."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config.n_embd, config.n_head) for _ in range(config.n_layer)]),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

    def forward(self, idx, targets=None):
        b, t = idx.size()
        device = idx.device
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = F.layer_norm(x, (self.config.n_embd,))

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


def prepare_data(text_path):
    """Load and tokenize a text file. Returns (token_array, encoder)."""
    with open(text_path, "r", encoding="utf-8") as f:
        data = f.read()
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(data)
    token_array = np.array(ids, dtype=np.uint16)
    return token_array, enc, data


def get_batch(data, batch_size, block_size, device):
    """Sample a random batch from the tokenized data."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def train_gpt(config, data, verbose=True):
    """Train a GPT model with the given configuration.

    Args:
        config: GPTConfig instance
        data: numpy array of token IDs
        verbose: whether to print progress

    Returns:
        dict with keys: loss_history, final_loss, perplexity, training_time,
                        model, param_count, config
    """
    device = config.get_device()
    model = GPT(config).to(device)
    param_count = model.count_parameters()

    if verbose:
        print(f"  Model parameters: {param_count:,}")
        print(f"  Device: {device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    loss_history = []
    start_time = time.time()

    iterator = range(config.max_iters)
    if verbose:
        iterator = tqdm(iterator, desc="  Training", unit="iter", leave=True)

    for i in iterator:
        X, Y = get_batch(data, config.batch_size, config.block_size, device)
        _, loss = model(X, Y)

        if i % config.eval_interval == 0:
            loss_val = loss.item()
            loss_history.append((i, loss_val))
            if verbose and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(loss=f"{loss_val:.4f}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Record final loss
    with torch.no_grad():
        X, Y = get_batch(data, config.batch_size, config.block_size, device)
        _, final_loss_tensor = model(X, Y)
        final_loss = final_loss_tensor.item()

    training_time = time.time() - start_time
    perplexity = np.exp(final_loss)

    model.eval()

    return {
        "loss_history": loss_history,
        "final_loss": final_loss,
        "perplexity": perplexity,
        "training_time": training_time,
        "model": model,
        "param_count": param_count,
        "config": config.to_dict(),
    }


def generate_text(model, prompt, enc, max_tokens, block_size, device):
    """Generate text from a trained model given a prompt string."""
    model.eval()
    start_ids = enc.encode_ordinary(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        y = model.generate(x, max_tokens)
    return enc.decode(y[0].tolist())


def compute_text_metrics(text):
    """Compute quality metrics for generated text.

    Returns:
        dict with vocab_diversity, repetition_rate, avg_word_length, total_words
    """
    words = text.split()
    total_words = len(words)
    if total_words == 0:
        return {
            "vocab_diversity": 0.0,
            "repetition_rate": 0.0,
            "avg_word_length": 0.0,
            "total_words": 0,
        }

    unique_words = len(set(words))
    vocab_diversity = unique_words / total_words

    # Compute 4-gram repetition rate
    if total_words >= 4:
        ngrams = [tuple(words[i:i + 4]) for i in range(total_words - 3)]
        unique_ngrams = len(set(ngrams))
        repetition_rate = 1.0 - (unique_ngrams / len(ngrams))
    else:
        repetition_rate = 0.0

    avg_word_length = np.mean([len(w) for w in words])

    return {
        "vocab_diversity": round(vocab_diversity, 4),
        "repetition_rate": round(repetition_rate, 4),
        "avg_word_length": round(avg_word_length, 2),
        "total_words": total_words,
    }


def save_model(model, config, filepath):
    """Save a trained model and its configuration."""
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config.to_dict() if hasattr(config, "to_dict") else config,
    }, filepath)


def load_model(filepath, device="cpu"):
    """Load a saved model."""
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config
