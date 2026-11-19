"""
Rerun of the RAG parametric sweep with prompts that fit the generator's
context window, answers with room to finish, fixed seeds, and per-answer
stop reasons.

What stays the same as hw11_scripts/: the three documents, the PDF loader
and recursive character splitter, the retriever (BAAI/bge-small-en-v1.5,
cosine similarity, top k), the system prompt and prompt format, the three
queries, the generator (HuggingFaceTB/SmolLM-135M-Instruct in bfloat16), the
decoding settings the text-generation pipeline applied (sampling with
temperature 0.7, top_k 50, top_p 1.0), and the sweep grid. The grid, queries,
and system prompt are read from hw11_scripts/ and checked at start.

What changes:
  * Packing. Retrieved chunks are added to the prompt in rank order until the
    next one would leave less than the answer budget in the generator's
    context window (2,048 tokens). Every answer records how many chunks were
    kept and dropped and the final prompt length in tokens, as well as the
    length the prompt would have had with every retrieved chunk.
  * Answer budget. The top_k, chunk_size, and chunk_overlap sweeps give each
    answer --answer-cap new tokens (default 768) instead of 300; the
    max_new_tokens sweep keeps 50 to 500 and adds the cap.
  * Seeds. Each answer is sampled after torch.manual_seed(seed), where the
    seed is derived from the unit's name and logged.
  * Stop reasons. Each answer records its generated token ids, its token
    count, and whether it ended at the end-of-text token or at the budget.
  * Saved retrieval. Each answer records the retrieved chunk indices, scores,
    and texts.

Units: one answer each (document, sweep, value, query, seed), written to
units/<seed>/<document>/<sweep>=<value>/q<i>.json via a temporary file and a
rename, and skipped on restart when the file exists. DONE.json is written when
every unit is done, with units.csv (one row per answer, no texts) and
original_rows.csv (the logged March rows with their exact prompt lengths and
answer token counts).

Usage on a GPU machine:
    python hw11_rerun/rerun.py --out $RESULTS/rag-rerun --device cuda --texts ~/rag-texts
Smoke test (CPU, tiny randomly initialized models, no downloads):
    python hw11_rerun/rerun.py --smoke --out /tmp/rag-smoke --device cpu --texts hw11_texts
"""

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# ── Fixed inputs ───────────────────────────────────────────────────────────

GENERATOR = {
    "repo_id": "HuggingFaceTB/SmolLM-135M-Instruct",
    # September 4, 2024: the revision current in March 2026 (its
    # generation_config.json is 156 bytes, as the Colab log shows).
    "revision": "fcc320f490e08fdb4b99d935b2c58d40bf35b0d0",
    "files": {
        "config.json": 723,
        "generation_config.json": 156,
        "model.safetensors": 269060552,
        "special_tokens_map.json": 565,
        "tokenizer.json": 2104556,
        "tokenizer_config.json": 3590,
    },
    "sha256": {
        "model.safetensors": "c1464c9ebccc6fb497aa4ccc8d74d29b33f9a9eddc4638a4575719357f532f2d",
        "generation_config.json": "42d3ca95148e3caf72ca9765f96319a92ee080596274d4d14a313e443cd69fcc",
    },
}
EMBEDDER = {
    "repo_id": "BAAI/bge-small-en-v1.5",
    "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "files": {
        "modules.json": 349,
        "config_sentence_transformers.json": 124,
        "sentence_bert_config.json": 52,
        "1_Pooling/config.json": 190,
        "config.json": 743,
        "model.safetensors": 133466304,
        "tokenizer.json": 711396,
        "tokenizer_config.json": 366,
        "special_tokens_map.json": 125,
        "vocab.txt": 231508,
    },
    "sha256": {
        "model.safetensors": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    },
}
DOCUMENTS = {
    "The-AI-Act": ("The-AI-Act.pdf", "ab5622444fdf788fd64bdb7305b38017eed5741ef5fa88f7534a6cd6485b1d18"),
    "AIA-Trilogue-Coreper": ("AIA-Trilogue-Coreper.pdf", "85b17a7fa0bdfdde74748a26e98b5573623e5e25c03073210f734d1d16986880"),
    "Foundation_Models_EU_AI_Act_arxiv_2310.13625": (
        "Foundation_Models_EU_AI_Act_arxiv_2310.13625.pdf",
        "fe49b47e402852daf4d7d5351c09999d0523f1a459787dd33381fea80566a071"),
}
# The decoding settings the transformers 5.3 text-generation pipeline applied to
# this model (its pipeline defaults; the model's generation config sets none).
DECODING = {"do_sample": True, "temperature": 0.7, "top_k": 50, "top_p": 1.0}
ORIGINAL_RUNS = {
    "colab": "hw11_experiments/full_exp_colab/exp_20260314_184951",
    "local": "hw11_experiments/full_exp_local/exp_20260314_131339",
}

# Smoke test: tiny models, first pages only, small context window and budgets.
SMOKE = {"pages": 12, "window": 1024, "answer_cap": 48, "max_new_tokens": [5, 10, 20, 30, 40], "seeds": 2}


# ── Grid, queries, and prompt read from the original code ───────────────────

def _literal(path, name, cls=None):
    tree = ast.parse(Path(path).read_text())
    nodes = tree.body
    if cls is not None:
        nodes = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
    for node in nodes:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def original_design():
    runner = ROOT / "hw11_scripts/experiment_runner.py"
    return {
        "queries": _literal(runner, "QUERIES"),
        "sweep": _literal(runner, "SWEEP_CONFIG"),
        "baseline": _literal(runner, "BASELINE_CONFIG"),
        "system_prompt": _literal(ROOT / "hw11_scripts/rag_pipeline.py", "SYSTEM_PROMPT", cls="RAGPipeline"),
    }


def build_grid(design, answer_cap, max_new_tokens_values):
    """Units in order: seed, document, sweep, value, query (as the original loops)."""
    base = dict(design["baseline"])
    base["max_new_tokens"] = answer_cap
    sweeps = dict(design["sweep"])
    sweeps["max_new_tokens"] = sorted(set(max_new_tokens_values) | {answer_cap})
    settings = []
    for sweep, values in sweeps.items():
        for v in values:
            s = dict(base)
            s[sweep] = v
            settings.append((sweep, v, s))
    return settings


def unit_seed(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big") & 0x7FFFFFFF


# ── Environment and files ──────────────────────────────────────────────────

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions():
    out = {"python": platform.python_version(), "torch": torch.__version__}
    for p in ["transformers", "sentence-transformers", "tokenizers", "huggingface-hub", "safetensors",
              "pypdf", "langchain-community", "langchain-text-splitters", "langchain-core", "numpy",
              "jinja2", "accelerate"]:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def git_state():
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def gpu_info(device):
    info = {"device": device}
    if device == "cuda" and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(name=p.name, capability=f"{p.major}.{p.minor}", memory_gb=round(p.total_memory / 1e9, 1),
                    torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            info["nvidia_smi"] = q.stdout.strip()
            q = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20)
            info["driver_cuda"] = next((ln.split("CUDA Version:")[1].split("|")[0].strip()
                                        for ln in q.stdout.splitlines() if "CUDA Version:" in ln), None)
        except Exception as exc:
            info["nvidia_smi"] = f"unavailable: {exc}"
    else:
        info.update(name=platform.processor() or platform.machine(), threads=torch.get_num_threads())
    return info


def fetch_model(spec):
    """Download the pinned files into $HF_HOME, then check sizes and hashes."""
    from huggingface_hub import snapshot_download
    patterns = list(spec["files"])
    try:
        path = Path(snapshot_download(spec["repo_id"], revision=spec["revision"], allow_patterns=patterns,
                                      local_files_only=True))
        missing = [f for f in patterns if not (path / f).exists()]
        if missing:
            raise FileNotFoundError(missing)
    except Exception:
        path = Path(snapshot_download(spec["repo_id"], revision=spec["revision"], allow_patterns=patterns))
    hashes = {}
    for name, size in spec["files"].items():
        actual = (path / name).stat().st_size
        if actual != size:
            raise RuntimeError(f"{spec['repo_id']}/{name}: {actual} bytes, expected {size}")
        if name in spec["sha256"]:
            hashes[name] = sha256(path / name)
            if hashes[name] != spec["sha256"][name]:
                raise RuntimeError(f"{spec['repo_id']}/{name}: sha256 {hashes[name]}, expected {spec['sha256'][name]}")
    return path, {"repo_id": spec["repo_id"], "revision": spec["revision"], "path": str(path),
                  "bytes": sum(spec["files"].values()), "sha256": hashes}


def find_documents(texts_dir, smoke):
    docs = {}
    for label, (fname, digest) in DOCUMENTS.items():
        p = Path(texts_dir) / fname
        if not p.exists():
            if smoke:
                continue
            raise FileNotFoundError(f"{p} is missing; all three PDFs are needed")
        actual = sha256(p)
        if actual != digest and not smoke:
            raise RuntimeError(f"{p}: sha256 {actual}, expected {digest}")
        docs[label] = {"path": str(p), "sha256": actual, "matches": actual == digest}
    if not docs:
        raise FileNotFoundError(f"no study PDFs in {texts_dir}")
    return docs


# ── Smoke-test models (randomly initialized, built locally) ─────────────────

CHAT_TEMPLATE = (
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
    "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def build_smoke_models(folder, texts, window):
    """A tiny Llama generator with a ChatML tokenizer and a tiny BERT embedder, both
    trained or initialized from the documents' text, so the smoke test needs no downloads."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import (BertConfig, BertModel, BertTokenizerFast, LlamaConfig, LlamaForCausalLM,
                              PreTrainedTokenizerFast)
    from sentence_transformers import SentenceTransformer, models as st_models

    folder = Path(folder)
    gen_dir, emb_dir = folder / "generator", folder / "embedder"
    if (gen_dir / "config.json").exists() and (emb_dir / "modules.json").exists():
        return gen_dir, emb_dir
    torch.manual_seed(0)

    # Generator tokenizer: byte-level BPE with the model's special tokens.
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    bpe.post_processor = processors.ByteLevel(trim_offsets=False)
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=1024, special_tokens=specials,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    gtok = PreTrainedTokenizerFast(tokenizer_object=bpe, bos_token="<|im_start|>", eos_token="<|im_end|>",
                                   pad_token="<|im_end|>", unk_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>"],
                                   model_max_length=window)
    gtok.chat_template = CHAT_TEMPLATE
    gtok.save_pretrained(gen_dir)
    eos = gtok.convert_tokens_to_ids("<|im_end|>")
    cfg = LlamaConfig(vocab_size=len(gtok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=window,
                      bos_token_id=gtok.convert_tokens_to_ids("<|im_start|>"), eos_token_id=eos, pad_token_id=eos,
                      tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg)
    with torch.no_grad():
        # Make the end-of-text token likely enough that some answers end before the budget.
        model.lm_head.weight[eos] = model.model.norm.weight.detach() * 0.25
    model.to(torch.bfloat16).save_pretrained(gen_dir)

    # Embedder: tiny BERT, CLS pooling and normalization as in bge-small-en-v1.5.
    # Vocabulary built by sorted counts so that it is the same in every process.
    words, chars = {}, set()
    for t in texts:
        for w in re.findall(r"[a-z0-9]+|[^a-z0-9\s]", t.lower()):
            words[w] = words.get(w, 0) + 1
            chars.update(w)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(chars) + [f"##{c}" for c in sorted(chars)]
    vocab += [w for w, _ in sorted(words.items(), key=lambda x: (-x[1], x[0])) if w not in vocab][:1024]
    wp = Tokenizer(models.WordPiece(vocab={w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    wp.normalizer = normalizers.BertNormalizer(lowercase=True)
    wp.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    wp.decoder = decoders.WordPiece()
    wp.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", wp.token_to_id("[CLS]")), ("[SEP]", wp.token_to_id("[SEP]"))])
    btok = BertTokenizerFast(tokenizer_object=wp, model_max_length=512)
    raw = emb_dir / "raw"
    btok.save_pretrained(raw)
    BertModel(BertConfig(vocab_size=len(btok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=512)).save_pretrained(raw)
    word = st_models.Transformer(str(raw), max_seq_length=512)
    pool = st_models.Pooling(word.get_word_embedding_dimension(), pooling_mode="cls")
    SentenceTransformer(modules=[word, pool, st_models.Normalize()], device="cpu").save(str(emb_dir))
    return gen_dir, emb_dir


# ── Pipeline pieces (the same calls as hw11_scripts/rag_pipeline.py) ──────────

def load_pages(path, max_pages=None):
    from langchain_community.document_loaders import PyPDFLoader
    pages = PyPDFLoader(str(path)).load()
    return pages[:max_pages] if max_pages else pages


def split(pages, size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return [c.page_content for c in RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap).split_documents(pages)]


class Generator:
    def __init__(self, folder, device, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        self.tok = AutoTokenizer.from_pretrained(str(folder))
        # Prompts are measured before packing, so allow over-long ones without the tokenizer's warning.
        self.tokenizer_max_length = self.tok.model_max_length
        self.tok.model_max_length = 10 ** 6
        self.model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=dtype).to(device).eval()
        self.device = device
        self.window = int(self.model.config.max_position_embeddings)
        self.eos = self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos
        self.GenerationConfig = GenerationConfig

    def prompt_ids(self, system_prompt, chunks, query):
        context = "\n".join(chunks)
        user = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt")
        return enc, len(context)

    def generate(self, enc, budget, seed):
        cfg = self.GenerationConfig(max_new_tokens=budget, eos_token_id=self.eos, pad_token_id=self.pad,
                                    **DECODING)
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(input_ids=enc["input_ids"].to(self.device),
                                      attention_mask=enc["attention_mask"].to(self.device), generation_config=cfg)
        if self.device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        new = out[0, enc["input_ids"].shape[1]:].tolist()
        if self.eos in new:
            ids, stop = new[:new.index(self.eos)], "eos"
        else:
            ids, stop = new, ("cap" if len(new) >= budget else "other")
        text = self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return {"answer": text, "answer_token_ids": ids, "answer_tokens": len(ids), "generated_tokens": len(new),
                "stop_reason": stop, "generation_time_sec": round(seconds, 4), "decoding": {**DECODING,
                "max_new_tokens": budget, "eos_token_id": self.eos, "pad_token_id": self.pad}}


# ── Main ─────────────────────────────────────────────────────────────────────

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="results folder")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--texts", default=str(ROOT / "hw11_texts"), help="folder with the three study PDFs")
    ap.add_argument("--answer-cap", type=int, default=768, help="new-token budget outside the max_new_tokens sweep")
    ap.add_argument("--seeds", type=int, default=3, help="answers per setting, each with its own seed")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"],
                    help="generator dtype (bfloat16 is what the original pipeline loaded)")
    ap.add_argument("--smoke", action="store_true", help="tiny random models, first pages, small budgets")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA requested but not available")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc)
    design = original_design()
    cap = SMOKE["answer_cap"] if args.smoke else args.answer_cap
    seeds = SMOKE["seeds"] if args.smoke else args.seeds
    mnt_values = SMOKE["max_new_tokens"] if args.smoke else design["sweep"]["max_new_tokens"]
    settings = build_grid(design, cap, mnt_values)
    docs = find_documents(args.texts, args.smoke)
    max_pages = SMOKE["pages"] if args.smoke else None

    run_config = {"smoke": args.smoke, "answer_cap": cap, "seeds": seeds, "dtype": args.dtype,
                  "decoding": DECODING, "queries": design["queries"], "original_sweep": design["sweep"],
                  "original_baseline": design["baseline"], "system_prompt": design["system_prompt"],
                  "settings": [[s, v] for s, v, _ in settings], "documents": sorted(docs), "max_pages": max_pages}
    cfg_path = out / "run_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != run_config:
            sys.exit(f"{cfg_path} differs from this run's settings; use a new --out folder")
    else:
        write_json(cfg_path, run_config)

    print(f"session {started:%Y%m%dT%H%M%SZ}: device {args.device}, torch {torch.__version__}"
          f"{', smoke test' if args.smoke else ''}", flush=True)
    pages = {label: load_pages(d["path"], max_pages) for label, d in docs.items()}
    if args.smoke:
        texts = [p.page_content for ps in pages.values() for p in ps]
        window = SMOKE["window"]
        gen_dir, emb_dir = build_smoke_models(out / "smoke_models", texts, window)
        models_info = {"generator": {"smoke": str(gen_dir)}, "embedder": {"smoke": str(emb_dir)}}
    else:
        gen_dir, gen_info = fetch_model(GENERATOR)
        emb_dir, emb_info = fetch_model(EMBEDDER)
        models_info = {"generator": gen_info, "embedder": emb_info}

    from sentence_transformers import SentenceTransformer, util as st_util
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    gen = Generator(gen_dir, args.device, dtype)
    embedder = SentenceTransformer(str(emb_dir), device=args.device)
    if not args.smoke and gen.window != 2048:
        sys.exit(f"generator window {gen.window}, expected 2048")

    session = {"started_utc": started.isoformat(), "argv": sys.argv, "gpu": gpu_info(args.device),
               "versions": versions(), "git": git_state(), "models": models_info, "documents": docs,
               "window": gen.window, "determinism": {"cudnn_benchmark": torch.backends.cudnn.benchmark,
               "deterministic_algorithms": "warn_only", "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
               "code_sha256": {p: sha256(ROOT / p) for p in ["hw11_rerun/rerun.py", "hw11_scripts/rag_pipeline.py",
                                                            "hw11_scripts/experiment_runner.py"]},
               "generator_config": gen.model.config.to_dict()}
    write_json(out / "env" / f"session-{started:%Y%m%dT%H%M%SZ}.json", session)

    units = []
    for rep in range(seeds):
        for label in docs:
            for sweep, value, s in settings:
                for qi, q in enumerate(design["queries"], start=1):
                    name = f"s{rep}/{label}/{sweep}={value}/q{qi}"
                    units.append((name, rep, label, sweep, value, s, qi, q))
    total = len(units)
    done = sum((out / "units" / f"{n}.json").exists() for n, *_ in units)
    print(f"units: {total} ({seeds} seeds x {len(docs)} documents x {len(settings)} settings x "
          f"{len(design['queries'])} queries); {done} already done", flush=True)

    t_start = time.perf_counter()
    cache = {}  # (label, size, overlap) -> (chunks, embeddings), for the current document only
    for k, (name, rep, label, sweep, value, s, qi, q) in enumerate(units, start=1):
        path = out / "units" / f"{name}.json"
        if path.exists():
            continue
        t0 = time.perf_counter()
        key = (label, s["chunk_size"], s["chunk_overlap"])
        if key not in cache:
            for other in [c for c in cache if c[0] != label]:
                del cache[other]
            chunks = split(pages[label], s["chunk_size"], s["chunk_overlap"])
            cache[key] = (chunks, embedder.encode(chunks, convert_to_tensor=True))
        chunks, emb = cache[key]

        # Retrieval, as RAGPipeline.query.
        t_r = time.perf_counter()
        q_emb = embedder.encode(q, convert_to_tensor=True)
        sims = st_util.cos_sim(q_emb, emb)
        k_eff = min(s["top_k"], len(chunks))
        top = sims[0].topk(k_eff)
        idx, scores = top.indices.tolist(), top.values.tolist()
        retrieval_time = time.perf_counter() - t_r
        retrieved = [chunks[i] for i in idx]

        # Packing: chunks in rank order while the prompt leaves room for the answer budget.
        budget = s["max_new_tokens"]
        limit = gen.window - budget
        full_enc, full_chars = gen.prompt_ids(design["system_prompt"], retrieved, q)
        used = 0
        enc, chars = gen.prompt_ids(design["system_prompt"], [], q)
        for j in range(1, len(retrieved) + 1):
            e, c = gen.prompt_ids(design["system_prompt"], retrieved[:j], q)
            if e["input_ids"].shape[1] > limit:
                break
            used, enc, chars = j, e, c
        prompt_tokens = int(enc["input_ids"].shape[1])

        seed = unit_seed(name)
        g = gen.generate(enc, budget, seed)
        if prompt_tokens + g["generated_tokens"] > gen.window:
            raise RuntimeError(f"{name}: {prompt_tokens} + {g['generated_tokens']} tokens exceed the window")

        used_scores = scores[:used] or [float("nan")]
        rec = {
            "unit": name, "seed_index": rep, "seed": seed, "doc_label": label, "sweep_param": sweep,
            "sweep_value": value, "query_index": qi, "query": q, **{p: s[p] for p in
            ["top_k", "chunk_size", "chunk_overlap", "max_new_tokens"]},
            "num_total_chunks": len(chunks), "k_retrieved": k_eff, "k_used": used, "chunks_dropped": k_eff - used,
            "chunk_indices": idx, "similarity_scores": scores,
            "mean_similarity": sum(scores) / len(scores), "max_similarity": max(scores),
            "min_similarity": min(scores),
            "mean_similarity_used": sum(used_scores) / len(used_scores),
            "context_length_chars_full": full_chars, "context_length_chars_used": chars,
            "prompt_tokens": prompt_tokens, "prompt_tokens_full": int(full_enc["input_ids"].shape[1]),
            "window": gen.window, "answer_budget": budget,
            "retrieval_time_sec": round(retrieval_time, 4),
            "answer_length_chars": len(g["answer"]), "answer_length_words": len(g["answer"].split()),
            **g, "retrieved_chunks": retrieved,
        }
        write_json(path, rec)
        print(f"[{k}/{total}] {name} {time.perf_counter() - t0:.1f}s {g['stop_reason']} "
              f"{g['answer_tokens']} tok, chunks {used}/{k_eff}, prompt {prompt_tokens}", flush=True)

    finish(out, units, design, gen, args.smoke, time.perf_counter() - t_start, started, models_info)


# ── Summary files ────────────────────────────────────────────────────────────

FLAT = ["unit", "seed_index", "seed", "doc_label", "sweep_param", "sweep_value", "query_index", "top_k",
        "chunk_size", "chunk_overlap", "max_new_tokens", "num_total_chunks", "k_retrieved", "k_used",
        "chunks_dropped", "mean_similarity", "max_similarity", "min_similarity", "mean_similarity_used",
        "context_length_chars_full", "context_length_chars_used", "prompt_tokens", "prompt_tokens_full",
        "window", "answer_budget", "answer_tokens", "generated_tokens", "stop_reason", "answer_length_words",
        "answer_length_chars", "retrieval_time_sec", "generation_time_sec"]


def finish(out, units, design, gen, smoke, seconds, started, models_info):
    recs = []
    for name, *_ in units:
        p = out / "units" / f"{name}.json"
        if not p.exists():
            print(f"not finished: {name}")
            return
        recs.append(json.loads(p.read_text()))
    with open(out / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FLAT)
        w.writeheader()
        for r in recs:
            w.writerow({c: r[c] for c in FLAT})

    # The March rows: exact prompt length (every retrieved chunk, as the original built it)
    # and the logged answer's token count, from this run's retrieval and tokenizer.
    by_setting = {}
    for r in recs:
        if r["seed_index"] == 0:
            by_setting.setdefault((r["doc_label"], r["chunk_size"], r["chunk_overlap"], r["top_k"], r["query"]), r)
    rows, checks = [], {"rows": 0, "matched_setting": 0, "context_chars_equal": 0, "chunk_count_equal": 0,
                        "max_abs_score_diff": 0.0}
    for run, folder in ORIGINAL_RUNS.items():
        for label in [d for d in DOCUMENTS if any(r["doc_label"] == d for r in recs)]:
            path = ROOT / folder / label / f"sweep_results_{label}.csv"
            if not path.exists():
                continue
            with open(path, newline="") as f:
                for i, o in enumerate(csv.DictReader(f), start=1):
                    checks["rows"] += 1
                    key = (label, int(o["chunk_size"]), int(o["chunk_overlap"]), int(o["top_k"]), o["query"])
                    r = by_setting.get(key)
                    tokens = len(gen.tok(o["answer"], add_special_tokens=False)["input_ids"])
                    row = {"run": run, "doc_label": label, "row": i, "sweep_param": o["sweep_param"],
                           "query": o["query"], "top_k": o["top_k"], "chunk_size": o["chunk_size"],
                           "chunk_overlap": o["chunk_overlap"], "max_new_tokens": o["max_new_tokens"],
                           "context_length_chars": o["context_length_chars"], "answer_tokens": tokens,
                           "answer_length_words": o["answer_length_words"]}
                    if r is not None:
                        checks["matched_setting"] += 1
                        same_ctx = int(o["context_length_chars"]) == r["context_length_chars_full"]
                        same_n = int(o["num_total_chunks"]) == r["num_total_chunks"]
                        diff = max(abs(float(o[c]) - r[c]) for c in ["mean_similarity", "max_similarity", "min_similarity"])
                        checks["context_chars_equal"] += same_ctx
                        checks["chunk_count_equal"] += same_n
                        checks["max_abs_score_diff"] = max(checks["max_abs_score_diff"], diff)
                        capped = tokens >= int(o["max_new_tokens"]) - 2
                        total = r["prompt_tokens_full"] + tokens + (0 if capped else 1)
                        row.update(context_chars_equal=same_ctx, chunk_count_equal=same_n,
                                   score_abs_diff=f"{diff:.2e}", prompt_tokens=r["prompt_tokens_full"],
                                   answer_at_budget=capped, sequence_tokens=total,
                                   prompt_over_window=r["prompt_tokens_full"] > gen.window,
                                   sequence_over_window=total > gen.window)
                    rows.append(row)
    if rows:
        cols = list(dict.fromkeys(c for r in rows for c in r))
        with open(out / "original_rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    stops = {}
    for r in recs:
        stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
    done = {"finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "units": len(recs),
            "stop_reasons": stops, "chunks_dropped_units": sum(r["chunks_dropped"] > 0 for r in recs),
            "seconds_this_session": round(seconds, 1), "smoke": smoke, "versions": versions(),
            "git": git_state(), "models": models_info, "original_rows_check": checks,
            "generation_seconds_total": round(sum(r["generation_time_sec"] for r in recs), 1),
            "answer_tokens_total": sum(r["answer_tokens"] for r in recs)}
    write_json(out / "DONE.json", done)
    print(f"all {len(recs)} units done; stops {stops}; original rows {checks}; wrote DONE.json", flush=True)


if __name__ == "__main__":
    main()
