"""
Compel prompt encoding for SDXL with the weights applied.

Compel's grammar reads the conjunction and blend operators only after a
parenthesized list of prompts:

    ("a humanoid robot eating pasta", "a van gogh painting").blend(0.8, 0.2)
    ("a humanoid robot eating pasta", "a van gogh painting").and(0.8, 0.2)

A square-bracketed list is not Compel syntax. The parser returns the whole
string as one prompt with one fragment at weight 1.0, so every character,
brackets, quotes, and weights included, is encoded as ordinary prompt text.

With SDXL's two text encoders and requires_pooled=[False, True] (the GA17C
setup), compel 2.3.1 cannot encode either weighted operator: .and() with a
weight other than 1 fails while building the empty-prompt reference (it gets a
(conditioning, pooled) tuple instead of a tensor), and .blend() fails calling
_get_conditioning_for_flattened_prompt with a keyword it does not accept.

SDXLPromptEncoder keeps Compel's parser and Compel's own per-prompt encoding and
weighting arithmetic and avoids the two failing calls:

  plain   A prompt without .and()/.blend() (including token weights such as
          "humanoid+++", and any string the parser reads as one prompt): the
          same Compel call as before, token conditioning from the parsed prompt
          and pooled embedding from the raw string.
  blend   Each prompt is encoded on its own. The token conditioning is Compel's
          weighted sum (weights divided by their sum unless "no_normalize" is
          given), and the pooled embedding is the same weighted sum of each
          prompt's pooled embedding. (Compel takes the pooled embedding from the
          raw string, which names every prompt at every weight.)
  and     Compel's conjunction: each prompt's token conditioning is moved toward
          the empty prompt's by its weight, empty + (prompt - empty) * w, and the
          results are concatenated along the token axis. The pooled embedding
          comes from the raw string, as Compel computes it.

Calling an encoder returns (conditioning, pooled), like a Compel object, so it
can be passed wherever the GA17C code used one.
"""

import hashlib

import torch
from compel import Compel, ReturnedEmbeddingsType
from compel.embeddings_provider import EmbeddingsProvider
from compel.prompt_parser import Blend, FlattenedPrompt, PromptParser


def _compel(tokenizers, text_encoders, requires_pooled):
    return Compel(
        tokenizer=list(tokenizers),
        text_encoder=list(text_encoders),
        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
        requires_pooled=requires_pooled,
    )


def describe_parse(conjunction):
    """Summary of a parsed prompt: which operator, its prompts, and their weights."""
    def prompt_text(p):
        return " ".join(f.text for f in p.children)

    def fragments(p):
        return [[f.text, float(f.weight)] for f in p.children]

    if len(conjunction.prompts) > 1:
        return {"kind": "and", "weights": [float(w) for w in conjunction.weights],
                "prompts": [prompt_text(p) for p in conjunction.prompts],
                "fragments": [fragments(p) for p in conjunction.prompts]}
    only = conjunction.prompts[0]
    if isinstance(only, Blend):
        return {"kind": "blend", "weights": [float(w) for w in only.weights],
                "normalize_weights": bool(only.normalize_weights),
                "prompts": [prompt_text(p) for p in only.prompts],
                "fragments": [fragments(p) for p in only.prompts]}
    return {"kind": "plain", "weights": [float(w) for w in conjunction.weights],
            "prompts": [prompt_text(only)], "fragments": [fragments(only)]}


class SDXLPromptEncoder:
    """Encode Compel prompts for SDXL (two text encoders, pooled embedding from the second)."""

    def __init__(self, tokenizers, text_encoders):
        # The GA17C configuration: penultimate hidden states, pooled embedding from encoder 2.
        self.compel = _compel(tokenizers, text_encoders, requires_pooled=[False, True])
        # Same encoders without the pooled output, for Compel's conjunction arithmetic.
        self.compel_tokens = _compel(tokenizers, text_encoders, requires_pooled=False)
        self.parser = PromptParser()

    @classmethod
    def from_pipeline(cls, pipe):
        return cls([pipe.tokenizer, pipe.tokenizer_2], [pipe.text_encoder, pipe.text_encoder_2])

    def parse(self, prompt_raw):
        return self.parser.parse_conjunction(prompt_raw)

    def _pooled(self, text):
        provider = self.compel.conditioning_provider
        return provider.get_pooled_embeddings([text], device=self.compel.device)

    @torch.no_grad()
    def encode(self, prompt_raw):
        """Return (conditioning, pooled, parse summary) for one prompt string."""
        conjunction = self.parse(prompt_raw)
        info = describe_parse(conjunction)
        if info["kind"] == "plain":
            conditioning, pooled = self.compel(prompt_raw)
        elif info["kind"] == "blend":
            blend = conjunction.prompts[0]
            conds, pooleds = [], []
            for prompt in blend.prompts:
                if not isinstance(prompt, FlattenedPrompt):
                    raise ValueError(f"unexpected blend member {type(prompt).__name__}")
                cond, _tokens = self.compel_tokens._get_conditioning_for_flattened_prompt(prompt)
                conds.append(cond)
                pooleds.append(self._pooled(" ".join(f.text for f in prompt.children)))
            conds = self.compel_tokens.pad_conditioning_tensors_to_same_length(conds)
            conditioning = EmbeddingsProvider.apply_embedding_weights(
                torch.cat(conds).unsqueeze(0), blend.weights, normalize=blend.normalize_weights)
            stacked = torch.cat(pooleds)
            w = torch.tensor(blend.weights, dtype=stacked.dtype, device=stacked.device)
            if blend.normalize_weights:
                w = w / torch.sum(w)
            pooled = torch.sum(stacked * w.reshape(-1, 1), dim=0, keepdim=True)
        else:  # "and"
            conditioning, _options = self.compel_tokens.build_conditioning_tensor_for_conjunction(conjunction)
            pooled = self._pooled(prompt_raw)
        return conditioning, pooled, info

    def __call__(self, prompt_raw):
        conditioning, pooled, _info = self.encode(prompt_raw)
        return conditioning, pooled


def tensor_sha256(t):
    """sha256 of a tensor's values (moved to the CPU, contiguous)."""
    return hashlib.sha256(t.detach().to("cpu").contiguous().numpy().tobytes()).hexdigest()


def difference(a, ref):
    """Size of a - ref: max and mean absolute difference, relative L2, cosine (float32)."""
    a = a.detach().float().flatten().cpu()
    ref = ref.detach().float().flatten().cpu()
    if a.shape != ref.shape:
        raise ValueError(f"shapes differ: {tuple(a.shape)} and {tuple(ref.shape)}")
    d = a - ref
    ref_norm = float(torch.linalg.vector_norm(ref))
    return {
        "max_abs": float(d.abs().max()),
        "mean_abs": float(d.abs().mean()),
        "rel_l2": float(torch.linalg.vector_norm(d)) / ref_norm if ref_norm > 0 else float("nan"),
        "cosine": float(torch.nn.functional.cosine_similarity(a, ref, dim=0)),
    }
