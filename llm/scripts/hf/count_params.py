"""Count the parameters (weights) of a Hugging Face model.

Purpose
-------
Shows that a model is just a large collection of numbers. Loads
Qwen/Qwen2.5-0.5B-Instruct and counts them three ways.

What `AutoModelForCausalLM` is
------------------------------
A factory class. You never instantiate it directly. `from_pretrained()`
reads the repo's `config.json`, looks at its `architectures` / `model_type`
field (here `Qwen2ForCausalLM` / `qwen2`), and returns an instance of the
matching concrete class from the Transformers library.

"CausalLM" means causal language model: it predicts the next token using
only the tokens before it (left to right). This is the architecture behind
chat and text-generation models. Structurally it is the base transformer
stack plus a final "LM head" that turns hidden states into scores over the
vocabulary. Other Auto classes load other heads, e.g. `AutoModel` (base
transformer only, no head) or `AutoModelForSequenceClassification`.

What `from_pretrained(repo_id)` does
------------------------------------
1. Resolves the repo id. If it is a local directory it uses that;
   otherwise it treats it as a Hugging Face Hub repo.
2. Cache layout (~/.cache/huggingface/hub/models--<org>--<name>/):
    refs/main                 text file holding the commit hash of `main`
    snapshots/<commit-hash>/  filenames as in the repo; each is a symlink
    blobs/                    the real content, named by hash (git SHA-1 for
                              small files, SHA-256 for LFS files like
                              model.safetensors)
Only the files a given call needs are fetched; the tokenizer files were
downloaded separately when the tokenizer was first loaded.
3. Builds the model object from config.json (the empty architecture).
4. Reads the tensors from model.safetensors and copies them into that
   architecture's parameters.

The returned model is a `torch.nn.Module` on the CPU in eval mode. The
weights load in the checkpoint's stored dtype (BF16 here, confirmed with
`next(model.parameters()).dtype`), so memory use is roughly parameters x 2
bytes. Older Transformers releases defaulted to float32 unless you passed
`torch_dtype="auto"`, which doubled the footprint.

Counting
--------
`model.parameters()` yields each unique `Parameter` once. Qwen2.5-0.5B ties
its input embedding to its output head, so that shared matrix is counted
once. `numel()` is the number of elements in a tensor. `num_parameters()`
is the built-in helper that does the same sum.

Run
---
    uv run scripts/hf/count_params.py
"""

from torch.nn import Parameter
from transformers import AutoModelForCausalLM, PreTrainedModel

# Downloads on first run, then loads from the local cache.
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct"
)

# Manual count: sum the element count of every weight tensor.
total: int = 0
p: Parameter
for p in model.parameters():
    total += p.numel()

print(f"{total:,} parameters")
print(f"{total / 1e6:.2f}M parameters")

# Same result using the built-in helper.
print(f"{model.num_parameters() / 1e6:.2f}M parameters")
print(next(model.parameters()).dtype)