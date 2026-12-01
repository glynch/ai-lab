from typing import cast

from torch import Tensor
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

name: str = "Qwen/Qwen2.5-0.5B-Instruct"
tok: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(name)
model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(name)

messages: list[dict[str, str]] = [
    {"role": "user", "content": "Explain what a token is in one sentence."}
]
text: str = cast(
    str, tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
)
inputs: BatchEncoding = tok(text, return_tensors="pt")

output: Tensor = model.generate(**inputs, max_new_tokens=60)  # pyright: ignore[reportAttributeAccessIssue]
reply: Tensor = output[0][inputs["input_ids"].shape[1]:]
print(tok.decode(reply, skip_special_tokens=True))