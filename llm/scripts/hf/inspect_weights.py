from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import Tensor

repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
path: str = hf_hub_download(repo_id, "model.safetensors")
print(f"Inspecting {path} ...")

with safe_open(path, framework="pt") as f:
    name: str
    for i, name in enumerate(f.keys()):
        tensor: Tensor = f.get_tensor(name)
        print(name, tuple(tensor.shape), tensor.dtype)
        if i == 4:
            break