# modelkit

Inspect locally stored models without loading their weights. It reads only file headers, so it is fast even on a 30B model, and it needs no running server and no dependencies.

## Usage

```bash
uv run modelkit --provider <provider> <action> [model]
```

`--provider` is always required, because the same model can exist in more than one place.

| Provider | Looks in |
| --- | --- |
| `ollama` | `~/.ollama/models` (manifests and blobs) |
| `lm-studio` | `~/.cache/lm-studio/models` |
| `hf` | `~/.cache/huggingface/hub` (never downloads) |

| Action | What it prints |
| --- | --- |
| `list` | The models the provider has. |
| `show MODEL [--limit N]` | Each tensor's name, shape and dtype, as stored in the file. |
| `count-params MODEL` | The parameter count, grouped by dtype. |
| `meta MODEL` | Each file's metadata keys with a short preview of each value. |
| `info MODEL` | Architecture settings, layer types and the KV cache cost at several context sizes. |

Examples:

```bash
uv run modelkit --provider ollama list
uv run modelkit --provider lm-studio info lmstudio-community/Inkling-2-Mini-GGUF
uv run modelkit --provider hf count-params Qwen/Qwen2.5-0.5B-Instruct
```

The format (GGUF or safetensors) is detected from the file's contents, not its name, so Ollama blobs work without an extension. A model that spans several files, such as shards or a model plus its vision projector, is read as one.

## How the numbers are worked out

- **Parameters:** quantised MLX weights are stored packed, so the file's shapes are smaller than the real ones. The count uses the number of scales times the group size, and the output says when it has done this. `show` still prints the stored shapes.
- **KV
