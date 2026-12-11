# ai-lab

A lab for learning how AI and ML work under the hood, built from the bottom up.
It is written for people who know Python, or another language, and want to see
what a neural network, a model file or a language model actually does, with
nothing hidden behind a framework.

Each project is independent, with its own `pyproject.toml`, `.venv` and
`uv.lock`. There is no environment at the root.

## Projects

| Project | What it is |
| --- | --- |
| [foundations](foundations/README.md) | A scalar autograd engine and a small neural network library in plain Python, with no dependencies |
| [tensors](tensors/README.md) | The same autograd engine and MLP on NumPy arrays, where one matrix product replaces thousands of scalar operations |
| [modelkit](modelkit/README.md) | Inspect local models from their file headers: parameters, layers, quantisation and KV cache. GGUF, safetensors and `config.json`, with no runtime dependencies |
| [datafetch](datafetch/README.md) | Download and cache datasets by name from scikit-learn, Hugging Face and Kaggle. The other projects read the files it leaves on disk |
| llm | Scripts that load the same models with the official libraries (`gguf`, `transformers`, `huggingface-hub`, `torch`). To be replaced by `modelkit-ref` |

## Planned

These have no folders yet and will be linked when they exist.

| Project | Goal |
| --- | --- |
| `modelkit-ref` | modelkit's counterpart built on the official libraries, so the two outputs can be compared. Replaces `llm` |
| `gpt2` | A GPT-2 style model from scratch: BPE tokenizer, attention and transformer block, in NumPy then PyTorch, checked by loading the real GPT-2 weights |
| `diffusion` | Image generation and CLIP built from scratch in PyTorch, compared with Hugging Face `diffusers` |

## Learning path

1. `foundations`: how gradients flow through a graph of scalars, and how a
   network is trained.
2. `tensors`: why batching and linear algebra replace scalars. The same MLP in
   PyTorch is still to come.
3. `modelkit`: how model files store weights, configuration and quantisation.
4. `gpt2` (planned): how a language model is put together.
5. `diffusion` (planned): how images are generated.

`datafetch` is a tool, not a step. Use it whenever a project needs data.

## Getting started

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer. Go into a
project and install it there:

```bash
cd foundations
uv sync
```

Each project's README says what to run next. Note that `llm` installs `torch`
and `transformers`, which are large downloads, and its scripts fetch a model
from Hugging Face on first run.

## Working in VS Code

Open `ai-lab.code-workspace`. It lists each project as its own folder, so each
one gets its own Python interpreter. The `root` folder holds the repository
files, and `files.exclude` hides the project folders inside it so they are not
shown twice.

A new project is added to both the `folders` list and `files.exclude`.

## Conventions

- Each project is self-contained and has its own README. Links go from this
  file down to the projects, not the other way.
- Projects never import each other. Data is the only thing they share, and it
  is shared as files: `datafetch` writes datasets into its own `data/` folder,
  and a project reads them with `--csv`.
- `.gitignore` excludes `.venv`, caches, `*.safetensors`, `*.gguf`,
  `datafetch/data/` and `.env`, so model files, datasets and credentials are
  never committed.

## License

MIT. See [LICENSE](LICENSE).
