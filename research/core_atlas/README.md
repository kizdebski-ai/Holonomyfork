# Core Atlas

This experiment keeps several representations of one large base model in parallel instead of reducing the checkpoint to a scalar.

- `THEORY.md.gz.b64` contains the mathematical design (materialized by the workflow).
- `core_atlas.py.gz.b64` contains the tested implementation (materialized by the workflow).
- The atlas builds native QK/OV/MLP views, exact semantic-free block responses, the full response Gram matrix, diffusion geometry, and a Grassmann depth curve.

Default target: `Qwen/Qwen3-14B-Base`.

The run excludes token embeddings, LM head, and any vision boundary. It does not use prompts, tokenization, benchmarks, training data, gradients, or model training.

The encoded source files are a transport workaround for the research execution branch; the workflow decodes them before validation and includes the readable sources in the resulting artifact.
