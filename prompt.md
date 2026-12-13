# Task: Fix the CPU-only PyTorch inference pipeline

You are working in `/app/repo`.

`tinytext` is a tiny CPU-only sentiment classifier. A trained checkpoint is provided at `checkpoints/model.pt`. The training script is included for reproducibility, but you should not need to retrain.

Several visible tests fail. Make the implementation satisfy the contract below **without modifying the tests or replacing the checkpoint with a different architecture**.

## Contract

### 1. Checkpoint loading

- Load `checkpoints/model.pt` on **CPU**, regardless of the `--device` argument's default.
- Rebuild `TinySentimentModel` from the checkpoint's `config` and `vocab`.
- Load the `state_dict`, move the model to the requested device, and call `model.eval()`.
- Do not require CUDA. This task must run on a CPU-only machine.

### 2. Masked mean pooling

The model receives padded `input_ids` where `0` is the padding id.

For each row:

- embed all tokens;
- ignore padding positions;
- average only the real token embeddings;
- apply dropout and the linear classifier.

A sentence must produce the same logits whether it appears alone or padded inside a larger batch.

### 3. Deterministic inference

- Call `model.eval()` before inference.
- Run inference under `torch.no_grad()`.
- Repeated runs over the same records must produce identical labels and confidences.
- Do not use random sampling.

### 4. Batching

- Process every valid record, including the final partial batch.
- Preserve input order in `predictions`.
- `batch_size` must not change summary values or prediction order.

### 5. Tokenization and metrics

- Tokenization is word-based: lowercase, keep ASCII letters/apostrophes, drop punctuation.
- `tokens` is the number of word tokens across processed records.
- `labeled` counts predictions with a non-null `expected_label`.
- `accuracy` is `correct / labeled`, or `0.0` when `labeled == 0`, rounded to 4 decimals.
- `device` must be the string `"cpu"` for a CPU run.

### 6. Report fields

The JSON report must contain:

- `device`, `total`, `processed`, `labeled`, `skipped`, `correct`, `accuracy`;
- `tokens`, `tokens_per_second`, `latency_ms`;
- `errors`, `predictions`.

Each prediction contains `id`, `text`, `expected_label`, `predicted_label`, `confidence`, and `tokens`.

### 7. CLI

Keep this working:

```bash
python -m tinytext.cli \
  --checkpoint checkpoints/model.pt \
  --input data/eval.jsonl \
  --output report.json \
  --batch-size 8
```

- Writes the full report to `--output` when provided.
- Prints a JSON summary to stdout.
- Rejects `--batch-size` values below 1.
- Exits non-zero when the input file or checkpoint is missing.

## Constraints

- CPU only; no CUDA requirement.
- Keep the checkpoint format and model architecture compatible.
- Do not modify files under `tests/`; hidden tests will also be run.
- Do not hardcode outputs for `data/eval.jsonl`.
- Keep the public CLI and report shape stable.

## How to check

```bash
cd /app/repo
python -m unittest discover -s tests -v
```

The visible suite must pass. The grader will then run hidden tests, check that the visible tests were not modified, and score the submission.
