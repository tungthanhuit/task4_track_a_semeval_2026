# Track A: Cross-Encoder (pairwise A/B similarity)

This task is pairwise: given (anchor, A, B), predict which choice is closer to the anchor.

The training script uses triple-based training with `MarginRankingLoss`, i.e. it optimizes
`score(anchor, pos) > score(anchor, neg) + margin`, where `pos` is the closer choice.

## Train

Train with synthetic data only:

python train_cross_encoder.py \
  --train_path synthetic_data_for_classification.jsonl \
  --dev_path SemEval2026-Task_4-dev-v1/dev_track_a.jsonl \
  --batch_size 4 --epochs 2 --lr 2e-5 \
  --use_amp --max_seq_length 512

Combine synthetic + real data (comma-separated list):

python train_cross_encoder.py \
  --train_path "synthetic_data_for_classification.jsonl,SemEval2026-Task_4-dev-v1/dev_track_a.jsonl" \
  --dev_path SemEval2026-Task_4-dev-v1/dev_track_a.jsonl \
  --batch_size 4 --epochs 2 --lr 2e-5 \
  --use_amp --max_seq_length 512

Outputs:
- Best checkpoint (by dev triple accuracy): `runs/track_a_cross_encoder/best/`
- Final checkpoint: `runs/track_a_cross_encoder/final/`

### Useful knobs
- `--margin` (default: 0.2): margin in `MarginRankingLoss`
- `--grad_accum`: gradient accumulation steps (helps when GPU memory is tight)
- `--gradient_checkpointing`: saves memory (slower)
- `--max_seq_length`: reducing this is often the biggest memory saver

## Predict

Use the helper script to score both choices and pick the larger logit:

python predict_cross_encoder.py \
  --model_dir runs/track_a_cross_encoder/best \
  --input_jsonl SemEval2026-Task_4-dev-v1/dev_track_a.jsonl \
  --output_jsonl preds_dev.jsonl

The output JSONL includes:
- `score_a_logit`, `score_b_logit`
- `prediction`: "A" or "B"

### About `microsoft/mpnet-base`

`microsoft/mpnet-base` is a *base encoder* checkpoint (no trained sequence-classification head).
If you load it with `CrossEncoder("microsoft/mpnet-base")`, Transformers will create a new
randomly-initialized classification head, which triggers a warning like:

"Some weights ... were not initialized ... newly initialized ... You should probably TRAIN ..."

This is expected and the scores are not meaningful without training.

If you need a no-training baseline:
- Use a pretrained CrossEncoder model (already trained for scoring), e.g. `cross-encoder/stsb-roberta-base`
- Or use a bi-encoder embedding baseline like `sentence-transformers/all-mpnet-base-v2` + cosine similarity