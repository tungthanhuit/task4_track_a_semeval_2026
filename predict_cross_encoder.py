import argparse
import json
from pathlib import Path

from sentence_transformers import CrossEncoder


def predict_one(model: CrossEncoder, anchor: str, text_a: str, text_b: str):
    # CrossEncoder.predict returns a float score (logit) when num_labels=1
    score_a = float(model.predict([(anchor, text_a)])[0])
    score_b = float(model.predict([(anchor, text_b)])[0])
    pred = "A" if score_a > score_b else "B"
    return score_a, score_b, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True, help="Path to saved model dir (e.g., runs/.../best or final)")
    ap.add_argument("--input_jsonl", type=str, required=True, help="JSONL with fields: anchor_text, text_a, text_b")
    ap.add_argument("--output_jsonl", type=str, required=True, help="Where to write predictions JSONL")
    ap.add_argument("--max_seq_length", type=int, default=512)
    args = ap.parse_args()

    model = CrossEncoder(args.model_dir, num_labels=1, max_length=args.max_seq_length)

    in_path = Path(args.input_jsonl)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            ex = json.loads(line)
            anchor = ex["anchor_text"]
            a = ex["text_a"]
            b = ex["text_b"]

            score_a, score_b, pred = predict_one(model, anchor, a, b)

            ex_out = {
                **ex,
                "score_a_logit": score_a,
                "score_b_logit": score_b,
                "prediction": pred,  # "A" or "B"
            }
            fout.write(json.dumps(ex_out, ensure_ascii=False) + "\n")

    print(f"Wrote predictions to: {out_path}")


if __name__ == "__main__":
    main()