import argparse
import json
import os
from typing import Any

import torch
from datasets import Dataset
from sentence_transformers import CrossEncoder
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup, set_seed


def _normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if item is None:
                continue
            parts.append(str(item))
        joined = " ".join(parts).strip()
        return joined if joined else None
    if isinstance(value, dict):
        dumped = json.dumps(value, ensure_ascii=False)
        return dumped if dumped else None
    text = str(value).strip()
    return text if text else None


def load_track_a_jsonl(paths: str | list, limit: int = 0) -> Dataset:
    """Load Track A JSONL data and convert to HuggingFace Dataset format.
    
    Supports both single file and multiple files (for combining synthetic + real data).
    Handles both standard format and synthetic data format (with model_name field).
    
    Each triple (anchor, text_a, text_b, label) is expanded into two pairs:
    - (anchor, text_a) with label=1 if text_a_is_closer else 0
    - (anchor, text_b) with label=0 if text_a_is_closer else 1
    
    Args:
        paths: Single file path (str) or list of file paths
        limit: Optional limit on number of triples to load (applies to total across all files)
    """
    if isinstance(paths, str):
        paths = [paths]
    
    data = {"sentence1": [], "sentence2": [], "label": []}
    total_triples = 0
    
    for file_path in paths:
        print(f"Loading data from: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if limit and total_triples >= limit:
                    break
                    
                record = json.loads(line)
                # Handle both standard and synthetic data formats
                anchor = _normalize_text(record.get("anchor_text"))
                text_a = _normalize_text(record.get("text_a"))
                text_b = _normalize_text(record.get("text_b"))
                if not anchor or not text_a or not text_b:
                    continue
                label_a = 1.0 if record["text_a_is_closer"] else 0.0
                label_b = 1.0 - label_a
                
                # Add (anchor, text_a) pair
                data["sentence1"].append(anchor)
                data["sentence2"].append(text_a)
                data["label"].append(label_a)
                
                # Add (anchor, text_b) pair
                data["sentence1"].append(anchor)
                data["sentence2"].append(text_b)
                data["label"].append(label_b)
                
                total_triples += 1
        
        if limit and total_triples >= limit:
            break
    
    print(f"Loaded {total_triples} triples ({len(data['label'])} pairs)")
    return Dataset.from_dict(data)


def load_track_a_triples_jsonl(paths: str | list, limit: int = 0) -> Dataset:
    """Load Track A JSONL as triples: (anchor, pos, neg).

    pos is the closer choice, neg is the other choice.
    """
    if isinstance(paths, str):
        paths = [paths]

    data = {"anchor": [], "pos": [], "neg": []}
    total_triples = 0

    for file_path in paths:
        print(f"Loading triple data from: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if limit and total_triples >= limit:
                    break

                record = json.loads(line)
                anchor = _normalize_text(record.get("anchor_text"))
                text_a = _normalize_text(record.get("text_a"))
                text_b = _normalize_text(record.get("text_b"))
                if not anchor or not text_a or not text_b:
                    continue

                a_is_closer = bool(record.get("text_a_is_closer"))
                pos, neg = (text_a, text_b) if a_is_closer else (text_b, text_a)

                data["anchor"].append(anchor)
                data["pos"].append(pos)
                data["neg"].append(neg)
                total_triples += 1

        if limit and total_triples >= limit:
            break

    print(f"Loaded {total_triples} triples")
    return Dataset.from_dict(data)


@torch.no_grad()
def eval_pairwise_accuracy(model: CrossEncoder, triple_ds: Dataset, batch_size: int = 16) -> float:
    """Triple-level accuracy: score(anchor,pos) > score(anchor,neg)."""
    device = next(model.model.parameters()).device
    loader = DataLoader(triple_ds, batch_size=batch_size, shuffle=False)

    correct = 0
    total = 0
    for batch in loader:
        anchors = batch["anchor"]
        pos = batch["pos"]
        neg = batch["neg"]

        pos_inputs = model.tokenizer(
            list(anchors),
            list(pos),
            padding=True,
            truncation=True,
            max_length=model.max_length,
            return_tensors="pt",
        ).to(device)

        neg_inputs = model.tokenizer(
            list(anchors),
            list(neg),
            padding=True,
            truncation=True,
            max_length=model.max_length,
            return_tensors="pt",
        ).to(device)

        pos_scores = model.model(**pos_inputs).logits.squeeze(-1)
        neg_scores = model.model(**neg_inputs).logits.squeeze(-1)

        correct += (pos_scores > neg_scores).sum().item()
        total += pos_scores.size(0)

    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Encoder training for Track A similarity")
    parser.add_argument("--train_path", type=str, required=True, 
                        help="Path to training JSONL file(s). Use comma-separated paths to combine multiple sources (e.g., synthetic + real data)")
    parser.add_argument("--dev_path", type=str, default=None, help="Optional JSONL dev set for accuracy eval")
    parser.add_argument("--model_name", type=str, default="microsoft/mpnet-base")
    parser.add_argument("--output_dir", type=str, default="./runs/track_a_cross_encoder")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on training examples for smoke tests")
    parser.add_argument("--use_amp", action="store_true", help="Enable mixed precision (fp16) training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce GPU memory (slower).",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    # 1. Load model - num_labels=1 for binary similarity scoring
    # Note: Avoid initializing model_card_data to prevent tokenization errors during training
    model = CrossEncoder(
        args.model_name,
        num_labels=1,
        max_length=args.max_seq_length,
    )

    # Load training data as triples for MarginRankingLoss
    train_paths = [p.strip() for p in args.train_path.split(",") if p.strip()]
    train_triples = load_track_a_triples_jsonl(train_paths, limit=args.limit or 0)
    if len(train_triples) == 0:
        raise ValueError("No training triples loaded")
    train_triples = train_triples.shuffle(seed=args.seed)

    dev_triples = None
    if args.dev_path:
        dev_triples = load_track_a_triples_jsonl(args.dev_path, limit=0)
        if len(dev_triples) == 0:
            dev_triples = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.model.to(device)

    if args.gradient_checkpointing and hasattr(model.model, "gradient_checkpointing_enable"):
        model.model.gradient_checkpointing_enable()

    train_loader = DataLoader(train_triples, batch_size=args.batch_size, shuffle=False)

    optimizer = AdamW(model.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = (len(train_loader) // max(args.grad_accum, 1) + 1) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    rank_loss = torch.nn.MarginRankingLoss(margin=args.margin)

    use_amp = bool(args.use_amp and device.type == "cuda")
    # torch.amp APIs differ across torch versions; torch.cuda.amp is the most compatible.
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_dev_acc = -1.0
    eval_bs = args.eval_batch_size or max(8, args.batch_size)

    global_step = 0
    for epoch in range(args.epochs):
        model.model.train()
        running_loss = 0.0

        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            anchors = batch["anchor"]
            pos = batch["pos"]
            neg = batch["neg"]

            pos_inputs = model.tokenizer(
                list(anchors),
                list(pos),
                padding=True,
                truncation=True,
                max_length=model.max_length,
                return_tensors="pt",
            ).to(device)

            neg_inputs = model.tokenizer(
                list(anchors),
                list(neg),
                padding=True,
                truncation=True,
                max_length=model.max_length,
                return_tensors="pt",
            ).to(device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                pos_scores = model.model(**pos_inputs).logits.squeeze(-1)
                neg_scores = model.model(**neg_inputs).logits.squeeze(-1)
                target = torch.ones_like(pos_scores)
                loss = rank_loss(pos_scores, neg_scores, target)
                loss = loss / max(args.grad_accum, 1)

            scaler.scale(loss).backward()
            running_loss += loss.item() * max(args.grad_accum, 1)

            if (step + 1) % max(args.grad_accum, 1) == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 50 == 0:
                    print(
                        f"epoch={epoch+1}/{args.epochs} step={global_step} "
                        f"train_margin_loss={running_loss / max((step + 1), 1):.4f}"
                    )

        avg_loss = running_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch+1}/{args.epochs} - train_margin_loss={avg_loss:.4f}")

        if dev_triples is not None:
            model.model.eval()
            dev_acc = eval_pairwise_accuracy(model, dev_triples, batch_size=eval_bs)
            print(f"Epoch {epoch+1}/{args.epochs} - dev_pairwise_acc={dev_acc:.4f}")
            if dev_acc > best_dev_acc:
                best_dev_acc = dev_acc
                best_dir = os.path.join(args.output_dir, "best")
                os.makedirs(best_dir, exist_ok=True)
                model.save_pretrained(best_dir)
                print(f"New best dev accuracy. Model saved to {best_dir}")

    # 8. Save final model
    final_output_dir = os.path.join(args.output_dir, "final")
    os.makedirs(final_output_dir, exist_ok=True)
    model.save_pretrained(final_output_dir)
    print(f"Training complete. Model saved to {final_output_dir}")


if __name__ == "__main__":
    main()
