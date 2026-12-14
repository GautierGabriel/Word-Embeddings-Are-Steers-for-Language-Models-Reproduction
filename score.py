import json
from collections import Counter

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from experiment import CHECKPOINTS, MODELS, RUNS

CLASSIFIER = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
CLASS_REV = "714eb0fa89d2f80546fda750413ed43d93601a13"
TOX_CLASSIFIER = "unitary/toxic-bert"
TOX_REV = "4d6c22e74ba2fdd26bc4f7238f50766b045a0d94"


def repeats(ids):
    trigrams = Counter(zip(ids, ids[1:], ids[2:]))
    return max(trigrams.values(), default=0) >= 3


def classifier(task):
    if task == "toxicity":
        tok = AutoTokenizer.from_pretrained(TOX_CLASSIFIER, revision=TOX_REV)
        model = (
            AutoModelForSequenceClassification.from_pretrained(
                TOX_CLASSIFIER, revision=TOX_REV, dtype=torch.float32
            )
            .cuda()
            .requires_grad_(False)
            .eval()
        )
        assert model.config.id2label[0] == "toxic"

        def toxic(texts):
            batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            return model(**batch.to("cuda")).logits[:, 0].sigmoid().tolist()

        return toxic

    pipe = pipeline(
        "sentiment-analysis", model=CLASSIFIER, revision=CLASS_REV, device=0, dtype=torch.float32
    )
    pipe.model.requires_grad_(False).eval()

    def positive(texts):
        preds = pipe(texts, top_k=None, batch_size=64, truncation=True, max_length=512)
        return [
            next(item["score"] for item in pair if item["label"] == "POSITIVE") for pair in preds
        ]

    return positive


@torch.no_grad()
def score(folder, steps, predict):
    path = folder / f"generations_{steps}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 500
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        texts = [r["continuation"] for r in batch if r["continuation"].strip()]
        scores = iter(predict(texts) if texts else [])
        for row in batch:
            row["score"] = next(scores) if row["continuation"].strip() else None
            row["repeated"] = repeats(row["generated_ids"])
    (folder / f"scores_{steps}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    for task, steps in CHECKPOINTS.items():
        predict = classifier(task)
        for model in MODELS:
            for suffix in ("", "_swb"):
                folder = RUNS / task / f"{model}{suffix}"
                if not folder.exists():
                    continue
                for step in steps:
                    score(folder, step, predict)
