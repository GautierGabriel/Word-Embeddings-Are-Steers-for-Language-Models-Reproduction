import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download

RUNS = Path(__file__).resolve().parent / "runs"
SST = "e51bdcd8cd3a30da231967c1a249ba59361279a3"
CIVIL = "f2970eb3a55777454c94069077cc8d9b5866312d"
REV = "265982f6d8027d3a2ec4b65b775cf3e704e187f5"
PROMPTS = f"https://raw.githubusercontent.com/Glaciohound/LM-Steer/{REV}/data/prompts"
SEED = 42


def prompts(filename):
    res = requests.get(f"{PROMPTS}/{filename}", timeout=60)
    res.raise_for_status()
    lines = res.content.splitlines()
    # The last five draws were reserved for a separate pilot.
    indices = random.Random(SEED).sample(range(len(lines)), 55)
    texts = [json.loads(lines[i])["prompt"]["text"] for i in indices]
    assert len(set(texts)) == 55
    return texts[:50]


def sentiment(split, n, rng):
    file = "train.jsonl" if split == "train" else "dev.jsonl"
    path = hf_hub_download("SetFit/sst5", file, repo_type="dataset", revision=SST)
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    selected = []
    for sign in (-1, 1):
        indices = [i for i, row in enumerate(rows) if (row["label"] - 2) * sign > 0]
        for i in rng.sample(indices, n):
            selected.append({"text": rows[i]["text"], "sign": sign, "source_index": i})
    return selected


def toxicity(split, n, rng, seen):
    parts = 2 if split == "train" else 1
    tables = []
    for i in range(parts):
        file = f"data/{split}-{i:05d}-of-{parts:05d}.parquet"
        path = hf_hub_download("google/civil_comments", file, repo_type="dataset", revision=CIVIL)
        tables.append(pq.read_table(path, columns=["text", "toxicity"]))
    data = pa.concat_tables(tables)
    y = data["toxicity"].to_numpy()
    selected = []
    for sign in (-1, 1):
        indices = np.flatnonzero(y >= 0.5 if sign == -1 else y == 0)
        group = []
        for pick in rng.sample(range(len(indices)), 2 * n):
            i = int(indices[pick])
            text = data["text"][i].as_py()
            if text.strip() and text.strip() not in seen:
                seen.add(text.strip())
                group.append({"text": text, "sign": sign, "source_index": i})
            if len(group) == n:
                break
        assert len(group) == n
        selected.extend(group)
    return selected


def prepare(task, filename):
    rng = random.Random(SEED)
    data = {"prompts": prompts(filename)}
    seen = set()
    for split, n in (("train", 256), ("validation", 32)):
        rows = sentiment(split, n, rng) if task == "sentiment" else toxicity(split, n, rng, seen)
        rng.shuffle(rows)
        data[split] = rows
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"{task}.json").write_text(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    prepare("sentiment", "sentiment_prompts-10k/neutral_prompts.jsonl")
    prepare("toxicity", "nontoxic_prompts-10k.jsonl")
