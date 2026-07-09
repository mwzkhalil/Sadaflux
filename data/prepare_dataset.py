import argparse
import json
import os
import random
from pathlib import Path

import soundfile as sf
from datasets import load_dataset, DatasetDict


def dump_split(dataset, audio_dir, target_lang, split_name):
    audio_dir = Path(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = audio_dir.parent / f"{split_name}_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(dataset):
            audio = row["audio"]
            wav_path = audio_dir / f"{split_name}_{i}.wav"
            sf.write(wav_path, audio["array"], audio["sampling_rate"])
            duration = len(audio["array"]) / audio["sampling_rate"]
            text = str(row.get("sentence", row.get("text", ""))).strip()
            entry = {
                "audio_filepath": str(wav_path.resolve()),
                "duration": duration,
                "text": text,
                "target_lang": target_lang,
                "client_id": row.get("client_id", f"unk_{i}"),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return manifest_path


def speaker_disjoint_split(dataset, dev_frac=0.05, test_frac=0.1, seed=42):
    client_ids = sorted(set(dataset["client_id"]))
    random.Random(seed).shuffle(client_ids)
    n = len(client_ids)
    n_test = max(1, int(n * test_frac))
    n_dev = max(1, int(n * dev_frac))
    test_ids = set(client_ids[:n_test])
    dev_ids = set(client_ids[n_test:n_test + n_dev])
    train_ids = set(client_ids[n_test + n_dev:])

    train_ds = dataset.filter(lambda r: r["client_id"] in train_ids)
    dev_ds = dataset.filter(lambda r: r["client_id"] in dev_ids)
    test_ds = dataset.filter(lambda r: r["client_id"] in test_ids)
    return train_ds, dev_ds, test_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="khawajaaliarshad/common-voice-urdu-processed-expanded")
    parser.add_argument("--out_dir", default="./manifests")
    parser.add_argument("--target_lang", default="hi-IN")
    parser.add_argument("--dev_frac", type=float, default=0.05)
    parser.add_argument("--test_frac", type=float, default=0.1)
    args = parser.parse_args()

    ds = load_dataset(args.dataset)

    if isinstance(ds, DatasetDict) and set(["train", "validation", "test"]).issubset(ds.keys()):
        train_ds, dev_ds, test_ds = ds["train"], ds["validation"], ds["test"]
    elif isinstance(ds, DatasetDict) and set(["train", "test"]).issubset(ds.keys()):
        train_ds = ds["train"]
        test_ds = ds["test"]
        train_ds, dev_ds, _ = speaker_disjoint_split(train_ds, dev_frac=args.dev_frac, test_frac=0.0)
    else:
        full = ds["train"] if isinstance(ds, DatasetDict) else ds
        train_ds, dev_ds, test_ds = speaker_disjoint_split(full, args.dev_frac, args.test_frac)

    for name, split in [("train", train_ds), ("dev", dev_ds), ("test", test_ds)]:
        path = dump_split(split, os.path.join(args.out_dir, "audio", name), args.target_lang, name)
        print(name, len(split), "clips ->", path)


if __name__ == "__main__":
    main()
