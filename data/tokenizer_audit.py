import argparse
import json
from collections import Counter

from nemo.collections.asr.models import EncDecRNNTBPEModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="nvidia/nemotron-3.5-asr-streaming-0.6b")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    model = EncDecRNNTBPEModel.from_pretrained(args.base_model)
    tokenizer = model.tokenizer

    total_chars = 0
    unk_chars = 0
    unk_examples = Counter()

    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row["text"]
            ids = tokenizer.text_to_ids(text)
            decoded = tokenizer.ids_to_text(ids)
            for ch in text:
                if ch.strip() == "":
                    continue
                total_chars += 1
                if ch not in decoded:
                    unk_chars += 1
                    unk_examples[ch] += 1

    coverage = 1 - (unk_chars / max(total_chars, 1))
    print(f"char coverage: {coverage*100:.2f}%")
    print("top uncovered characters:")
    for ch, count in unk_examples.most_common(20):
        print(repr(ch), count)


if __name__ == "__main__":
    main()
