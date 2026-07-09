import argparse
import json

import jiwer
import torch
from nemo.collections.asr.models import EncDecRNNTBPEModel


def transcribe(model, audio_filepath, target_lang):
    with torch.inference_mode():
        hyp = model.transcribe([audio_filepath], target_lang=target_lang)[0]
    return hyp.text if hasattr(hyp, "text") else hyp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_in", required=True)
    parser.add_argument("--manifest_out", required=True)
    parser.add_argument("--base_model", default="nvidia/nemotron-3.5-asr-streaming-0.6b")
    parser.add_argument("--target_lang", default="hi-IN")
    parser.add_argument("--cer_threshold", type=float, default=0.6)
    args = parser.parse_args()

    model = EncDecRNNTBPEModel.from_pretrained(args.base_model)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    kept, total = 0, 0
    with open(args.manifest_in, encoding="utf-8") as fin, open(args.manifest_out, "w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            total += 1
            hyp = transcribe(model, row["audio_filepath"], args.target_lang)
            cer = jiwer.cer(row["text"], hyp)
            row["quality_score"] = cer
            if cer <= args.cer_threshold:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1

    print(f"kept {kept}/{total} clips at CER<={args.cer_threshold}")


if __name__ == "__main__":
    main()
