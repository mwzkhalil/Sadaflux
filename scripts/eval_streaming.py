import argparse
import json
import os
import subprocess

import jiwer


LATENCY_LADDER = [
    ("80ms", "[56,0]"),
    ("160ms", "[56,1]"),
    ("320ms", "[56,3]"),
    ("560ms", "[56,6]"),
    ("1120ms", "[56,13]"),
]


def run_streaming_infer(nemo_dir, model_path, manifest, att_context_size, target_lang, out_path):
    cmd = [
        "python",
        os.path.join(nemo_dir, "examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py"),
        f"model_path={model_path}",
        f"dataset_manifest={manifest}",
        f"target_lang={target_lang}",
        f"att_context_size={att_context_size}",
        "decoder_type=rnnt",
        "strip_lang_tags=true",
        f"output_path={out_path}",
    ]
    subprocess.run(cmd, check=True)


def compute_wer(manifest, hyp_path):
    with open(manifest, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    with open(hyp_path, encoding="utf-8") as f:
        hyp_rows = [json.loads(l) for l in f]
    refs = [r["text"] for r in rows]
    hyps = [h["pred_text"] for h in hyp_rows]
    return jiwer.wer(refs, hyps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nemo_dir", default="./NeMo")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target_lang", default="hi-IN")
    parser.add_argument("--out_dir", default="./eval_outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("| Latency | att_context_size | Raw WER |")
    print("|---|---|---|")
    for label, ctx in LATENCY_LADDER:
        out_path = os.path.join(args.out_dir, f"hyp_{label}.json")
        run_streaming_infer(args.nemo_dir, args.model_path, args.manifest, ctx, args.target_lang, out_path)
        wer = compute_wer(args.manifest, out_path)
        print(f"| {label} | {ctx} | {wer*100:.2f}% |")


if __name__ == "__main__":
    main()
