# urdu-asr-streaming

Fine-tune NVIDIA's `nemotron-3.5-asr-streaming-0.6b` for Urdu (ur-PK), which is not one of its 40 supported locales. Same recipe as the Frisian fine-tune (Wassenaar, 2026), adapted for a single 20GB card and `khawajaaliarshad/common-voice-urdu-processed-expanded`.

## Layout

```
data/prepare_dataset.py    HF dataset -> NeMo manifests, speaker-disjoint split
data/quality_filter.py     self-bootstrap CTC/RNNT quality filter
configs/*.yaml             finetune config, d_model corrected to 512, batch tuned for 20GB
scripts/train.sh           launches speech_to_text_finetune.py
scripts/eval_streaming.py  runs the full latency ladder, reports raw WER
```

## Step 0 — get the base checkpoint

```
huggingface-cli download nvidia/nemotron-3.5-asr-streaming-0.6b --local-dir ./ckpt
git clone https://github.com/NVIDIA/NeMo.git
```

## Step 1 — language slot

Urdu isn't in the 40-locale prompt embedding. Nearest phonetic neighbour riding the same script family as Frisian→Dutch is Urdu→Hindi: same spoken language (Hindustani), near-identical phonology, different script (Perso-Arabic vs Devanagari) — the encoder doesn't see script, only audio, so this is a clean phonetic warm start. `target_lang=hi-IN` is hardcoded through this repo. After fine-tuning, hi-IN no longer means Hindi for this checkpoint — it means Urdu. Any Devanagari-trained decoding bias is irrelevant since the tokenizer stays frozen and Urdu text supervision overwrites the output distribution.

## Step 2 — build manifests

```
python data/prepare_dataset.py \
  --dataset khawajaaliarshad/common-voice-urdu-processed-expanded \
  --out_dir ./manifests \
  --target_lang hi-IN
```

Splits by `client_id` so no speaker leaks across train/dev/test. If the source dataset already ships train/validation/test splits, those are used directly instead.

## Step 3 — optional quality filter

Only run this if the "expanded" slice includes unvalidated/noisy clips. Uses the base model itself, zero-shot in hi-IN mode, as the CTC-style quality check (no Urdu wav2vec2 teacher model assumed available):

```
python data/quality_filter.py \
  --manifest_in ./manifests/train_manifest.json \
  --manifest_out ./manifests/train_manifest.filtered.json \
  --cer_threshold 0.6
```

Threshold is looser than the Frisian post's 0.25 because the filter model has never seen Urdu — it's scoring against its own untrained zero-shot output, not a trained teacher. Tighten once you have a checkpoint to re-filter with.

## Step 4 — fine-tune

20GB reality check: the Frisian run used `batch_duration=200` on an A100. On a 20GB card (RTX 4000 Ada class, ~19.5GB usable) that OOMs with this 0.6B model's activations at bf16. Config drops to `batch_duration=100` with `accumulate_grad_batches=2` to keep the same effective batch size, everything else unchanged from the by-the-book recipe:

- `init_from_nemo_model` from the base checkpoint
- AdamW, base LR 0.1, NoamAnnealing, weight_decay=0.001
- `d_model=512` corrected (config template defaults to 1024; actual encoder dim is 512 — NoamAnnealing peak LR scales as `d_model^-0.5`, so this isn't cosmetic)
- tokenizer reused unchanged (`update_tokenizer: false`) — valid under the <50h guideline if your filtered set stays under that
- fixed `max_steps=8000`, not epochs

```
export NEMOTRON_CKPT=./ckpt/nemotron-3.5-asr-streaming-0.6b.nemo
export MANIFEST_DIR=./manifests
export NEMO_DIR=./NeMo
bash scripts/train.sh
```

If you still OOM: drop `batch_duration` to 60–80, or set `trainer.accumulate_grad_batches` higher rather than raising `batch_duration` back up.

## Step 5 — evaluate the latency ladder

```
python scripts/eval_streaming.py \
  --nemo_dir ./NeMo \
  --model_path ./experiments/urdu_streaming_asr/checkpoints/urdu_streaming_asr.nemo \
  --manifest ./manifests/test_manifest.json \
  --target_lang hi-IN
```

Reports raw WER (no text normalization — script variants, diacritics, punctuation all count) at `[56,0]` through `[56,13]`, same checkpoint, no retraining per operating point.

## What this repo deliberately does NOT do

**No replay.** Like the Frisian run, no Hindi/other-locale audio is blended back in. This model will forget its other 39 locales and try to transcribe most input as Urdu-via-hi-IN. If you need to preserve multilingual capability, mix in a slice of the original 40-locale training data during fine-tuning — that's the single omission that matters most here, not a recommendation.

**No claim about eventual WER.** Urdu-Hindi phonetic distance is smaller than Frisian-Dutch, so the same recipe *should* transfer at least as well — but that's a hypothesis this repo lets you test, not a result already in hand.

## Honest dataset caveats

Whatever `khawajaaliarshad/common-voice-urdu-processed-expanded` inherits from Common Voice Urdu applies here: read speech, sentence repetition, demographic skew, and any residual label noise in unvalidated clips not already cleaned by the "processed-expanded" step. Check the dataset card before trusting split sizes blindly — `prepare_dataset.py` falls back to a client_id-disjoint split only if the dataset doesn't already provide one.
