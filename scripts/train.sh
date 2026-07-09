#!/usr/bin/env bash
set -e

NEMOTRON_CKPT=${NEMOTRON_CKPT:-nemotron-3.5-asr-streaming-0.6b.nemo}
MANIFEST_DIR=${MANIFEST_DIR:-./manifests}
NEMO_DIR=${NEMO_DIR:-./NeMo}

python "$NEMO_DIR/examples/asr/speech_to_text_finetune.py" \
  --config-path=../configs \
  --config-name=fastconformer_transducer_bpe_streaming_prompt_urdu \
  init_from_nemo_model="$NEMOTRON_CKPT" \
  model.train_ds.manifest_filepath="$MANIFEST_DIR/train_manifest.json" \
  model.validation_ds.manifest_filepath="$MANIFEST_DIR/dev_manifest.json" \
  model.test_ds.manifest_filepath="$MANIFEST_DIR/test_manifest.json" \
  trainer.devices=1 \
  trainer.precision=bf16-mixed \
  exp_manager.exp_dir=./experiments
