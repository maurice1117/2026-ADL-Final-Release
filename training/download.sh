#!/usr/bin/env bash
# Download everything that is not in the submission zip, from public Hugging Face repos.
# No token needed. Revisions are pinned so a later upstream update cannot change the data.
#
#   bash download.sh [--cache-dir DIR] [--skip-model] [--skip-data]
#
#   --cache-dir DIR  where to put things (default: $ADL_CACHE_DIR or ./.cache; on Colab use a Drive path)
#   --skip-model     do not download Qwen/Qwen3.5-4B (e.g. the CPU data-audit notebook)
#   --skip-data      do not download the dataset
#
# Output:  DIR/data/train-00000-of-00001.parquet   (miulab/ADL26W-final-train @ DATASET_REVISION)
#          DIR/model/Qwen3.5-4B/                   (Qwen/Qwen3.5-4B @ MODEL_REVISION)
#          DIR/download_manifest.json              (revisions, sha256, sizes, timestamp)
set -euo pipefail

DATASET_ID="miulab/ADL26W-final-train"
DATASET_REVISION="fa0f94cff3eeed5bc54da597ad5c2a45ef491e45"
DATASET_FILE="data/train-00000-of-00001.parquet"
DATASET_SHA256="85e4824b750cb42d77513c16759b0860ee90b1d0e55b1c1cb87e184a29dfa815"
MODEL_ID="Qwen/Qwen3.5-4B"
MODEL_REVISION="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

CACHE_DIR="${ADL_CACHE_DIR:-./.cache}"
SKIP_MODEL=0
SKIP_DATA=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --skip-model) SKIP_MODEL=1; shift ;;
    --skip-data) SKIP_DATA=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # public repos only; never send credentials
mkdir -p "$CACHE_DIR"
CACHE_DIR="$(cd "$CACHE_DIR" && pwd)"
PY="$(command -v python3 || command -v python || true)"

sha256_of() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

DATA_STATUS="skipped"; MODEL_STATUS="skipped"; DATA_PATH=""; MODEL_PATH=""

if [ "$SKIP_DATA" = 0 ]; then
  DATA_PATH="$CACHE_DIR/$DATASET_FILE"
  mkdir -p "$(dirname "$DATA_PATH")"
  if [ -f "$DATA_PATH" ] && [ "$(sha256_of "$DATA_PATH")" = "$DATASET_SHA256" ]; then
    DATA_STATUS="cached"
  else
    URL="https://huggingface.co/datasets/$DATASET_ID/resolve/$DATASET_REVISION/$DATASET_FILE"
    echo "Downloading $DATASET_ID @ $DATASET_REVISION ..."
    curl -fL --retry 5 --retry-delay 3 -C - -o "$DATA_PATH" "$URL"
    GOT="$(sha256_of "$DATA_PATH")"
    if [ "$GOT" != "$DATASET_SHA256" ]; then
      echo "sha256 mismatch for $DATA_PATH: got $GOT, expected $DATASET_SHA256" >&2
      rm -f "$DATA_PATH"; exit 1
    fi
    DATA_STATUS="downloaded"
  fi
fi

if [ "$SKIP_MODEL" = 0 ]; then
  MODEL_PATH="$CACHE_DIR/model/Qwen3.5-4B"
  [ -n "$PY" ] || { echo "python is required to download the model" >&2; exit 1; }
  echo "Downloading $MODEL_ID @ $MODEL_REVISION ..."
  "$PY" - "$MODEL_ID" "$MODEL_REVISION" "$MODEL_PATH" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
mid, rev, dest = sys.argv[1:4]
snapshot_download(repo_id=mid, revision=rev, local_dir=dest, token=False)
PYEOF
  MODEL_STATUS="downloaded"
fi

cat > "$CACHE_DIR/download_manifest.json" <<JSON
{
  "dataset_id": "$DATASET_ID",
  "dataset_revision": "$DATASET_REVISION",
  "dataset_file": "$DATA_PATH",
  "dataset_sha256": "$DATASET_SHA256",
  "dataset_status": "$DATA_STATUS",
  "model_id": "$MODEL_ID",
  "model_revision": "$MODEL_REVISION",
  "model_path": "$MODEL_PATH",
  "model_status": "$MODEL_STATUS",
  "downloaded_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON
echo "dataset: $DATA_STATUS ($DATASET_ID @ $DATASET_REVISION); model: $MODEL_STATUS"
echo "manifest: $CACHE_DIR/download_manifest.json"
