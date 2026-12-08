#!/bin/bash
# Step 15d, login node (internet), after 00_setup.sh: download the pinned WikiText-2 raw test parquet
# (Salesforce/wikitext @ b08601e0..., wikitext-2-raw-v1/test-00000-of-00001.parquet, SHA-256 checked) into
# $RESULTS_DIR/inputs/hf-cache, tokenize it with the snapshot tokenizer -> $RESULTS_DIR/inkling2/setup/wikitext.json.
#   bash hpc/00c_setup_wikitext.sh
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
python scripts/hpc_inkling2.py setup-wikitext
echo "== WikiText-2 ready: $RESULTS_DIR/inkling2/setup/wikitext.json"
