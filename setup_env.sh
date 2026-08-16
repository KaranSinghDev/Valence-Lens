#!/usr/bin/env bash
# Create the project venv and install all libraries. Run once from this folder:
#   bash setup_env.sh
# Then activate it in every new shell with:  source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel

# GPU build of torch for CUDA 12.4 (works on the RTX 4050 via the WSL2 NVIDIA driver)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt

echo "----- verify -----"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
import transformers, bitsandbytes, huggingface_hub
print("transformers:", transformers.__version__)
print("bitsandbytes:", bitsandbytes.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
PY
echo "DONE. Activate with: source .venv/bin/activate"
