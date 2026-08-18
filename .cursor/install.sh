#!/usr/bin/env bash
# Idempotent dependency bootstrap for the Loop Holonomy deepfake-detection repo.
# Runs from the repository root after checkout. Cloud Agent VMs here have no GPU,
# so PyTorch is installed from the CPU wheel index.
set -euo pipefail

python3 -m pip install --upgrade pip

# PyTorch / torchvision (CPU wheels). requirements.txt only asks for >=2.0.0 and
# defers to pytorch.org for the install command; the CPU index keeps the image
# lean on GPU-less VMs. If a GPU host is used later, install a CUDA build instead.
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Core project dependencies (numpy, scipy, scikit-learn, pillow, matplotlib,
# seaborn, tqdm). torch>=2.0.0 is already satisfied above.
python3 -m pip install -r requirements.txt

# OpenAI CLIP is required by the encoders module but is installed from git
# (see requirements.txt notes). ftfy/regex are its runtime deps.
python3 -m pip install ftfy regex git+https://github.com/openai/CLIP.git

# Dataset tooling used by scripts/data_prep and for fetching benchmark data
# (e.g. CIFAKE) at runtime.
python3 -m pip install huggingface_hub datasets

echo "Install complete. Verifying imports..."
python3 - <<'PY'
import torch, torchvision, numpy, scipy, sklearn, PIL, matplotlib, seaborn, tqdm, clip
from deepfake_guard.embeddings.encoders import get_encoder
from deepfake_guard.features.production.holonomy_v18 import HolonomyV18
assert HolonomyV18().total_dim == 126
print(f"OK  torch={torch.__version__}  sklearn={sklearn.__version__}  clip_models={len(clip.available_models())}")
PY
