#!/usr/bin/env bash
set -e

# ======================================================
# Machine Learning Competition Bootstrap Script
# ------------------------------------------------------
# Creates folder structure + UV env + W&B setup
# Usage: bash setup.sh [project_name]
# ======================================================

PROJECT_NAME=${1:-"ml-competition"}

echo "🚀 Setting up new ML competition project: $PROJECT_NAME"

# --- Create folder structure ---
mkdir -p $PROJECT_NAME/{data/{raw,interim,processed,external},notebooks,src/{data,features,models,utils},experiments,scripts,configs,outputs/{submissions,figures}}

# --- Initialize files ---
touch $PROJECT_NAME/README.md
touch $PROJECT_NAME/requirements.txt
touch $PROJECT_NAME/.gitignore

# --- .gitignore ---
cat <<EOF > $PROJECT_NAME/.gitignore
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
*.pkl
*.parquet

# Data
data/
!data/.gitkeep

# Notebooks
.ipynb_checkpoints

# Experiments
experiments/
!experiments/.gitkeep

# Outputs
outputs/
!outputs/.gitkeep

# Environment
.venv/
EOF

find $PROJECT_NAME -type d -empty -exec touch {}/.gitkeep \;

# --- Base YAML Config ---
cat <<EOF > $PROJECT_NAME/configs/base.yaml
data:
  train_path: data/processed/train.csv
  valid_path: data/processed/valid.csv

model:
  name: lightgbm
  params:
    num_leaves: 64
    learning_rate: 0.05
    n_estimators: 500

wandb:
  project: ${PROJECT_NAME}
  entity: "your_wandb_username"

output:
  dir: experiments/exp001/
EOF

# --- Sample Training Script with W&B ---
cat <<'EOF' > $PROJECT_NAME/src/models/train_model.py
import yaml
import wandb
import time
import numpy as np

def main(config_path="configs/base.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    wandb.init(
        project=cfg["wandb"]["project"],
        entity=cfg["wandb"]["entity"],
        config=cfg,
    )

    print("🚀 Training model:", cfg["model"]["name"])
    for epoch in range(5):
        loss = np.exp(-epoch / 2) + np.random.rand() * 0.05
        acc = 1 - loss / 2
        wandb.log({"epoch": epoch, "loss": loss, "accuracy": acc})
        print(f"Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc:.4f}")
        time.sleep(0.5)

    print("✅ Training complete.")
    wandb.finish()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
EOF

# --- Basic pipeline runner ---
cat <<'EOF' > $PROJECT_NAME/scripts/run_pipeline.sh
#!/usr/bin/env bash
set -e

echo "🧹 Preprocessing data..."
python src/data/preprocess.py --config configs/base.yaml || echo "⚠️ Missing preprocess.py"

echo "🔧 Building features..."
python src/features/build_features.py --config configs/base.yaml || echo "⚠️ Missing build_features.py"

echo "🤖 Training model (W&B enabled)..."
python src/models/train_model.py --config configs/base.yaml

echo "📊 Evaluating model..."
python src/models/evaluate_model.py --config configs/base.yaml || echo "⚠️ Missing evaluate_model.py"

echo "✅ Pipeline complete!"
EOF
chmod +x $PROJECT_NAME/scripts/run_pipeline.sh

# --- Makefile ---
cat <<EOF > $PROJECT_NAME/Makefile
setup:
\tbash setup.sh

run:
\tbash scripts/run_pipeline.sh

clean:
\trm -rf data/processed/* experiments/* outputs/* || true

EOF

# --- UV environment setup ---
cd $PROJECT_NAME

if ! command -v uv &> /dev/null; then
  echo "❌ uv not found. Install with:"
  echo "   curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

echo "📦 Creating Python environment with uv..."
uv init --package "$PROJECT_NAME" --python 3.11 --no-readme

echo "📦 Installing dependencies..."
uv add numpy pandas scikit-learn pyyaml jupyter matplotlib lightgbm tqdm wandb

# --- Sample Notebook ---
cat <<EOF > notebooks/00_exploration.ipynb
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["# Exploration Notebook\\nStart your EDA here."]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
EOF

# --- Final message ---
echo ""
echo "🎉 Setup complete!"
echo "👉 cd $PROJECT_NAME"
echo "👉 uv run jupyter lab"
echo "👉 bash scripts/run_pipeline.sh"
echo ""
echo "⚙️  To enable Weights & Biases:"
echo "   1. Run: uv run wandb login"
echo "   2. Use your API key from https://wandb.ai/authorize"
echo ""
