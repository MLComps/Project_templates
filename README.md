# ML Competition Project Bootstrap

A production-ready setup script for machine learning competitions with support for iterative experimentation, Weights & Biases tracking, and fast execution workflows.

## Quick Start

```bash
# Run the setup script
bash init.sh my-competition-name

# Navigate to project
cd my-competition-name

# Start Jupyter Lab for notebooks
uv run jupyter lab

# Or run the full pipeline
bash scripts/run_pipeline.sh
```

## Prerequisites

- **uv**: Fast Python package installer
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- **NVIDIA GPU Setup** (optional, for GPU acceleration):
  ```bash
  bash setup_cuda.sh
  ```
  This script automatically detects NVIDIA GPUs and installs CUDA toolkit + drivers if needed.

- **Weights & Biases** (optional, for experiment tracking):
  ```bash
  uv run wandb login
  ```

## Project Structure

```
my-competition-name/
├── data/
│   ├── raw/              # Original, immutable data
│   ├── interim/          # Intermediate transformations
│   ├── processed/        # Final data ready for modeling
│   └── external/         # External datasets
├── notebooks/
│   └── 00_exploration.ipynb  # Numbered notebooks for workflow stages
├── src/
│   ├── data/             # Data loading and preprocessing
│   ├── features/         # Feature engineering
│   ├── models/           # Model training and evaluation
│   └── utils/            # Helper functions
├── experiments/          # Saved models, logs, experiment artifacts
├── scripts/              # Shell scripts for automation
│   └── run_pipeline.sh   # Full ML pipeline runner
├── configs/              # YAML configurations for experiments
│   └── base.yaml         # Base configuration
├── outputs/
│   ├── submissions/      # Competition submission files
│   └── figures/          # Plots and visualizations
├── Makefile              # Quick commands
└── requirements.txt      # Python dependencies (managed by uv)
```

## Workflow for Iterative Improvements

### 1. Exploration Phase (Notebooks)

Use numbered notebooks to track your workflow:

```
00_exploration.ipynb       # Initial EDA
01_baseline.ipynb          # Simple baseline model
02_feature_engineering.ipynb
03_model_comparison.ipynb
04_hyperparameter_tuning.ipynb
```

**Best practices:**
- Keep notebooks focused and modular
- Export reusable code to `src/` modules
- Use relative imports: `from src.features import build_features`

### 2. Development Phase (Python Scripts)

Convert notebook experiments to production code:

```bash
# Create modular scripts
src/data/preprocess.py
src/features/build_features.py
src/models/train_model.py
src/models/evaluate_model.py
```

**Structure example:**

```python
# src/features/build_features.py
import yaml
import pandas as pd

def create_features(df, config):
    # Your feature engineering logic
    return df

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Run your pipeline step
```

### 3. Experimentation Phase (Configs)

Track experiments using YAML configs:

```bash
configs/
├── base.yaml           # Baseline configuration
├── exp001.yaml         # First experiment
├── exp002.yaml         # Second experiment
└── best_model.yaml     # Best performing config
```

**Running experiments:**

```bash
# Experiment 1: LightGBM with default params
python src/models/train_model.py --config configs/exp001.yaml

# Experiment 2: XGBoost with tuned params
python src/models/train_model.py --config configs/exp002.yaml
```

## Running Different Script Formats

### Python Scripts

```bash
# Single script
uv run python src/models/train_model.py --config configs/base.yaml

# With arguments
uv run python src/data/preprocess.py --input data/raw/train.csv --output data/processed/train.csv
```

### Shell Scripts

```bash
# Full pipeline
bash scripts/run_pipeline.sh

# Make executable first
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh
```

### Jupyter Notebooks

```bash
# Interactive mode
uv run jupyter lab

# Run notebook from command line
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/01_baseline.ipynb

# Convert to script and run
uv run jupyter nbconvert --to script notebooks/01_baseline.ipynb
uv run python notebooks/01_baseline.py
```

### Using Makefile (Shortcuts)

```bash
make run      # Run full pipeline
make clean    # Clean processed data and experiments
```

## Fast Iteration Tips

### 1. Use UV for Lightning-Fast Dependency Management

```bash
# Add a package
uv add xgboost

# Add dev dependency
uv add --dev pytest

# Run without activating venv
uv run python script.py
```

### 2. Parallel Experimentation

Run multiple experiments in parallel:

```bash
# Terminal 1
uv run python src/models/train_model.py --config configs/exp001.yaml &

# Terminal 2
uv run python src/models/train_model.py --config configs/exp002.yaml &

# Terminal 3
uv run python src/models/train_model.py --config configs/exp003.yaml &
```

### 3. Cache Intermediate Results

Save preprocessed data to avoid recomputation:

```python
# In your scripts
import joblib

# Save
joblib.dump(processed_data, 'data/interim/preprocessed.pkl')

# Load
processed_data = joblib.load('data/interim/preprocessed.pkl')
```

### 4. Use Weights & Biases for Tracking

The setup includes W&B integration:

```python
import wandb

wandb.init(project="my-competition", config=cfg)
wandb.log({"metric": value})
wandb.finish()
```

**View results:**
```bash
wandb online  # or visit wandb.ai
```

## Environment Management

```bash
# Activate virtual environment
source .venv/bin/activate

# Or use uv run (no activation needed)
uv run python script.py

# Update all dependencies
uv sync

# Add new package
uv add package-name
```

## Git Workflow

```bash
# Initial commit
git init
git add .
git commit -m "Initial project setup"

# Create experiment branch
git checkout -b exp/lightgbm-v1

# Track configs and code, ignore data
# (.gitignore is already configured)
```

## Common Commands Cheatsheet

| Task | Command |
|------|---------|
| Setup new project | `bash init.sh project-name` |
| Start Jupyter | `uv run jupyter lab` |
| Run pipeline | `bash scripts/run_pipeline.sh` |
| Train model | `uv run python src/models/train_model.py --config configs/base.yaml` |
| Add package | `uv add package-name` |
| Clean outputs | `make clean` |
| W&B login | `uv run wandb login` |

## Experiment Tracking Best Practices

1. **Naming Convention:**
   - `exp001`, `exp002`, etc. for experiments
   - Use descriptive names: `exp001_lightgbm_baseline`

2. **Config Management:**
   - One config file per experiment
   - Track configs in git
   - Document what changed in commit messages

3. **Results Organization:**
   ```
   experiments/
   ├── exp001/
   │   ├── model.pkl
   │   ├── metrics.json
   │   └── submission.csv
   └── exp002/
   ```

4. **Submission Files:**
   - Save to `outputs/submissions/`
   - Name with timestamp: `submission_2024-11-06_001.csv`

## GPU Acceleration Setup

The `setup_cuda.sh` script automatically handles NVIDIA GPU setup:

### What it does:
1. Detects if an NVIDIA GPU is present
2. Checks if nvidia-smi is working
3. Installs NVIDIA drivers if needed (Ubuntu, Fedora, Arch supported)
4. Installs CUDA Toolkit (version 12.6 by default)
5. Configures environment variables automatically
6. Optionally installs cuDNN for deep learning
7. Optionally installs PyTorch with CUDA support

### Usage:
```bash
bash setup_cuda.sh
```

### After Installation:
```bash
# Verify NVIDIA drivers
nvidia-smi

# Verify CUDA toolkit
nvcc --version

# Test in Python
python -c "import torch; print(torch.cuda.is_available())"
```

### Manual CUDA version change:
Edit `setup_cuda.sh` and change:
```bash
CUDA_VERSION="12.6"  # Change to your preferred version
```

## Troubleshooting

### UV not found
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # or ~/.zshrc
```

### NVIDIA drivers not working after installation
```bash
# Reboot is required after driver installation
sudo reboot

# After reboot, verify
nvidia-smi
```

### CUDA toolkit not found
```bash
# Source the CUDA environment
source ~/.cuda_env

# Or restart your shell
exec $SHELL
```

### Import errors from notebooks
```python
# Add to notebook cell
import sys
sys.path.append('..')
from src.features import build_features
```

### Slow notebook execution
Convert to script and run:
```bash
jupyter nbconvert --to script notebook.ipynb
uv run python notebook.py
```

## Additional Resources

- [UV Documentation](https://github.com/astral-sh/uv)
- [Weights & Biases Guide](https://docs.wandb.ai/)
- [Competition Best Practices](https://www.kaggle.com/docs/competitions)

## License

MIT
