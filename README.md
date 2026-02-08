# RF-DETR Roboflow Deployment

> Deploy a fine-tuned RF-DETR object detection model to Roboflow for serverless cloud inference.

## Overview

### What is this?

This workflow takes a trained [RF-DETR](https://github.com/roboflow/rf-detr) model and deploys it to the [Roboflow](https://roboflow.com) platform. Once deployed, the model is available as a serverless API — you send images, you get back object detection results — without managing any GPU servers or infrastructure.

### Why use this?

After training an RF-DETR model on a custom dataset, you need a way to serve it in production. Setting up GPU inference infrastructure is expensive and complex. This workflow handles the packaging and upload so your model becomes instantly available through Roboflow's managed inference API, Roboflow Workflows, or local on-device deployment via the Roboflow Inference SDK.

### When to use this?

Use this workflow when you have a trained RF-DETR checkpoint and need to:

- Serve the model as an API without managing infrastructure
- Integrate the model into a Roboflow Workflow (multi-step vision pipeline)
- Share the model with a team via the Roboflow platform
- Download weights for on-device deployment

**Example use cases:**
- Deploy a custom defect detection model for a manufacturing quality control system
- Ship a trained wildlife detector to a Roboflow-powered camera trap pipeline
- Make a fine-tuned safety equipment detector available as a REST API for mobile apps

---

## Quick Start

### Prerequisites

- Python 3.10+
- A trained RF-DETR model checkpoint (`.pth` file) from the [Custom Dataset Finetuning](https://github.com/roboflow/rf-detr) workflow
- A [Roboflow](https://roboflow.com) account with a workspace and project set up

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-roboflow-rf-detr-roboflow-deployment.git
cd workflow-roboflow-rf-detr-roboflow-deployment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your Roboflow API key
export ROBOFLOW_API_KEY="your_api_key_here"

# Deploy a trained model
python scripts/deploy.py \
    --checkpoint path/to/checkpoint_best_total.pth \
    --model-size base \
    --workspace my-workspace \
    --project my-project \
    --version 1

# Test inference on the deployed model
python scripts/test_inference.py \
    --model-id my-project/1 \
    --image path/to/test_image.jpg
```

---

## Project Structure

```
workflow-roboflow-rf-detr-roboflow-deployment/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore
├── config/
│   └── default.yaml           # Default deployment configuration
├── src/
│   ├── __init__.py
│   ├── model_loader.py        # Load RF-DETR models by size variant
│   ├── deployer.py            # Deploy model to Roboflow platform
│   ├── inference.py           # Run inference on deployed models
│   └── config_loader.py       # YAML configuration loading utility
└── scripts/
    ├── deploy.py              # Main deployment entry point
    └── test_inference.py      # Test deployed model inference
```

**Why this structure?** This is a deployment/MLOps workflow with distinct concerns: loading a trained model, deploying it to a platform, and verifying it works via inference. The `src/` directory separates these responsibilities into focused modules, while `scripts/` provides CLI entry points. The `config/` directory holds deployment parameters that change between environments.

---

## Configuration

You can configure the workflow using either a YAML config file or command-line flags. CLI flags override config file values.

### Config File

Edit `config/default.yaml`:

```yaml
roboflow:
  api_key: null            # Or set ROBOFLOW_API_KEY env var
  workspace: "my-workspace"
  project_id: "my-project"
  version: "1"

model:
  size: "base"             # nano, small, medium, base, large
  checkpoint: "checkpoint_best_total.pth"
  device: "cpu"
```

Then run:

```bash
python scripts/deploy.py --config config/default.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.size` | RF-DETR model variant (nano/small/medium/base/large) | `base` |
| `model.checkpoint` | Path to trained `.pth` checkpoint file | — |
| `model.device` | Device for loading model weights (`cpu` or `cuda`) | `cpu` |
| `roboflow.workspace` | Roboflow workspace name | — |
| `roboflow.project_id` | Target Roboflow project ID | — |
| `roboflow.version` | Project version number to deploy to | — |
| `roboflow.api_key` | Roboflow API key (prefer env var) | `ROBOFLOW_API_KEY` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Your Roboflow Account

1. Create an account at [roboflow.com](https://roboflow.com) if you don't have one.
2. Create a project (or use an existing one) in your workspace.
3. Note your **workspace name**, **project ID**, and **version number** from the dashboard URL.
4. Get your API key from **Settings > API Keys** in the Roboflow dashboard.

```bash
export ROBOFLOW_API_KEY="your_key_here"
```

#### 2. Deploy Your Trained Model

```bash
python scripts/deploy.py \
    --checkpoint path/to/checkpoint_best_total.pth \
    --model-size base \
    --workspace my-workspace \
    --project my-project \
    --version 1
```

The deployment:
- Loads the RF-DETR model with your trained weights
- Packages the model state dict and architecture metadata into a `weights.pt` file
- Authenticates with Roboflow and uploads to the specified project version
- Cleans up temporary files after upload

#### 3. Test Inference

```bash
python scripts/test_inference.py \
    --model-id my-project/1 \
    --image path/to/test.jpg \
    --confidence 0.5
```

Save annotated output:

```bash
python scripts/test_inference.py \
    --model-id my-project/1 \
    --image test.jpg \
    --save output_annotated.jpg
```

### Advanced Options

#### Using a Config File

```bash
python scripts/deploy.py --config config/default.yaml
```

#### Overriding Config with CLI Flags

CLI flags take precedence over config values:

```bash
python scripts/deploy.py \
    --config config/default.yaml \
    --model-size large \
    --version 2
```

#### Deploying Segmentation Models

RF-DETR segmentation variants are also supported. Use the appropriate model size (the `rfdetr` package handles segmentation model classes):

```bash
python scripts/deploy.py \
    --checkpoint seg_checkpoint.pth \
    --model-size medium \
    --workspace my-workspace \
    --project my-seg-project \
    --version 1
```

---

## Workflow Diagram

```
┌──────────────────────┐
│ 1. Prepare Roboflow  │  Set up API key, workspace, project
│    Account           │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ 2. Load Trained      │  Instantiate RF-DETR with checkpoint weights
│    Model             │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ 3. Deploy to         │  Package weights + metadata, upload via SDK
│    Roboflow          │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ 4. Run Inference     │  Test predictions via Roboflow Inference SDK
│    via Roboflow      │
└──────────────────────┘
```

---

## References

- [RF-DETR Repository](https://github.com/roboflow/rf-detr) — Source implementation
- [RF-DETR Deployment Docs](https://rfdetr.roboflow.com/learn/deploy/) — Official deployment guide
- [Roboflow API Docs](https://docs.roboflow.com) — Roboflow platform documentation
- [Roboflow Inference SDK](https://github.com/roboflow/inference) — Local and cloud inference library

---

## License

This project follows the licensing of [RF-DETR](https://github.com/roboflow/rf-detr) (Apache License 2.0).
