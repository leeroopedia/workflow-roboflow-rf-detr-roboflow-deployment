#!/usr/bin/env python3
"""
Deploy a trained RF-DETR model to Roboflow for serverless inference.

Usage:
    python scripts/deploy.py --config config/default.yaml
    python scripts/deploy.py --checkpoint model.pth --workspace my-ws --project my-proj --version 1
    python scripts/deploy.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config_loader import get_nested, load_config
from src.deployer import deploy_model
from src.model_loader import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained model checkpoint (.pth file)",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default=None,
        choices=["nano", "small", "medium", "base", "large"],
        help="RF-DETR model size variant (default: base)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to load model on (default: cpu)",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Roboflow workspace name",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Roboflow project ID",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Roboflow project version number",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Roboflow API key (or set ROBOFLOW_API_KEY env var)",
    )
    args = parser.parse_args()

    # Load config file if provided
    config = {}
    if args.config:
        config = load_config(args.config)

    # Resolve parameters (CLI flags override config file)
    checkpoint = args.checkpoint or get_nested(config, "model", "checkpoint")
    model_size = args.model_size or get_nested(config, "model", "size", default="base")
    device = args.device or get_nested(config, "model", "device", default="cpu")
    workspace = args.workspace or get_nested(config, "roboflow", "workspace")
    project_id = args.project or get_nested(config, "roboflow", "project_id")
    version = args.version or get_nested(config, "roboflow", "version")
    api_key = args.api_key or get_nested(config, "roboflow", "api_key")

    # Validate required parameters
    if not checkpoint:
        parser.error("--checkpoint is required (or set model.checkpoint in config)")
    if not workspace:
        parser.error("--workspace is required (or set roboflow.workspace in config)")
    if not project_id:
        parser.error("--project is required (or set roboflow.project_id in config)")
    if not version:
        parser.error("--version is required (or set roboflow.version in config)")

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.exists():
        logger.error("Checkpoint file not found: %s", checkpoint)
        sys.exit(1)

    # Step 1: Load the trained model
    logger.info("=" * 60)
    logger.info("RF-DETR Roboflow Deployment")
    logger.info("=" * 60)

    model = load_model(
        size=model_size,
        checkpoint=str(checkpoint_path),
        device=device,
    )

    # Step 2: Deploy to Roboflow
    deploy_model(
        model=model,
        workspace=workspace,
        project_id=project_id,
        version=str(version),
        api_key=api_key,
    )

    logger.info("=" * 60)
    logger.info("Deployment complete!")
    logger.info(
        "Run inference with: python scripts/test_inference.py "
        "--model-id %s/%s", project_id, version,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
