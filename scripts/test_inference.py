#!/usr/bin/env python3
"""
Test inference on a deployed Roboflow RF-DETR model.

Usage:
    python scripts/test_inference.py --model-id my-project/1 --image test.jpg
    python scripts/test_inference.py --config config/default.yaml --image test.jpg
    python scripts/test_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config_loader import get_nested, load_config
from src.inference import results_to_detections, run_inference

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
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Roboflow model ID in format 'project_id/version'",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path or URL to image for inference",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Roboflow API key (or set ROBOFLOW_API_KEY env var)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save annotated output image",
    )
    args = parser.parse_args()

    # Load config if provided
    config = {}
    if args.config:
        config = load_config(args.config)

    # Resolve parameters
    model_id = args.model_id
    if not model_id:
        project_id = get_nested(config, "roboflow", "project_id")
        version = get_nested(config, "roboflow", "version")
        if project_id and version:
            model_id = f"{project_id}/{version}"

    confidence = args.confidence or get_nested(
        config, "inference", "confidence_threshold", default=0.5
    )
    api_key = args.api_key or get_nested(config, "roboflow", "api_key")

    if not model_id:
        parser.error(
            "--model-id is required (or set roboflow.project_id and "
            "roboflow.version in config)"
        )

    logger.info("=" * 60)
    logger.info("RF-DETR Roboflow Inference Test")
    logger.info("=" * 60)
    logger.info("Model ID: %s", model_id)
    logger.info("Image: %s", args.image)
    logger.info("Confidence threshold: %.2f", confidence)

    # Run inference
    results = run_inference(
        model_id=model_id,
        image=args.image,
        confidence=confidence,
        api_key=api_key,
    )

    # Convert to detections and display
    detections = results_to_detections(results)
    logger.info("Detections found: %d", len(detections))

    if len(detections) > 0:
        for i, (xyxy, conf, cls_id) in enumerate(
            zip(detections.xyxy, detections.confidence, detections.class_id)
        ):
            label = (
                detections.data.get("class_name", [None])[i]
                if hasattr(detections, "data") and detections.data
                else str(cls_id)
            )
            logger.info(
                "  [%d] class=%s  confidence=%.3f  box=[%.1f, %.1f, %.1f, %.1f]",
                i, label, conf, *xyxy,
            )

    # Save annotated image if requested
    if args.save:
        import cv2
        import supervision as sv

        image = cv2.imread(args.image)
        if image is not None:
            annotator = sv.BoxAnnotator()
            annotated = annotator.annotate(scene=image.copy(), detections=detections)
            cv2.imwrite(args.save, annotated)
            logger.info("Annotated image saved to: %s", args.save)
        else:
            logger.warning("Could not load image for annotation: %s", args.image)

    logger.info("=" * 60)
    logger.info("Inference test complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
