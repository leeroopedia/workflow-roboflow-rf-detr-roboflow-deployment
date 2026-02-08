"""
Run inference on deployed RF-DETR models via the Roboflow Inference SDK.

After deploying a model to Roboflow, this module provides utilities to
run predictions through the cloud API or a local Inference server.
"""

import logging
from typing import Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


def run_inference(
    model_id: str,
    image: Union[str, np.ndarray],
    confidence: float = 0.5,
    api_key: Optional[str] = None,
) -> dict:
    """
    Run inference on an image using a deployed Roboflow model.

    Args:
        model_id: Roboflow model identifier in the format
            'project_id/version' (e.g., 'my-project/1').
        image: Image to run inference on. Can be a file path, URL,
            or numpy array.
        confidence: Minimum confidence threshold for detections.
        api_key: Roboflow API key. If None, reads from ROBOFLOW_API_KEY.

    Returns:
        A dictionary containing detection results with bounding boxes,
        class labels, and confidence scores.

    Example:
        >>> results = run_inference("my-project/1", "test_image.jpg")
        >>> print(results)
    """
    import os

    from inference import get_model

    if api_key is None:
        api_key = os.getenv("ROBOFLOW_API_KEY")
    if api_key:
        os.environ["ROBOFLOW_API_KEY"] = api_key

    logger.info("Loading deployed model: %s", model_id)
    model = get_model(model_id)

    logger.info("Running inference on image...")
    results = model.infer(image, confidence=confidence)

    logger.info("Inference complete. Found %d predictions.", len(results[0].predictions) if results else 0)
    return results


def results_to_detections(results):
    """
    Convert Roboflow inference results to supervision Detections.

    Args:
        results: Inference results from run_inference().

    Returns:
        A supervision.Detections object for visualization and analysis.

    Example:
        >>> results = run_inference("my-project/1", "image.jpg")
        >>> detections = results_to_detections(results)
    """
    import supervision as sv

    if not results:
        logger.warning("No results to convert.")
        return sv.Detections.empty()

    detections = sv.Detections.from_inference(results[0])
    logger.info(
        "Converted %d detections to supervision format.", len(detections)
    )
    return detections
