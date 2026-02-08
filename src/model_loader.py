"""
Load RF-DETR models of various sizes for deployment.

Provides a unified interface for instantiating any RF-DETR model variant
with trained checkpoint weights.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Mapping from size name to RF-DETR class
MODEL_SIZES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "base": "RFDETRBase",
    "large": "RFDETRLarge",
}


def load_model(
    size: str,
    checkpoint: str,
    device: str = "cpu",
    num_classes: Optional[int] = None,
):
    """
    Load an RF-DETR model with trained weights.

    Args:
        size: Model size variant (nano, small, medium, base, large).
        checkpoint: Path to the trained model checkpoint file (.pth).
        device: Device to load the model on ('cpu' or 'cuda').
        num_classes: Number of object classes. If None, uses the default
            from the checkpoint.

    Returns:
        An initialized RFDETR model instance with loaded weights.

    Raises:
        ValueError: If the model size is not recognized.
        FileNotFoundError: If the checkpoint file does not exist.

    Example:
        >>> model = load_model("base", "checkpoint_best_total.pth", device="cpu")
    """
    import rfdetr

    size_lower = size.lower()
    if size_lower not in MODEL_SIZES:
        raise ValueError(
            f"Unknown model size '{size}'. "
            f"Choose from: {', '.join(MODEL_SIZES.keys())}"
        )

    class_name = MODEL_SIZES[size_lower]
    model_class = getattr(rfdetr, class_name)

    kwargs = {
        "pretrain_weights": checkpoint,
        "device": device,
    }
    if num_classes is not None:
        kwargs["num_classes"] = num_classes

    logger.info(
        "Loading RF-DETR %s model from checkpoint: %s (device=%s)",
        size, checkpoint, device,
    )
    model = model_class(**kwargs)
    logger.info("Model loaded successfully.")
    return model
