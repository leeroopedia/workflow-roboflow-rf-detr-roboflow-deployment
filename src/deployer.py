"""
Deploy RF-DETR models to the Roboflow platform.

Handles authentication, weight packaging, and upload to a Roboflow
project version for serverless cloud inference.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def validate_credentials(api_key: Optional[str] = None) -> str:
    """
    Resolve and validate the Roboflow API key.

    Args:
        api_key: Roboflow API key. If None, reads from the
            ROBOFLOW_API_KEY environment variable.

    Returns:
        The resolved API key string.

    Raises:
        ValueError: If no API key is found.
    """
    if api_key is None:
        api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise ValueError(
            "Roboflow API key is required. Provide it via the --api-key flag "
            "or set the ROBOFLOW_API_KEY environment variable."
        )
    return api_key


def deploy_model(
    model,
    workspace: str,
    project_id: str,
    version: str,
    api_key: Optional[str] = None,
    size: Optional[str] = None,
) -> None:
    """
    Deploy a trained RF-DETR model to Roboflow.

    This packages the model weights and architecture metadata, uploads
    them to the specified Roboflow project version, and makes the model
    available through Roboflow's serverless inference API.

    Args:
        model: An initialized RFDETR model instance with trained weights.
        workspace: Roboflow workspace name.
        project_id: Target Roboflow project ID.
        version: Project version number to deploy to.
        api_key: Roboflow API key. If None, reads from ROBOFLOW_API_KEY.
        size: Model size string override (e.g., 'rfdetr-base'). Required
            only for custom architectures where model.size is None.

    Raises:
        ValueError: If API key is missing or model size cannot be determined.

    Example:
        >>> from src.model_loader import load_model
        >>> model = load_model("base", "checkpoint.pth")
        >>> deploy_model(model, "my-workspace", "my-project", "1")
    """
    resolved_key = validate_credentials(api_key)

    logger.info(
        "Deploying model to Roboflow: workspace=%s, project=%s, version=%s",
        workspace, project_id, version,
    )

    model.deploy_to_roboflow(
        workspace=workspace,
        project_id=project_id,
        version=version,
        api_key=resolved_key,
        size=size,
    )

    logger.info(
        "Model deployed successfully! "
        "Access it at: https://app.roboflow.com/%s/%s/%s",
        workspace, project_id, version,
    )
