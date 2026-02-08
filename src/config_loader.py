"""
Load and validate YAML configuration files.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing the configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info("Loading configuration from: %s", config_path)
    with open(path) as f:
        config = yaml.safe_load(f)

    return config


def get_nested(config: Dict[str, Any], *keys, default=None):
    """
    Safely get a nested value from a config dictionary.

    Args:
        config: Configuration dictionary.
        *keys: Sequence of keys to traverse.
        default: Default value if any key is missing.

    Returns:
        The nested value or the default.

    Example:
        >>> cfg = {"model": {"size": "base"}}
        >>> get_nested(cfg, "model", "size")
        'base'
    """
    current = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current
