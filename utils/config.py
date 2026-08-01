import logging

import yaml

logger = logging.getLogger(__name__)


# Fallback used when the requested config file is missing or unreadable.
CONFIG_SIMPLE = {
    "vocab_size": 65,
    "dims": 64,
    "num_heads": 4,
    "num_layers": 2,
    "dropout": 0,
    "context_len": 32,
    "batch_size": 16,
    "num_epochs": 20,
    "temperature": 1.0,
}


def load_config(path, fallback=None):
    """Load a YAML config file, falling back to the simple config if it can't be read."""
    fallback = CONFIG_SIMPLE if fallback is None else fallback
    try:
        with open(path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError(f"Expected a mapping, got {type(config).__name__}")
    except (OSError, ValueError, yaml.YAMLError) as error:
        logger.warning("Could not load config from %s (%s); using the simple config.", path, error)
        return dict(fallback)

    logger.info("Loaded config from %s", path)
    return config
