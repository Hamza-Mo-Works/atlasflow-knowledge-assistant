"""Standard-library logging setup."""

import logging

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_HANDLER_NAME = "atlasflow-console"


def configure_logging(level: str = "INFO") -> None:
    """Configure console logging for the ``atlasflow`` logger tree.

    Safe to call repeatedly: the handler is added once and only the level
    is updated on later calls. Never log Settings objects or secret values.
    """
    logger = logging.getLogger("atlasflow")
    logger.setLevel(level.upper())
    if not any(h.get_name() == _HANDLER_NAME for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
    logger.propagate = False
