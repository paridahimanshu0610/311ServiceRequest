"""Tiny logging helper."""
import logging as _logging

_CONFIGURED = False


def get_logger(name: str) -> _logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        _logging.basicConfig(
            level=_logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        _CONFIGURED = True
    return _logging.getLogger(name)