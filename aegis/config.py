
"""Which layers are on. Ablation configs in configs/*.yaml override these."""

import os
import threading
from contextlib import contextmanager
from pathlib import Path

import yaml

DEFAULT = {
    "J": True,
    "LINE1": True,
    "QGATE": True,
    "CLASSICAL": False,
    "D": True,
    "T": True,
    "H": True,
    "M": True,
}

CFG = dict(DEFAULT)
_CONFIG_LOCK = threading.RLock()


def use(path_or_dict):
    """Switch config at runtime (the eval runner calls this per config)."""
    data = (
        path_or_dict
        if isinstance(path_or_dict, dict)
        else yaml.safe_load(Path(path_or_dict).read_text(encoding="utf-8"))
    )

    with _CONFIG_LOCK:
        CFG.clear()
        CFG.update(DEFAULT)
        CFG.update(data or {})


@contextmanager
def scoped(path_or_dict):
    """Temporarily apply a configuration and restore the previous one."""
    data = (
        path_or_dict
        if isinstance(path_or_dict, dict)
        else yaml.safe_load(Path(path_or_dict).read_text(encoding="utf-8"))
    )

    with _CONFIG_LOCK:
        previous = dict(CFG)
        try:
            CFG.clear()
            CFG.update(DEFAULT)
            CFG.update(data or {})
            yield CFG
        finally:
            CFG.clear()
            CFG.update(previous)


if os.environ.get("AEGIS_CONFIG"):
    use(os.environ["AEGIS_CONFIG"])

