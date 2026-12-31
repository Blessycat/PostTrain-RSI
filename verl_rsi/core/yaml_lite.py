"""Compatibility imports including the legacy parser override for offline campaigns."""
from pathlib import Path

from posttrain_rsi.workflows.yaml_lite import _load_lite, _pyyaml, dump_yaml, save_yaml_file


def load_yaml(text):
    return _pyyaml.safe_load(text) if _pyyaml is not None else _load_lite(text)


def load_yaml_file(path):
    return load_yaml(Path(path).read_text(encoding="utf-8"))
