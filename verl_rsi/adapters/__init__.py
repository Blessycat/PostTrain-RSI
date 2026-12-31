"""Compatibility surface for existing installed adapters."""
from posttrain_rsi.adapters import (
    DEFAULT, Branch, Knob, RLAdapter, Setup, Trial, binding, installed, resolve, validate_scopes,
)


def scopes(cfg):
    return validate_scopes(cfg, binding(cfg))
