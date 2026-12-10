from .preprocessor.base_preprocessor import BasePreprocessor
from .preprocessor.implementations.mne_preprocessor_raw_to_haemo import (
    MnePreprocessorRawToHaemo,
)
from .preprocessor.implementations.mne_preprocessor_as_is import MnePreprocessorAsIs

from .fnirs_recording import FNIRSRecording
from .fnirs_dyad import FNIRSDyad
from .fnirs_study import FNIRSStudy
from .fnirs_step import FNIRSStep

__all__ = [
    "FNIRSRecording",
    "FNIRSDyad",
    "FNIRSStudy",
    "FNIRSStep",
    "BasePreprocessor",
    "MnePreprocessorAsIs",
    "MnePreprocessorRawToHaemo",
]


# Names used before the object-oriented refactor. They still work but emit a DeprecationWarning.
_DEPRECATED_NAMES = {
    "Recording": (
        "hypyp.fnirs.fnirs_recording",
        "FNIRSRecording",
        "hypyp.fnirs.FNIRSRecording",
    ),
    "Dyad": ("hypyp.fnirs.fnirs_dyad", "FNIRSDyad", "hypyp.fnirs.FNIRSDyad"),
    "Study": ("hypyp.fnirs.fnirs_study", "FNIRSStudy", "hypyp.fnirs.FNIRSStudy"),
    "MneStep": ("hypyp.fnirs.fnirs_step", "FNIRSStep", "hypyp.fnirs.FNIRSStep"),
    "BaseStep": ("hypyp.core.base_step", "BaseStep", "hypyp.core.BaseStep"),
    "DataBrowser": (
        "hypyp.data_browser",
        "DataBrowser",
        "hypyp.data_browser.DataBrowser",
    ),
    "ChannelROI": (
        "hypyp.dataclasses.channel_roi",
        "ChannelROI",
        "hypyp.dataclasses.channel_roi.ChannelROI",
    ),
}


def __getattr__(name):
    if name in _DEPRECATED_NAMES:
        import importlib
        import warnings

        module_name, attr_name, new_path = _DEPRECATED_NAMES[name]
        warnings.warn(
            f"hypyp.fnirs.{name} is deprecated, use {new_path}",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(importlib.import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
