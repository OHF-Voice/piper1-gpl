"""Loading checkpoints written by older versions of the training code."""

import os
import pathlib
from typing import Union

import torch

from .vits.lightning import VitsModel


def _path_safe_globals() -> list:
    """Path classes for torch.load(weights_only=True), keyed by pickled name."""
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 6):
        # torch 2.5 takes classes only, and still defaults to weights_only=False.
        return [pathlib.PosixPath, pathlib.WindowsPath]

    posix_path: type = pathlib.PosixPath
    windows_path: type = pathlib.PureWindowsPath
    if os.name == "nt":
        posix_path, windows_path = pathlib.PurePosixPath, pathlib.WindowsPath

    # Python 3.13 pickles paths as pathlib._local.PosixPath and every other
    # version as pathlib.PosixPath, so register both names rather than letting
    # torch key the class by its own __module__. A path from the other OS
    # cannot be instantiated here and is loaded as a pure path instead.
    return [
        (path_class, f"{module}.{name}")
        for name, path_class in (
            ("PosixPath", posix_path),
            ("WindowsPath", windows_path),
        )
        for module in ("pathlib", "pathlib._local")
    ]


def allow_checkpoint_paths() -> None:
    """Let torch.load(weights_only=True) read paths in a checkpoint.

    Checkpoints from the original piper_train, which include all of the
    published ones, keep pathlib paths in their hyperparameters (dataset,
    dataset_dir, default_root_dir). torch 2.6 made weights_only=True the
    default, and it refuses any class that has not been allowed.
    """
    torch.serialization.add_safe_globals(_path_safe_globals())


def load_vits_model(checkpoint_path: Union[str, pathlib.Path]) -> VitsModel:
    """Load a VitsModel for inference or export, from old checkpoints too."""
    allow_checkpoint_paths()

    # A checkpoint saved by LightningCLI names an instantiator that runs its
    # hyperparameters through jsonargparse, which rejects any that VitsModel
    # no longer takes (e.g. phonemes_path). VitsModel takes **kwargs, so
    # calling it directly ignores them instead.
    # pylint: disable=no-value-for-parameter
    return VitsModel.load_from_checkpoint(
        checkpoint_path, map_location="cpu", _instantiator=None
    )
