import inspect
import logging
from pathlib import Path

import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import LightningCLI

from .checkpoint import allow_checkpoint_paths
from .vits.dataset import VitsDataModule
from .vits.lightning import VitsModel

_LOGGER = logging.getLogger(__package__)

# Hyperparameters a checkpoint can still pass to VitsModel
_MODEL_PARAMS = {
    name
    for name, param in inspect.signature(VitsModel.__init__).parameters.items()
    if (name != "self")
    and (param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD))
}

# Checkpoint-selection signal. The raw mel L1 ("val_mel") tracks reconstruction
# fidelity and trends down as the model improves, so it is a reasonable key for
# keeping the best checkpoints. It is NOT, however, used to stop training: mel
# L1 saturates early in VITS while the adversarial (GAN) losses keep removing
# audible artifacts, so an early-stop on val_mel fires well before the audio is
# clean. Instead we train on a fixed/open-ended schedule and let the user pick a
# final checkpoint by listening (and/or by "val_mos"). Override from the
# LightningCLI config if you want different behavior.
_MONITOR = "val_mel"


class _OptionalMetricCheckpoint(ModelCheckpoint):
    """Skips epochs where its metric wasn't logged.

    Lightning raises instead once validation has run.
    """

    def _save_topk_checkpoint(self, trainer, monitor_candidates) -> None:
        if self.monitor in monitor_candidates:
            super()._save_topk_checkpoint(trainer, monitor_candidates)

    @property
    def state_key(self) -> str:
        # Lightning stores callback state under a key that starts with the class
        # name. Use ModelCheckpoint's, so a run saved by 1.9.0 and earlier (a
        # plain ModelCheckpoint) resumes with its best val_mos checkpoints.
        key = super().state_key
        return ModelCheckpoint.__qualname__ + key[len(type(self).__qualname__) :]


def _default_callbacks() -> list:
    """Fresh checkpoint callbacks; each holds per-run state, so never share."""
    return [
        ModelCheckpoint(
            monitor=_MONITOR,
            mode="min",
            save_top_k=5,
            save_last=False,
            filename="epoch={epoch}-val_mel={val_mel:.4f}",
            auto_insert_metric_name=False,
        ),
        # Also keep the best-by-perceptual-quality checkpoints. "val_mos" (UTMOS)
        # tracks audible artifacts that mel L1 misses, so its winner is often the
        # better-sounding model. If the MOS predictor can't be loaded, val_mos is
        # never logged and this callback simply saves nothing.
        _OptionalMetricCheckpoint(
            monitor="val_mos",
            mode="max",
            save_top_k=5,
            save_last=False,
            filename="epoch={epoch}-val_mos={val_mos:.4f}",
            auto_insert_metric_name=False,
        ),
        # last.ckpt, rewritten every epoch. save_last on a monitored callback is
        # not this: Lightning only writes last.ckpt when that callback has just
        # saved a top-k checkpoint, so last.ckpt froze at the final epoch that
        # improved val_mel and every epoch after it was lost -- epochs 1954-1999
        # of a 2,000-epoch run, the ones at the bottom of the LR anneal. With no
        # monitor and save_top_k=1 the file is simply the latest epoch.
        ModelCheckpoint(
            monitor=None,
            save_top_k=1,
            every_n_epochs=1,
            filename="last",
            enable_version_counter=False,
        ),
    ]


class VitsLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.link_arguments("data.batch_size", "model.batch_size")
        parser.link_arguments("data.num_symbols", "model.num_symbols")
        parser.link_arguments("model.num_speakers", "data.num_speakers")
        parser.link_arguments("model.sample_rate", "data.sample_rate")
        parser.link_arguments("model.filter_length", "data.filter_length")
        parser.link_arguments("model.hop_length", "data.hop_length")
        parser.link_arguments("model.win_length", "data.win_length")
        parser.link_arguments("model.segment_size", "data.segment_size")

    def _parse_ckpt_path(self) -> None:
        """Merge --ckpt_path's hyperparameters into the config, minus stale ones.

        LightningCLI calls this before instantiating the model. Its own version
        merges every saved hyperparameter, and the parser rejects any that
        VitsModel no longer takes. Checkpoints from the original piper_train
        have dozens of them (sample_bytes, dataset_dir, and every Trainer
        argument of the time), so they are dropped here. The rest still
        override --model.* flags, as they do in LightningCLI.
        """
        if not self.config.get("subcommand"):
            return
        ckpt_path = self.config[self.config.subcommand].get("ckpt_path")
        if not (ckpt_path and Path(ckpt_path).is_file()):
            return

        allow_checkpoint_paths()
        ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
        hparams = ckpt.get("hyper_parameters", {})
        hparams.pop("_instantiator", None)
        # VitsModel takes "dataset" but ignores it. piper_train saved a list of
        # paths there, which the config cannot serialize.
        hparams.pop("dataset", None)

        stale = sorted(set(hparams) - _MODEL_PARAMS)
        if stale:
            _LOGGER.info(
                "Ignoring hyperparameters in %s that VitsModel no longer takes: %s",
                ckpt_path,
                ", ".join(stale),
            )
            hparams = {k: v for k, v in hparams.items() if k in _MODEL_PARAMS}

        if not hparams:
            return

        try:
            self.config = self.parser.parse_object(
                {self.config.subcommand: {"model": hparams}}, self.config
            )
        except SystemExit:
            _LOGGER.error("Parsing of ckpt_path hyperparameters failed")
            raise


def main():
    logging.basicConfig(level=logging.INFO)
    # Trainer.fit loads --ckpt_path again, with weights_only=True by default
    allow_checkpoint_paths()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    _cli = VitsLightningCLI(  # noqa: ignore=F841
        VitsModel,
        VitsDataModule,
        trainer_defaults={"max_epochs": -1, "callbacks": _default_callbacks()},
    )


# -----------------------------------------------------------------------------


if __name__ == "__main__":
    main()
