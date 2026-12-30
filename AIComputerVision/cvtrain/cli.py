"""Command line interface for the AIComputerVision training pipeline.

This module is also the package's **composition root**: it is the only place
that names a concrete :class:`~cvtrain.backend.TrainingBackend` and hands it to
:mod:`cvtrain.trainer`, so the orchestrator stays free of framework choices.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import __version__, trainer
from . import manifest as manifest_mod
from .backend import UltralyticsBackend
from .config import (
    DEFAULT_BATCH,
    DEFAULT_DATA_YAML,
    DEFAULT_EPOCHS,
    DEFAULT_IMGSZ,
    DEFAULT_MODELS_DIR,
    DEFAULT_OPSET,
    DEFAULT_RUNS_DIR,
    DEFAULT_SEED,
    DEFAULT_WEIGHTS_DIR,
    DEFAULT_WORKERS,
    MANIFEST_NAME,
    MODEL_REGISTRY,
    RUN_DIR_PREFIX,
    TrainConfig,
    resolve_models,
)
from .errors import CvTrainError, ExitCode, ManifestIntegrityError
from .fsio import directory_lock, prune_run_directories
from .logging_setup import setup_logging

LOG = logging.getLogger("cvtrain.cli")


def parse_metric_threshold(raw: str) -> tuple[str, float]:
    """Parse a ``--min-metric`` value (``NAME=VALUE``) into a gate pair.

    Only *syntax* is checked here — there must be a name and something that
    converts to a number. The *semantics* (a finite threshold inside ``0..1``)
    belong to :mod:`cvtrain.preflight`, so a programmatically built
    :class:`~cvtrain.config.TrainConfig` is validated by exactly the same rules
    as one that came from a command line, in one place.

    Raises ``ValueError`` with an actionable message; :func:`_min_metric` adapts
    that to an ``argparse`` usage error (exit code ``2``).
    """

    name, separator, value = raw.partition("=")
    name = name.strip()
    if not separator or not name:
        raise ValueError(f"expected NAME=VALUE (e.g. 'metrics/mAP50(B)=0.5'), got {raw!r}")
    try:
        threshold = float(value)
    except ValueError as exc:
        raise ValueError(f"{name}: {value!r} is not a number") from exc
    return name, threshold


def _min_metric(raw: str) -> tuple[str, float]:
    """argparse adapter for ``--min-metric NAME=VALUE``.

    Only turns a syntax problem into an ``argparse`` usage error (exit ``2``,
    message preserved). The semantic rules live in preflight, so a gate that
    makes no sense is reported the same way whether it came from this command
    line or from a programmatically built :class:`~cvtrain.config.TrainConfig`.
    """

    try:
        return parse_metric_threshold(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _keep_count(raw: str) -> int:
    """argparse adapter for the count of runs ``--prune-runs`` keeps.

    A negative count is a usage error (exit ``2``), not a runtime surprise:
    "keep minus three runs" has no meaning, and the pipeline must say so
    before it deletes anything.
    """

    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative count, got {raw!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cvtrain.cli",
        allow_abbrev=False,
        description="Train and export YOLO detection/segmentation/tracking models to ONNX.",
    )
    parser.add_argument("--version", action="version", version=f"cvtrain {__version__}")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Non-interactive: never prompt (used by the desktop app).",
    )

    # Exactly one mode. Letting two of these combine would give one of them
    # silent precedence (`--check --dry-run` used to answer only the first,
    # `--write-manifest --verify-manifest` used to overwrite and then claim the
    # manifest it had just rewritten verified), which is the same class of
    # surprise the preflight layer exists to remove.
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", dest="check_only", action="store_true", help="run preflight only and exit")
    mode.add_argument("--dry-run", action="store_true", help="validate and print the plan without training")
    mode.add_argument(
        "--write-manifest",
        action="store_true",
        help="rebuild manifest.json from the contract models on disk, without training",
    )
    mode.add_argument(
        "--verify-manifest",
        action="store_true",
        help="verify manifest checksums and exit",
    )
    mode.add_argument(
        "--prune-runs",
        type=_keep_count,
        nargs="?",
        const=1,
        metavar="KEEP",
        help="delete old training runs, keeping the newest KEEP per model (default: 1)",
    )

    selection = parser.add_argument_group(
        "model selection",
        "select at least one model for training, checks or dry runs",
    )
    for key in MODEL_REGISTRY.keys():
        spec = MODEL_REGISTRY[key]
        selection.add_argument(
            f"--{key}",
            dest="models",
            action="append_const",
            const=key,
            help=f"train {spec.label} -> {spec.output}",
        )

    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="dataset YAML file")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="training epochs")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="training image size")
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help="batch size (use -1 for the automatic batch size)",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="dataloader workers")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed for reproducibility")
    parser.add_argument(
        "--device",
        default=None,
        help="compute device, e.g. cpu, 0 or 0,1 (default/auto: let the framework choose)",
    )
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET, help="ONNX opset for export")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="export directory")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help="training log directory")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help="directory holding the base .pt checkpoints",
    )
    parser.add_argument("--tensorboard", action="store_true", help="enable TensorBoard logging")
    parser.add_argument(
        "--skip-unchanged",
        action="store_true",
        help="skip models whose ONNX already matches this invocation (idempotent re-run)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the most recent run of each model instead of starting a new one",
    )
    quality = parser.add_argument_group(
        "quality gate",
        "publish only models whose metrics meet a minimum; repeatable, and applied to a "
        "model skipped by --skip-unchanged as well",
    )
    quality.add_argument(
        "--min-metric",
        action="append",
        type=_min_metric,
        default=None,
        metavar="NAME=VALUE",
        help="require metric NAME >= VALUE after training, e.g. --min-metric 'metrics/mAP50(B)=0.5'",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        models=resolve_models(args.models or ()),
        data_yaml=Path(args.data),
        models_dir=Path(args.models_dir),
        runs_dir=Path(args.runs_dir),
        weights_dir=Path(args.weights_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        opset=args.opset,
        auto_confirm=args.yes,
        tensorboard=args.tensorboard,
        dry_run=args.dry_run,
        check_only=args.check_only,
        verbose=args.verbose,
        skip_unchanged=args.skip_unchanged,
        resume=args.resume,
        min_metrics=tuple(args.min_metric or ()),
    )


def _write_manifest(models_dir: Path) -> int:
    # The same advisory lock a training run takes: adopting models while another
    # run trains would rewrite ``manifest.json`` out from under it.
    with directory_lock(models_dir):
        manifest = manifest_mod.build_from_scan(models_dir)
        path = manifest_mod.save_manifest(models_dir, manifest)
    count = len(manifest.get("entries") or {})
    LOG.info("Manifest written: %s (%d entries)", path, count)
    return int(ExitCode.OK)


def _verify_manifest(models_dir: Path) -> int:
    manifest_path = models_dir / MANIFEST_NAME
    if not manifest_path.exists():
        # Checked *before* the lock on purpose: taking it would create an empty
        # models directory just to report that there is nothing in it. Not
        # delegated to ``verify_or_raise`` either: an empty directory verifies
        # clean against a skeleton manifest, and "there is nothing here" is a
        # different (still fatal) verdict than "these artifacts are corrupt".
        raise ManifestIntegrityError(f"Manifest missing: {manifest_path}")
    # The same advisory lock every writer takes. Verification reads a directory
    # a training run may be publishing into, and hashing a just-replaced ONNX
    # against a manifest read a moment earlier reports a mismatch that is only
    # a race — "wait for the run to finish" is the honest answer, and it is the
    # one ``--write-manifest`` already gives.
    with directory_lock(models_dir):
        # ``strict=True``: this command is a *verdict*, and the reader's
        # recovery path (quarantine + skeleton) would let it log "Manifest OK"
        # over a document it had just set aside. A verdict on a document it
        # cannot read is exit 2, and nothing is renamed — the command is
        # documented as reading ``Models/``, so it leaves the evidence in place.
        manifest = manifest_mod.load_manifest(models_dir, strict=True)
        # One spelling of the verdict, shared with the post-training check: any
        # problem becomes a ManifestIntegrityError carrying exit code 2, rendered
        # by main() like every other expected failure.
        manifest_mod.verify_or_raise(models_dir, manifest)
    LOG.info("Manifest OK: %s", manifest_path)
    return int(ExitCode.OK)


def _prune_runs(runs_dir: Path, keep: int) -> int:
    # The one destructive command in the pipeline, so it is a *mode* of its own:
    # it can never be combined with a training run, and it never touches
    # ``Models/`` (the published artifacts and their provenance are not its
    # business). The safety rules live in ``fsio.prune_run_directories`` — the
    # newest runs survive, a run that is still alive is never deleted, and
    # anything that is not a run directory is not ours to remove.
    deleted = prune_run_directories(runs_dir, keep=keep, prefix=RUN_DIR_PREFIX)
    for path in deleted:
        LOG.info("Removed old run: %s", path)
    LOG.info(
        "Pruned %d run(s) under %s (kept the newest %d per model)",
        len(deleted),
        runs_dir,
        keep,
    )
    return int(ExitCode.OK)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    try:
        # Every mode runs inside the same failure taxonomy. The manifest
        # commands used to return early, so an I/O error there escaped as a
        # traceback with an undeclared code while the identical problem during
        # training was one typed line — one boundary, one rule.
        if args.write_manifest:
            return _write_manifest(Path(args.models_dir))
        if args.verify_manifest:
            return _verify_manifest(Path(args.models_dir))
        if args.prune_runs is not None:
            return _prune_runs(Path(args.runs_dir), args.prune_runs)

        if not args.models:
            parser.error("select at least one model: " + ", ".join(f"--{key}" for key in MODEL_REGISTRY.keys()))
        cfg = config_from_args(args)
        # Composition root: the orchestrator is handed a backend, never left to
        # invent one. Constructing the adapter is free — it imports nothing
        # until it is actually asked to prepare/train/export.
        return int(trainer.run(cfg, backend=UltralyticsBackend()))
    except KeyboardInterrupt:
        LOG.warning("Interrupted by user.")
        return int(ExitCode.ABORTED)
    except CvTrainError as exc:
        # Expected, already-explained failure: one actionable line, no traceback.
        LOG.error("%s", exc)
        return int(exc.exit_code)
    except Exception as exc:
        LOG.exception("Training failed: %s", exc)
        return int(ExitCode.FAILURE)


if __name__ == "__main__":
    raise SystemExit(main())
