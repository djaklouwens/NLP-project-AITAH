"""Command-line orchestrator for the AITA verdict prediction pipeline.

Run the complete pipeline from the repository root with ``python -m src.main``.
Each pipeline module must expose a ``run(force: bool = False)`` function.
"""

import argparse
import importlib
import logging
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Callable, Optional, Sequence, Tuple


if __package__:
    from . import config
else:
    # Allow ``python src/main.py`` as well as ``python -m src.main``.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src import config


Stage = Tuple[str, str]
STAGES: Tuple[Stage, ...] = (
    ("load_and_link", "src.data.load_and_link"),
    ("extract_labels", "src.data.extract_labels"),
    ("preprocess", "src.data.preprocess"),
    ("split_and_balance", "src.data.split_and_balance"),
    ("train_rq1_comments", "src.models.train_rq1_comments"),
    ("train_rq2_posts", "src.models.train_rq2_posts"),
    ("evaluate_models", "src.evaluation.evaluate_models"),
    ("analyze_rq3_alignment", "src.evaluation.analyze_rq3_alignment"),
)
STAGE_NAMES = tuple(name for name, _ in STAGES)
LOGGER = logging.getLogger("aita_pipeline")


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all or selected stages of the AITA NLP pipeline."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("all",) + STAGE_NAMES,
        default=["all"],
        metavar="STAGE",
        help=(
            "Stages to run, in pipeline order. Use 'all' (the default) or one "
            "or more stage names."
        ),
    )
    parser.add_argument(
        "--from-stage",
        choices=STAGE_NAMES,
        default=None,
        metavar="STAGE",
        help="Start at this stage and run all subsequent stages in pipeline order.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow stages to overwrite their existing outputs.",
    )
    return parser.parse_args(argv)


def _get_stage_runner(module_name: str) -> Optional[Callable[..., object]]:
    module: ModuleType = importlib.import_module(module_name)
    runner = getattr(module, "run", None)
    if not callable(runner):
        LOGGER.error(
            "Pipeline stage module %s does not expose run(force=False); "
            "This stage is not yet implemented or is missing the required run() function.",
            module_name,
        )
        return None
    return runner


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the selected stages and return a process exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = _parse_args(argv)

    if "all" in args.stages and len(args.stages) != 1:
        LOGGER.error("'all' cannot be combined with individual stage names.")
        return 2

    if args.from_stage is not None and args.stages != ["all"]:
        LOGGER.error("'--from-stage' cannot be combined with '--stages'.")
        return 2

    config.ensure_directories()

    if args.from_stage is not None:
        start_idx = STAGE_NAMES.index(args.from_stage)
        stages_to_run = list(STAGES[start_idx:])
    else:
        selected = set(STAGE_NAMES if args.stages == ["all"] else args.stages)
        stages_to_run = [(name, module) for name, module in STAGES if name in selected]

    for index, (name, module_name) in enumerate(stages_to_run, start=1):
        runner = _get_stage_runner(module_name)
        if runner is None:
            return 1

        LOGGER.info("Starting stage %d/%d: %s", index, len(stages_to_run), name)
        started = time.perf_counter()
        runner(force=args.force)
        elapsed = time.perf_counter() - started
        LOGGER.info("Completed stage %s in %.2f seconds", name, elapsed)

    LOGGER.info("Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
