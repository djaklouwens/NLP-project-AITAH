"""Console progress reporting for pipeline stages."""

from __future__ import annotations

import time


class ProgressReporter:
    def __init__(self, stage_name: str, stage_number: int, total_stages: int) -> None:
        self.stage_name = stage_name
        self.stage_number = stage_number
        self.total_stages = total_stages
        self.total_steps = 0
        self.current_step = 0
        self._started_at: float | None = None
        self._step_started_at: float | None = None
        self._finished = False

    def _stage_prefix(self) -> str:
        return (
            f"[Stage {self.stage_number}/{self.total_stages}: "
            f"{self.stage_name}]"
        )

    def _step_prefix(self) -> str:
        return (
            f"[Stage {self.stage_number}/{self.total_stages}: {self.stage_name} "
            f"| Step {self.current_step}/{self.total_steps}]"
        )

    def start(self, total_steps: int) -> None:
        if total_steps < 1:
            raise ValueError("A pipeline stage must define at least one progress step.")
        if self._started_at is not None:
            raise RuntimeError(f"Progress for {self.stage_name} has already started.")

        self.total_steps = total_steps
        self._started_at = time.perf_counter()
        print(
            f"{self._stage_prefix()} Starting ({total_steps} steps planned).",
            flush=True,
        )

    def step(self, description: str) -> None:
        if self._started_at is None:
            raise RuntimeError(f"Progress for {self.stage_name} has not started.")
        if self._finished:
            raise RuntimeError(f"Progress for {self.stage_name} has already finished.")

        self._finish_current_step()
        if self.current_step >= self.total_steps:
            raise RuntimeError(
                f"{self.stage_name} reported more than {self.total_steps} steps."
            )

        self.current_step += 1
        self._step_started_at = time.perf_counter()
        print(f"{self._step_prefix()} {description}", flush=True)

    def detail(self, description: str) -> None:
        prefix = (
            self._step_prefix()
            if self.current_step
            else self._stage_prefix()
        )
        print(f"{prefix} {description}", flush=True)

    def _finish_current_step(self) -> None:
        if self._step_started_at is None:
            return

        elapsed = time.perf_counter() - self._step_started_at
        print(f"{self._step_prefix()} Finished in {elapsed:.1f}s.", flush=True)
        self._step_started_at = None

    def complete(self) -> None:
        if self._started_at is None:
            raise RuntimeError(f"Progress for {self.stage_name} has not started.")
        if self._finished:
            raise RuntimeError(f"Progress for {self.stage_name} has already finished.")

        self._finish_current_step()
        elapsed = time.perf_counter() - self._started_at
        if self.current_step == self.total_steps:
            status = f"Completed all {self.total_steps} steps"
        else:
            status = (
                f"Finished after reporting {self.current_step}/"
                f"{self.total_steps} steps"
            )
        print(f"{self._stage_prefix()} {status} in {elapsed:.1f}s.", flush=True)
        self._finished = True

    def skip(self, reason: str) -> None:
        if self._started_at is None:
            raise RuntimeError(f"Progress for {self.stage_name} has not started.")
        if self._finished:
            raise RuntimeError(f"Progress for {self.stage_name} has already finished.")

        elapsed = time.perf_counter() - self._started_at
        print(f"{self._stage_prefix()} Skipped: {reason} ({elapsed:.1f}s).", flush=True)
        self._finished = True


def get_progress(
    progress: ProgressReporter | None,
    stage_name: str,
) -> ProgressReporter:
    if progress is not None:
        return progress
    return ProgressReporter(stage_name, stage_number=1, total_stages=1)
