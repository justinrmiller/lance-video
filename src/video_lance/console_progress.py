from __future__ import annotations

import time
from pathlib import Path
from types import TracebackType

from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn, TimeElapsedColumn

from video_lance.progress import ProgressEvent, format_duration, format_stage_detail


class ConsoleProgress:
    """Render ingest `ProgressEvent`s to a terminal.

    Two modes, picked from the output stream:

    * **live** (a TTY) — a rich `Progress` pins two bars to the bottom of the
      screen: overall videos, and the phase currently running (with a real bar
      whenever the stage knows its total). Finished phases scroll above it.
    * **plain** (piped output, CI, the Typer test runner) — the same lines, via
      `Console.print` with the live display switched off, because a repainting
      bar in a log file is just escape-code noise.

    Instances are callable, so one can be handed straight to
    `pipeline.process_directory(..., on_progress=reporter)`.
    """

    def __init__(self, *, live: bool | None = None, console: Console | None = None) -> None:
        # highlight=False: rich's auto-highlighter would recolor numbers and
        # paths inside our own dim/green markup, which reads as noise here.
        self.console = console or Console(highlight=False)
        self.live = self.console.is_terminal if live is None else live
        self._progress: Progress | None = None
        self._videos_task: TaskID | None = None
        self._stage_task: TaskID | None = None
        self._model_started = 0.0
        self._video_total = 0
        self._videos_done = 0

    # -- lifecycle ------------------------------------------------------------

    def __enter__(self) -> ConsoleProgress:
        if self.live:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(bar_width=24),
                TextColumn("{task.fields[detail]}"),
                TimeElapsedColumn(),
                console=self.console,
                # transient: the bars are scaffolding for the run, the printed
                # phase lines are the record that stays behind.
                transient=True,
            )
            self._progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None

    # -- model loading (outside the pipeline, but the same visual language) ----

    def model_start(self, what: str, name: str) -> None:
        self._model_started = time.monotonic()
        self._log(f"[dim]loading[/dim] {what} [cyan]{escape(name)}[/cyan] …")

    def model_done(self, what: str, name: str) -> None:
        elapsed = format_duration(time.monotonic() - self._model_started)
        self._log(
            f"[green]✓[/green] loaded {what} [cyan]{escape(name)}[/cyan] [dim]{elapsed}[/dim]"
        )

    # -- ProgressCallback -----------------------------------------------------

    def __call__(self, event: ProgressEvent) -> None:
        handler = getattr(self, f"_on_{event.kind}", None)
        if handler is not None:
            handler(event)

    def _on_batch_start(self, event: ProgressEvent) -> None:
        self._video_total = event.video_total
        if self._progress is not None:
            self._videos_task = self._progress.add_task(
                "videos", total=event.video_total, detail=f"0/{event.video_total} videos"
            )
            self._stage_task = self._progress.add_task("waiting", total=None, detail="")

    def _on_video_start(self, event: ProgressEvent) -> None:
        name = _display_name(event.video)
        self._log("")
        self._log(f"[bold][{event.video_index + 1}/{event.video_total}] {escape(name)}[/bold]")

    def _on_stage_start(self, event: ProgressEvent) -> None:
        self._update_stage(event, detail="", total=None, completed=0)

    def _on_stage_progress(self, event: ProgressEvent) -> None:
        self._update_stage(
            event,
            detail=format_stage_detail(event),
            total=event.total or None,
            completed=event.done,
        )

    def _on_stage_end(self, event: ProgressEvent) -> None:
        note = f"  [dim]{escape(event.note)}[/dim]" if event.note else ""
        self._log(
            f"  [green]✓[/green] {event.stage_index + 1}/{event.stage_total} "
            f"{event.stage_label:<22} [dim]{format_duration(event.elapsed_s):>7}[/dim]{note}"
        )

    def _on_video_end(self, event: ProgressEvent) -> None:
        elapsed = format_duration(event.elapsed_s)
        if not event.ok:
            reason = escape(event.note or "unknown error")
            self._log(f"  [red]FAILED[/red] {reason} [dim]({elapsed})[/dim]")
        elif event.note:  # skipped: note carries the reason
            self._log(f"  [yellow]skipped[/yellow] — {escape(event.note)} [dim]({elapsed})[/dim]")
        else:
            self._log(
                f"  [green]done[/green] — {int(event.done)} segments in [bold]{elapsed}[/bold]"
            )
        self._videos_done += 1
        if self._progress is not None and self._videos_task is not None:
            self._progress.update(
                self._videos_task,
                advance=1,
                detail=f"{self._videos_done}/{self._video_total} videos",
            )

    def _on_index_start(self, event: ProgressEvent) -> None:
        self._log("")
        self._log("[dim]building search indexes …[/dim]")
        if self._progress is not None and self._stage_task is not None:
            self._progress.update(
                self._stage_task, description="building indexes", total=None, completed=0, detail=""
            )

    def _on_index_end(self, event: ProgressEvent) -> None:
        self._log(
            f"  [green]✓[/green] indexes [dim]{format_duration(event.elapsed_s)}[/dim]  "
            f"[dim]{escape(event.note or '')}[/dim]"
        )

    # -- helpers --------------------------------------------------------------

    def _update_stage(
        self, event: ProgressEvent, *, detail: str, total: float | None, completed: float
    ) -> None:
        if self._progress is None or self._stage_task is None:
            return
        self._progress.update(
            self._stage_task,
            description=(
                f"[{event.video_index + 1}/{event.video_total}] "
                f"{event.stage_index + 1}/{event.stage_total} {event.stage_label}"
                if event.stage_total
                else event.stage_label
            ),
            total=total,
            completed=completed,
            detail=detail,
        )

    def _log(self, markup: str) -> None:
        """Print above the live bars (rich handles the interleaving)."""
        target = self._progress.console if self._progress is not None else self.console
        target.print(markup, highlight=False)


def _display_name(path: Path | None) -> str:
    return path.name if path is not None else "?"
