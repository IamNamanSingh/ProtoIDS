"""
Periodic progress reporting for DNN-EdgeIIoT ProtoIDS training (Task 6G-T).

Generates markdown progress reports after every N completed epochs.

Reliability contracts:

- Reports are generated AFTER checkpoint save and verification inside
  ``fit()`` -- never before, never in place of checkpointing.
- Report-generation failure is caught and logged; it never raises and never
  interrupts or corrupts training.
- Each report file is flushed + fsynced before returning, so reports survive
  process interruptions.
- On resume, ``report_exists(epoch)`` is consulted first; already-completed
  reports are never duplicated or overwritten.
- Unknown-validation metrics are never included (unknown data is not authorized
  for this baseline training run).
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone


class ProgressReporter:
    """
    Generates periodic progress reports during training.

    Parameters
    ----------
    report_dir : str
        Directory where progress report markdown files are written.
    report_every : int
        Generate a report every this many epochs (default 10).
    max_epochs : int
        Maximum number of epochs (used for progress percentage).
    """

    def __init__(self, report_dir: str, report_every: int = 10, max_epochs: int = 100):
        self.report_dir = report_dir
        self.report_every = int(report_every)
        self.max_epochs = int(max_epochs)
        self.training_start_time = time.time()
        self.last_report_time = self.training_start_time
        os.makedirs(self.report_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Scheduling
    # ------------------------------------------------------------------ #
    def should_report(self, epoch: int) -> bool:
        """Return True if a progress report should be generated after this epoch.

        ``epoch`` is 0-indexed. Reports are due after epochs 10, 20, ... and the
        final epoch.
        """
        epoch_1based = epoch + 1
        if epoch_1based % self.report_every == 0:
            return True
        if epoch_1based == self.max_epochs:
            return True
        return False

    def report_path(self, epoch_1based: int) -> str:
        """Return the filesystem path for the report of this epoch (1-based)."""
        return os.path.join(self.report_dir, f"epoch_{epoch_1based:03d}_report.md")

    def report_exists(self, epoch_1based: int) -> bool:
        """Return True if a report already exists for this epoch (1-based)."""
        return os.path.isfile(self.report_path(epoch_1based))

    # ------------------------------------------------------------------ #
    # Report generation
    # ------------------------------------------------------------------ #
    def generate(
        self,
        *,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_known_accuracy: float,
        learning_rate: float,
        best_val_loss: float,
        best_epoch: int,
        epoch_seconds: float,
        total_elapsed_seconds: float,
        latest_checkpoint_status: str,
        best_checkpoint_status: str,
        warnings: list[str] | None = None,
    ) -> bool:
        """Generate and write a progress report.

        ``epoch`` is 0-indexed; the report file is named with the 1-based epoch.

        Returns True on success, False on failure. Failure is logged to stdout
        but never raised, so training is never interrupted by report generation.
        """
        epoch_1based = epoch + 1
        rpath = self.report_path(epoch_1based)

        # Never duplicate an already-completed report (resume safety).
        if self.report_exists(epoch_1based):
            return True

        warnings = warnings or []

        now = time.time()
        interval_seconds = now - self.last_report_time
        self.last_report_time = now

        lines = [
            f"# Task 6G Progress Report — Epoch {epoch_1based:03d}",
            "",
            f"**Generated:** {datetime.now(timezone.utc).isoformat()} UTC",
            "",
            "## 1. Epoch Progress",
            "",
            f"- Current epoch: {epoch_1based} / {self.max_epochs}",
            f"- Report interval: every {self.report_every} epochs",
            f"- Progress: {epoch_1based / self.max_epochs * 100:.1f}% complete",
            "",
            f"## 2. Training Metrics (Epoch {epoch_1based})",
            "",
            f"- Training loss: {train_loss:.6f}",
            f"- Validation loss: {val_loss:.6f}",
            f"- Known-only validation accuracy: {val_known_accuracy:.6f}",
            f"- Learning rate: {learning_rate:.6f}",
            "",
            "## 3. Best Metrics So Far",
            "",
            f"- Best validation loss: {best_val_loss:.6f}",
            f"- Best epoch: {best_epoch}",
            "",
            "## 4. Timing",
            "",
            f"- Time for latest {self.report_every} epochs: "
            f"{interval_seconds:.1f}s ({interval_seconds / 60:.2f} min)",
            f"- Total elapsed training time: "
            f"{total_elapsed_seconds:.1f}s ({total_elapsed_seconds / 60:.2f} min)",
            "",
            "## 5. Checkpoint Status",
            "",
            f"- Latest checkpoint: {latest_checkpoint_status}",
            f"- Best checkpoint: {best_checkpoint_status}",
            "",
            "## 6. Warnings and Errors",
            "",
        ]
        if warnings:
            for w in warnings:
                lines.append(f"- {w}")
        else:
            lines.append("- None")
        lines.append("")

        content = "\n".join(lines)

        try:
            with open(rpath, "w") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())

            self._append_summary(
                epoch_1based,
                train_loss,
                val_loss,
                val_known_accuracy,
                learning_rate,
                best_val_loss,
                best_epoch,
                interval_seconds,
                total_elapsed_seconds,
                latest_checkpoint_status,
                best_checkpoint_status,
            )
            return True
        except Exception as exc:  # noqa: BLE001 -- never let reporting break training
            print(
                f"[WARNING] Progress report generation failed for epoch "
                f"{epoch_1based}: {exc}"
            )
            return False

    # ------------------------------------------------------------------ #
    # Rolling summary
    # ------------------------------------------------------------------ #
    def _append_summary(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_known_accuracy: float,
        learning_rate: float,
        best_val_loss: float,
        best_epoch: int,
        interval_seconds: float,
        total_elapsed_seconds: float,
        latest_checkpoint_status: str,
        best_checkpoint_status: str,
    ) -> None:
        """Append a one-line summary to ``training_progress_summary.md``."""
        summary_path = os.path.join(self.report_dir, "training_progress_summary.md")

        line = (
            f"| {epoch:3d} | {train_loss:.6f} | {val_loss:.6f} | "
            f"{val_known_accuracy:.6f} | {learning_rate:.6f} | "
            f"{best_val_loss:.6f} | {best_epoch:3d} | "
            f"{interval_seconds:.1f}s | {total_elapsed_seconds:.1f}s | "
            f"{latest_checkpoint_status} | {best_checkpoint_status} |\n"
        )

        if not os.path.isfile(summary_path):
            header = (
                "| Epoch | Train Loss | Val Loss | Val Known Acc | LR | "
                "Best Val Loss | Best Epoch | Last 10 Epochs | Total Elapsed | "
                "Latest Ckpt | Best Ckpt |\n"
                "|-------|------------|----------|---------------|----|-------------|------------|----------------|---------------|-------------|-----------|\n"
            )
            with open(summary_path, "w") as f:
                f.write(header)
                f.flush()
                os.fsync(f.fileno())

        with open(summary_path, "a") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


__all__ = ["ProgressReporter"]
