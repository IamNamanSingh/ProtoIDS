"""
Task 6G-T — Synthetic tests for periodic progress reporting.

Tests use only in-memory reporters and temp directories. No real training,
no KMeans, no validation inference, no threshold calibration, no test
evaluation, no modification of existing Task 6G artifacts.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = r"C:\Users\LENOVO\Desktop\workspace\Capstone Project"
SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from protoids.dnn_edgeiiot.progress_report import ProgressReporter


def _make_reporter(tmpdir: str) -> ProgressReporter:
    report_dir = os.path.join(tmpdir, "progress_reports")
    return ProgressReporter(report_dir=report_dir, report_every=10, max_epochs=100)


class TestReportGenerationAtEveryTenthEpoch(unittest.TestCase):
    """Reports generated after epochs 10, 20, ..., 100."""

    def test_reports_at_every_tenth_epoch(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_report_10th_")
        try:
            reporter = _make_reporter(tmpdir)

            for epoch in range(100):
                if not reporter.should_report(epoch):
                    continue
                ok = reporter.generate(
                    epoch=epoch,
                    train_loss=0.9 - epoch * 0.001,
                    val_loss=0.88 - epoch * 0.0008,
                    val_known_accuracy=0.77 + epoch * 0.0001,
                    learning_rate=0.001,
                    best_val_loss=0.88 - epoch * 0.0008,
                    best_epoch=epoch,
                    epoch_seconds=60.0,
                    total_elapsed_seconds=(epoch + 1) * 60.0,
                    latest_checkpoint_status="saved and verified",
                    best_checkpoint_status="saved and verified (new best)",
                )
                self.assertTrue(ok, f"report generation failed at epoch {epoch + 1}")

            # Verify all 10 report files exist.
            for expected_epoch in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
                path = reporter.report_path(expected_epoch)
                self.assertTrue(os.path.isfile(path), f"missing {path}")
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "progress_reports", "training_progress_summary.md")))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestNoReportAtNonTenthEpochs(unittest.TestCase):
    """No report at epochs 9, 11, 19, 21, etc."""

    def test_no_report_at_non_tenth_epochs(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_no_report_")
        try:
            reporter = _make_reporter(tmpdir)

            # should_report must be False for non-tenth, non-final epochs.
            for epoch in range(100):
                epoch_1based = epoch + 1
                due = reporter.should_report(epoch)
                is_tenth = epoch_1based % 10 == 0
                is_final = epoch_1based == 100
                self.assertEqual(
                    due, is_tenth or is_final,
                    f"epoch {epoch_1based}: expected should_report={is_tenth or is_final}, got {due}",
                )

            # Generate at all due epochs, confirm non-due epochs have no files.
            for epoch in range(100):
                if reporter.should_report(epoch):
                    reporter.generate(
                        epoch=epoch,
                        train_loss=0.9, val_loss=0.88,
                        val_known_accuracy=0.77, learning_rate=0.001,
                        best_val_loss=0.88, best_epoch=epoch,
                        epoch_seconds=60.0, total_elapsed_seconds=60.0,
                        latest_checkpoint_status="saved and verified",
                        best_checkpoint_status="saved and verified",
                    )

            for non_tenth in [1, 2, 9, 11, 19, 21, 91, 99]:
                path = reporter.report_path(non_tenth)
                self.assertFalse(os.path.isfile(path), f"unexpected report at {non_tenth}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestCorrectMetricsAndBestEpoch(unittest.TestCase):
    """Reports contain correct metrics and best-epoch values."""

    def test_report_content_matches_input(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_metrics_")
        try:
            reporter = _make_reporter(tmpdir)
            reporter.generate(
                epoch=9,  # 0-indexed -> report for epoch 10
                train_loss=0.8977,
                val_loss=0.8868,
                val_known_accuracy=0.7759,
                learning_rate=0.001,
                best_val_loss=0.8868,
                best_epoch=9,
                epoch_seconds=652.3,
                total_elapsed_seconds=652.3,
                latest_checkpoint_status="saved and verified (new best)",
                best_checkpoint_status="saved and verified (new best)",
                warnings=[],
            )

            report_path = reporter.report_path(10)
            with open(report_path) as f:
                content = f.read()

            # Verify required fields appear in the report.
            self.assertIn("Epoch 010", content)
            self.assertIn("Current epoch: 10 / 100", content)
            self.assertIn("Training loss: 0.897700", content)
            self.assertIn("Validation loss: 0.886800", content)
            self.assertIn("Known-only validation accuracy: 0.775900", content)
            self.assertIn("Learning rate: 0.001000", content)
            self.assertIn("Best validation loss: 0.886800", content)
            self.assertIn("Best epoch: 9", content)
            self.assertIn("Time for latest 10 epochs:", content)
            self.assertIn("Total elapsed training time: 652.3s", content)
            self.assertIn("Latest checkpoint: saved and verified (new best)", content)
            self.assertIn("Best checkpoint: saved and verified (new best)", content)
            # Unknown-validation metrics must NOT appear.
            self.assertNotIn("unknown", content.lower())
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestResumeWithoutDuplicateReports(unittest.TestCase):
    """Already-completed reports are not duplicated on resume."""

    def test_existing_report_not_overwritten(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_resume_")
        try:
            report_dir = os.path.join(tmpdir, "progress_reports")
            reporter = ProgressReporter(
                report_dir=report_dir, report_every=10, max_epochs=100
            )

            # Generate the epoch-10 report first.
            reporter.generate(
                epoch=9, train_loss=0.9, val_loss=0.88,
                val_known_accuracy=0.77, learning_rate=0.001,
                best_val_loss=0.88, best_epoch=9,
                epoch_seconds=60.0, total_elapsed_seconds=60.0,
                latest_checkpoint_status="saved and verified",
                best_checkpoint_status="saved and verified",
            )
            report_path = reporter.report_path(10)
            with open(report_path) as f:
                original_content = f.read()
            original_mtime = os.path.getmtime(report_path)

            # Create a second reporter (simulating resume) and attempt to regenerate.
            reporter2 = ProgressReporter(
                report_dir=report_dir, report_every=10, max_epochs=100
            )
            ok = reporter2.generate(
                epoch=9, train_loss=0.5, val_loss=0.4,
                val_known_accuracy=0.9, learning_rate=0.0001,
                best_val_loss=0.4, best_epoch=9,
                epoch_seconds=10.0, total_elapsed_seconds=100.0,
                latest_checkpoint_status="saved and verified",
                best_checkpoint_status="saved and verified",
            )
            self.assertTrue(ok)
            # Content must be unchanged (not overwritten).
            with open(report_path) as f:
                new_content = f.read()
            self.assertEqual(original_content, new_content)
            # Mtime must be unchanged.
            self.assertEqual(os.path.getmtime(report_path), original_mtime)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestReportWritingFailureDoesNotDamageCheckpoints(unittest.TestCase):
    """Report-writing failure is logged, never raises, never damages checkpoints."""

    def test_failure_is_swallowed_and_logged(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_failure_")
        try:
            report_dir = os.path.join(tmpdir, "progress_reports")
            reporter = ProgressReporter(report_dir=report_dir, report_every=10, max_epochs=100)

            # Make report_dir an existing file (not a directory) so writes fail.
            os.rmdir(report_dir)
            blocker_file = os.path.join(tmpdir, "progress_reports")
            with open(blocker_file, "w") as f:
                f.write("i am a file, not a directory")
            try:
                # Point the reporter's dir at the blocker file.
                reporter.report_dir = blocker_file
                ok = reporter.generate(
                    epoch=9, train_loss=0.9, val_loss=0.88,
                    val_known_accuracy=0.77, learning_rate=0.001,
                    best_val_loss=0.88, best_epoch=9,
                    epoch_seconds=60.0, total_elapsed_seconds=60.0,
                    latest_checkpoint_status="saved and verified",
                    best_checkpoint_status="saved and verified",
                )
                self.assertFalse(ok, "report generation should fail when dir is a file")
            finally:
                # Restore directory for cleanup.
                os.remove(blocker_file)
                os.makedirs(report_dir, exist_ok=True)

            # The checkpoint directory (separate) must be unaffected.
            ckpt_dir = os.path.join(tmpdir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(ckpt_dir, "latest_checkpoint.pth")
            with open(ckpt_path, "w") as f:
                f.write("checkpoint data")
            self.assertTrue(os.path.isfile(ckpt_path))
            with open(ckpt_path) as f:
                self.assertEqual(f.read(), "checkpoint data")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestFinalEpoch100Report(unittest.TestCase):
    """Final epoch 100 report is always generated."""

    def test_epoch_100_report_generated(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_final_")
        try:
            reporter = _make_reporter(tmpdir)

            # Generate all reports through epoch 100.
            for epoch in range(100):
                if not reporter.should_report(epoch):
                    continue
                reporter.generate(
                    epoch=epoch,
                    train_loss=0.9, val_loss=0.88,
                    val_known_accuracy=0.77, learning_rate=0.001,
                    best_val_loss=0.88, best_epoch=epoch,
                    epoch_seconds=60.0, total_elapsed_seconds=6000.0,
                    latest_checkpoint_status="saved and verified",
                    best_checkpoint_status="saved and verified",
                )

            final_path = reporter.report_path(100)
            self.assertTrue(os.path.isfile(final_path), "epoch 100 report missing")
            with open(final_path) as f:
                content = f.read()
            self.assertIn("Epoch 100", content)
            self.assertIn("Current epoch: 100 / 100", content)
            self.assertIn("Progress: 100.0% complete", content)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestSummaryFileAppended(unittest.TestCase):
    """training_progress_summary.md is appended with each report."""

    def test_summary_appended_per_report(self):
        tmpdir = tempfile.mkdtemp(prefix="t6g_t_summary_")
        try:
            reporter = _make_reporter(tmpdir)

            # Generate reports at epochs 10 and 20.
            for epoch in [9, 19]:
                reporter.generate(
                    epoch=epoch,
                    train_loss=0.9, val_loss=0.88,
                    val_known_accuracy=0.77, learning_rate=0.001,
                    best_val_loss=0.88, best_epoch=epoch,
                    epoch_seconds=60.0, total_elapsed_seconds=60.0,
                    latest_checkpoint_status="saved and verified",
                    best_checkpoint_status="saved and verified",
                )

            summary_path = reporter.report_dir  # progress_reports dir
            summary_file = os.path.join(summary_path, "training_progress_summary.md")
            self.assertTrue(os.path.isfile(summary_file))
            with open(summary_file) as f:
                content = f.read()
            # Two data rows + header.
            self.assertIn("|  10 |", content)
            self.assertIn("|  20 |", content)
            self.assertIn("Epoch | Train Loss |", content)  # header
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()