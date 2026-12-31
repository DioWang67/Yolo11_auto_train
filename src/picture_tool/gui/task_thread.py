"""Background worker that executes pipeline tasks without blocking the UI."""

from __future__ import annotations

import copy
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Optional

import yaml
from PyQt5.QtCore import QThread, pyqtSignal

from picture_tool import main_pipeline as pipeline
from picture_tool.config_loader import load_config
from picture_tool.exceptions import ConfigurationError, PipelineError


class _SignalLoggingHandler(logging.Handler):
    """Logging handler that forwards records through a Qt signal."""

    def __init__(self, emit_callback):
        super().__init__()
        self._emit_callback = emit_callback

    def emit(
        self, record: logging.LogRecord
    ) -> None:  # pragma: no cover - thin wrapper
        try:
            message = self.format(record)
        except (ValueError, TypeError, AttributeError):
            message = record.getMessage()
        self._emit_callback(message)


class WorkerThread(QThread):
    """Run a subset of pipeline tasks on a background thread.

    Delegates execution to :class:`Pipeline.run` so that dependency
    resolution, skip logic, and task ordering are defined in exactly
    one place.  Progress is reported via Qt signals through the
    ``before_task`` and ``after_task`` hooks.
    """

    progress_updated = pyqtSignal(int)
    task_started = pyqtSignal(str)
    task_completed = pyqtSignal(str)
    log_message = pyqtSignal(str)
    finished_signal = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        tasks: Iterable[str],
        config: dict,
        config_path: Optional[str] = None,
        product: Optional[str] = None,
        include_dependencies: bool = True,
        reload_config: bool = True,
    ) -> None:
        super().__init__()
        self.tasks = list(tasks)
        self.config = copy.deepcopy(config)
        self.config_path = config_path
        self.product = product
        self.include_dependencies = include_dependencies
        # Operator jobs run on the config they were prepared with; hot reload
        # would swap it for the YAML on disk mid-run (review issue 2).
        self.reload_config = reload_config
        self._cancel_requested = False
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self._cancel_requested = True
        self.stop_event.set()

    # ------------------------------------------------------------------
    # QThread implementation
    # ------------------------------------------------------------------
    def run(self) -> None:  # pragma: no cover - exercised via GUI, hard to unit test
        logger = logging.getLogger(f"picture_tool.gui.worker.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.propagate = True

        base_logger = logging.getLogger("picture_tool")
        yolo_logger = logging.getLogger("ultralytics")

        handler = _SignalLoggingHandler(self.log_message.emit)
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        base_logger.addHandler(handler)
        yolo_logger.addHandler(handler)

        file_handler = None
        try:
            config = self._resolve_config()
            args = self._build_args()

            log_file = config.get("pipeline", {}).get("log_file", "logs/pipeline.log")
            try:
                log_path = Path(log_file)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(log_path, encoding="utf-8")
                file_handler.setFormatter(
                    logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
                )
                base_logger.addHandler(file_handler)
                yolo_logger.addHandler(file_handler)
            except OSError as e:
                logger.warning(f"Failed to setup file logging: {e}")

            def _on_task_start(task_obj) -> None:
                if self._cancel_requested:
                    self.stop_event.set()
                self.task_started.emit(task_obj.name)

            def _on_task_complete(task_obj, index: int, total: int) -> None:
                self.task_completed.emit(task_obj.name)
                self._emit_progress(index + 1, max(total, 1))

            pipeline.run_pipeline(
                self.tasks,
                config,
                logger,
                args,
                stop_event=self.stop_event,
                on_task_start=_on_task_start,
                on_task_complete=_on_task_complete,
                reload_config=self.reload_config,
                include_dependencies=self.include_dependencies,
            )

            if not self._cancel_requested:
                logger.info("All tasks completed.")
                self.finished_signal.emit()
            else:
                self.error_occurred.emit(
                    "Stopped on request; the log shows the last completed step."
                )
        except (PipelineError, RuntimeError, OSError, ValueError) as exc:  # pragma: no cover
            logger.exception(f"Pipeline execution failed: {exc}")
            self.error_occurred.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - the thread boundary; see below
            # Anything else used to escape run(): the thread died, no error
            # was emitted, and a background worker exited 0 with its job still
            # saying "training" (an MLflow setup error did exactly that). This
            # is the one place a catch-all belongs: nothing above it can mark
            # the job failed if this does not.
            logger.exception(f"Pipeline execution failed unexpectedly: {exc}")
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}")
        finally:
            base_logger.removeHandler(handler)
            yolo_logger.removeHandler(handler)
            if file_handler:
                base_logger.removeHandler(file_handler)
                yolo_logger.removeHandler(file_handler)
                file_handler.close()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _resolve_config(self) -> dict:
        if self.config:
            return self.config
        if self.config_path:
            try:
                return load_config(self.config_path)
            except (ConfigurationError, OSError, yaml.YAMLError):
                pass
        return load_config()

    def _build_args(self) -> SimpleNamespace:
        return SimpleNamespace(
            config=self.config_path or "",
            tasks=self.tasks,
            exclude_tasks=None,
            task_groups=None,
            interactive=False,
            input_format=None,
            output_format=None,
            force=False,
            device=None,
            epochs=None,
            imgsz=None,
            batch=None,
            model=None,
            project=None,
            name=None,
            weights=None,
            infer_input=None,
            infer_output=None,
            product=self.product,
            stop_event=self.stop_event,
        )

    def _emit_progress(self, completed: int, total: int) -> None:
        percent = int((completed / total) * 100)
        self.progress_updated.emit(percent)
