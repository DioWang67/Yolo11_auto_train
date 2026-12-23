"""An operator job runs on the config it was prepared with, not on later edits of the YAML."""

import logging
import os
import time
from types import SimpleNamespace

import yaml

import picture_tool.gui.task_thread as task_thread
import picture_tool.main_pipeline as main_pipeline
from picture_tool.pipeline.core import Task


def test_worker_passes_reload_flag_to_run_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured: dict = {}
    monkeypatch.setattr(task_thread.pipeline, "run_pipeline", lambda *args, **kwargs: captured.update(kwargs))
    worker = task_thread.WorkerThread(
        ["demo"],
        {"pipeline": {"log_file": str(tmp_path / "pipeline.log")}},
        config_path=str(tmp_path / "frozen.yaml"),
        reload_config=False,
    )

    worker.run()

    assert captured["reload_config"] is False


def test_yaml_edit_between_tasks_does_not_change_an_operator_run(tmp_path, monkeypatch):
    original = tmp_path / "default_pipeline.yaml"
    original.write_text(yaml.safe_dump({"yolo_training": {"deploy": {"enabled": True}}}), encoding="utf-8")
    seen: list[bool] = []

    def edit_the_yaml(config, args):
        original.write_text(yaml.safe_dump({"yolo_training": {"deploy": {"enabled": False}}}), encoding="utf-8")
        later = time.time() + 5
        os.utime(original, (later, later))

    monkeypatch.setattr(
        main_pipeline,
        "build_task_registry",
        lambda config: {
            "first": Task(name="first", run=edit_the_yaml),
            "second": Task(name="second", run=lambda config, args: seen.append(config["yolo_training"]["deploy"]["enabled"])),
        },
    )
    monkeypatch.setattr(main_pipeline, "validate_config_schema", lambda cfg, **_: cfg)
    monkeypatch.setattr(main_pipeline, "_auto_device", lambda cfg, logger: None)

    main_pipeline.run_pipeline(
        ["first", "second"],
        {"yolo_training": {"deploy": {"enabled": True}}},
        logging.getLogger("test"),
        SimpleNamespace(config=str(original), force=False, product=None),
        reload_config=False,
        include_dependencies=False,
    )

    assert seen == [True]
