import pytest
from unittest.mock import patch
from picture_tool.tracking.experiment_tracker import (
    MLflowTracker,
    TrackingInfrastructureError,
    TrackingDomainError,
)

@patch("picture_tool.tracking.experiment_tracker.mlflow")
def test_mlflow_tracker_infrastructure_error_init(mock_mlflow):
    """Test that MLflowTracker raises infrastructure err instead of silently failing."""
    from picture_tool.tracking.experiment_tracker import MlflowException
    
    mock_mlflow.set_tracking_uri.side_effect = MlflowException("Server down")
    
    with pytest.raises(TrackingInfrastructureError, match="Failed to setup MLflow"):
        MLflowTracker(tracking_uri="http://bad-uri")

@patch("picture_tool.tracking.experiment_tracker.mlflow")
def test_mlflow_tracker_domain_error_artifact(mock_mlflow):
    """Test that missing artifact throws a domain error."""
    tracker = MLflowTracker(tracking_uri="http://good-uri")
    
    with pytest.raises(TrackingDomainError, match="Artifact not found"):
        tracker.log_artifact("/path/to/nonexistent/file.txt")
        
@patch("picture_tool.tracking.experiment_tracker.mlflow")
def test_mlflow_tracker_infrastructure_error_log(mock_mlflow):
    """Test that failing to log params throws infrastructure error."""
    from picture_tool.tracking.experiment_tracker import MlflowException
    
    tracker = MLflowTracker(tracking_uri="http://good-uri")
    mock_mlflow.log_params.side_effect = MlflowException("Network Timeout")
    
    with pytest.raises(TrackingInfrastructureError, match="MLflow log_params failed"):
        tracker.log_params({"lr": 0.01})


@patch("picture_tool.tracking.experiment_tracker.mlflow")
def test_the_default_file_store_is_opted_into_for_mlflow_3(mock_mlflow, monkeypatch, tmp_path):
    """Regression: mlflow 3.17 refuses ./mlruns unless MLFLOW_ALLOW_FILE_STORE is set.

    The refusal escaped the training thread, so every YOLO job in the locked
    environment quit at its first training step with its status still
    "training".
    """
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
    monkeypatch.chdir(tmp_path)

    MLflowTracker()

    import os

    assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "true"
    (uri,), _ = mock_mlflow.set_tracking_uri.call_args
    assert uri.startswith("file:///") and uri.endswith("/mlruns")


@patch("picture_tool.tracking.experiment_tracker.mlflow")
def test_an_explicit_tracking_uri_is_left_alone(mock_mlflow, monkeypatch):
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)

    MLflowTracker(tracking_uri="sqlite:///x.db")

    import os

    assert "MLFLOW_ALLOW_FILE_STORE" not in os.environ
