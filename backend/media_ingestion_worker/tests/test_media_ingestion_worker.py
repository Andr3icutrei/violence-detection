import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

_SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICE_DIR))

import worker as worker_module  # noqa: E402
from config import Settings  # noqa: E402
from worker import MediaIngestionWorker  # noqa: E402


class FakeIncomingMessage:
    def __init__(self, body: bytes):
        self.body = body
        self.ack = AsyncMock()
        self.reject = AsyncMock()


def test_worker_rejects_malformed_message():
    storage = AsyncMock()
    worker = MediaIngestionWorker(Settings(), storage)
    msg = FakeIncomingMessage(b"not-json")

    asyncio.run(worker.handle_message(msg))

    msg.reject.assert_awaited_once_with(requeue=False)
    msg.ack.assert_not_awaited()


def test_worker_publishes_completed_on_valid_assets(monkeypatch):
    storage = AsyncMock()
    storage.download_to_file = AsyncMock(return_value=12345)
    worker = MediaIngestionWorker(Settings(), storage)
    worker._exchange = AsyncMock()

    monkeypatch.setattr(worker_module, "validate_3dcnn_onnx_file", lambda _p: None)
    monkeypatch.setattr(worker_module, "extract_video_metadata", lambda _p: (12.5, 30.0))

    payload = json.dumps(
        {
            "dataset_id": 7,
            "dataset_name": "street_clips",
            "video_keys": ["street_clips/v1.mp4"],
            "model_key": "models/street_clips/model.onnx",
        }
    ).encode("utf-8")
    msg = FakeIncomingMessage(payload)

    asyncio.run(worker.handle_message(msg))

    worker._exchange.publish.assert_awaited_once()
    routing_key = worker._exchange.publish.await_args.kwargs["routing_key"]
    published_body = json.loads(worker._exchange.publish.await_args.args[0].body.decode("utf-8"))
    assert routing_key == "dataset.ingestion.completed"
    assert published_body["dataset_id"] == 7
    assert published_body["videos"][0]["duration"] == 12.5
    assert published_body["videos"][0]["frame_rate"] == 30.0
    msg.ack.assert_awaited_once()


def test_worker_publishes_failed_on_invalid_onnx(monkeypatch):
    storage = AsyncMock()
    storage.download_to_file = AsyncMock(return_value=100)
    worker = MediaIngestionWorker(Settings(), storage)
    worker._exchange = AsyncMock()

    def _boom(_p):
        raise ValueError("Expected 5D input")

    monkeypatch.setattr(worker_module, "validate_3dcnn_onnx_file", _boom)

    payload = json.dumps(
        {
            "dataset_id": 8,
            "dataset_name": "bad_ds",
            "video_keys": ["bad_ds/v1.mp4"],
            "model_key": "models/bad_ds/bad.onnx",
        }
    ).encode("utf-8")
    msg = FakeIncomingMessage(payload)

    asyncio.run(worker.handle_message(msg))

    worker._exchange.publish.assert_awaited_once()
    routing_key = worker._exchange.publish.await_args.kwargs["routing_key"]
    published_body = json.loads(worker._exchange.publish.await_args.args[0].body.decode("utf-8"))
    assert routing_key == "dataset.ingestion.failed"
    assert "5D input" in published_body["error_message"]
    msg.ack.assert_awaited_once()
