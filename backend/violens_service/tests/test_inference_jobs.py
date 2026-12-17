import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from models.action import Action
from models.inference_job import InferenceJobStatus
from services import videos_service
from services.videos_service import VideosService


def run(coro):
    return asyncio.run(coro)


def make_user(**overrides):
    data = {"id": 1, "credits": 10, "is_admin": False}
    data.update(overrides)
    return SimpleNamespace(**data)


def make_video(**overrides):
    data = {
        "id": 10,
        "is_violent": True,
        "path": "dataset1/clip.mp4",
        "dataset": SimpleNamespace(inference_model_id=3),
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_create_inference_job_enqueues_classification(monkeypatch):
    users_repo = Mock()
    videos_repo = Mock()
    actions_repo = Mock()
    history_repo = Mock()
    models_repo = Mock()
    jobs_repo = Mock()

    users_repo.get_by_id = AsyncMock(return_value=make_user())
    users_repo.deduct_credits_atomic = AsyncMock(return_value=8)
    users_repo.refund_credits_atomic = AsyncMock(return_value=None)
    videos_repo.get_by_id_for_classification = AsyncMock(return_value=make_video())
    actions_repo.get_inference_action_by_action_id = AsyncMock(return_value=SimpleNamespace(credits=2))
    models_repo.get_by_id = AsyncMock(return_value=SimpleNamespace(path="models/ds/model.onnx"))

    async def fake_create(job):
        return job

    jobs_repo.create = AsyncMock(side_effect=fake_create)

    published = []

    async def fake_publish(routing_key, payload):
        published.append((routing_key, payload))
        return payload

    monkeypatch.setattr(videos_service, "publish_inference_job", fake_publish)

    service = VideosService(
        videos_repo, history_repo, users_repo, actions_repo, models_repo, jobs_repo
    )
    dto = run(service.create_inference_job(10, Action.CLASSIFICATION.value, make_user()))

    assert dto.status == InferenceJobStatus.QUEUED.value
    assert dto.action_id == Action.CLASSIFICATION.value
    assert len(published) == 1
    assert published[0][0] == "inference.classification.requested"
    assert published[0][1]["inference_model_path"] == "models/ds/model.onnx"
    users_repo.deduct_credits_atomic.assert_awaited_once_with(1, 2)
    users_repo.refund_credits_atomic.assert_not_awaited()


def test_create_inference_job_refunds_on_publish_error(monkeypatch):
    users_repo = Mock()
    videos_repo = Mock()
    actions_repo = Mock()
    history_repo = Mock()
    models_repo = Mock()
    jobs_repo = Mock()

    users_repo.get_by_id = AsyncMock(return_value=make_user())
    users_repo.deduct_credits_atomic = AsyncMock(return_value=7)
    users_repo.refund_credits_atomic = AsyncMock(return_value=None)
    videos_repo.get_by_id = AsyncMock(return_value=make_video())
    actions_repo.get_inference_action_by_action_id = AsyncMock(return_value=SimpleNamespace(credits=3))
    jobs_repo.create = AsyncMock(side_effect=lambda job: job)
    jobs_repo.mark_failed = AsyncMock(return_value=None)

    async def fail_publish(_rk, _payload):
        raise RuntimeError("broker down")

    monkeypatch.setattr(videos_service, "publish_inference_job", fail_publish)

    service = VideosService(
        videos_repo, history_repo, users_repo, actions_repo, models_repo, jobs_repo
    )

    with pytest.raises(HTTPException) as exc:
        run(service.create_inference_job(10, Action.PEOPLE_TRACKING.value, make_user()))

    assert exc.value.status_code == 500
    users_repo.refund_credits_atomic.assert_awaited_once_with(1, 3)


def test_get_inference_job_returns_presigned_url_when_completed(monkeypatch):
    job_id = uuid.uuid4()
    job = SimpleNamespace(
        id=job_id,
        user_id=1,
        video_id=10,
        action_id=Action.CLASSIFICATION,
        status=InferenceJobStatus.COMPLETED.value,
        result_video_key=f"results/{job_id}.mp4",
        predicted_label="1",
        confidence=0.92,
        predicted_class_probability=0.88,
        tracked_people_count=None,
        error_message=None,
    )
    jobs_repo = Mock()
    jobs_repo.get_by_id = AsyncMock(return_value=job)
    monkeypatch.setattr(videos_service, "get_presigned_url", AsyncMock(return_value="https://r2.example/signed.mp4"))

    service = VideosService(Mock(), Mock(), Mock(), Mock(), Mock(), jobs_repo)
    dto = run(service.get_inference_job(str(job_id), make_user(id=1)))

    assert dto.status == "COMPLETED"
    assert dto.result_video_url == "https://r2.example/signed.mp4"
    assert dto.predicted_label == "1"


def test_get_inference_job_forbids_other_user():
    job_id = uuid.uuid4()
    job = SimpleNamespace(id=job_id, user_id=2)
    jobs_repo = Mock()
    jobs_repo.get_by_id = AsyncMock(return_value=job)

    service = VideosService(Mock(), Mock(), Mock(), Mock(), Mock(), jobs_repo)
    with pytest.raises(HTTPException) as exc:
        run(service.get_inference_job(str(job_id), make_user(id=1, is_admin=False)))

    assert exc.value.status_code == 403
