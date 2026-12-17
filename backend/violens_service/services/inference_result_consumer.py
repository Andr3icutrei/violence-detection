import json
import logging
import uuid

import aio_pika
from aio_pika import ExchangeType
from aio_pika.abc import AbstractIncomingMessage

from api.routers.users_ws_router import get_users_updated
from core.config import get_settings
from core.database import SessionLocal
from models.action import Action
from models.inference_history import InferenceHistory
from models.inference_history_classification import InferenceHistoryClassification
from models.inference_history_people_tracking import InferenceHistoryPeopleTracking
from models.inference_job import InferenceJobStatus
from repositories.inference_history_repository import InferenceHistoryRepository
from repositories.inference_jobs_repository import InferenceJobsRepository
from repositories.users_repository import UsersRepository
from repositories.videos_repository import VideosRepository

logger = logging.getLogger("violens_service.inference_results")


class InferenceResultConsumer:
    def __init__(self) -> None:
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None

    async def start(self) -> None:
        settings = get_settings()
        self._connection = await aio_pika.connect_robust(settings.rabbitmq_url)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=10)

        exchange = await self._channel.declare_exchange(
            settings.rabbitmq_exchange,
            ExchangeType.TOPIC,
            durable=True,
        )
        queue = await self._channel.declare_queue("inference.results", durable=True)
        await queue.bind(exchange, routing_key="inference.completed")
        await queue.bind(exchange, routing_key="inference.failed")
        await queue.consume(self.handle_message)
        logger.info("Listening for GPU inference results on queue 'inference.results'")

    async def handle_message(self, message: AbstractIncomingMessage) -> None:
        try:
            payload = json.loads(message.body.decode("utf-8"))
            job_id = uuid.UUID(str(payload["job_id"]))
            status_value = str(payload["status"])
        except Exception as exc:
            logger.error("Dropping malformed inference result message: %s", exc)
            await message.reject(requeue=False)
            return

        try:
            async with SessionLocal() as session:
                jobs_repo = InferenceJobsRepository(session)
                users_repo = UsersRepository(session)
                videos_repo = VideosRepository(session)
                history_repo = InferenceHistoryRepository(session)

                job = await jobs_repo.get_by_id(job_id)
                if job is None:
                    logger.warning("Received result for unknown job_id=%s", job_id)
                    await message.ack()
                    return

                # Idempotency guard: ignore duplicate deliveries for already-terminal jobs
                if job.status in (InferenceJobStatus.COMPLETED.value, InferenceJobStatus.FAILED.value):
                    await message.ack()
                    return

                if status_value == InferenceJobStatus.COMPLETED.value:
                    await jobs_repo.mark_completed(
                        job,
                        result_video_key=str(payload["result_video_key"]),
                        predicted_label=(
                            str(payload["predicted_label"])
                            if payload.get("predicted_label") is not None
                            else None
                        ),
                        confidence=(
                            float(payload["confidence"])
                            if payload.get("confidence") is not None
                            else None
                        ),
                        predicted_class_probability=(
                            float(payload["predicted_class_probability"])
                            if payload.get("predicted_class_probability") is not None
                            else None
                        ),
                        tracked_people_count=(
                            int(payload["tracked_people_count"])
                            if payload.get("tracked_people_count") is not None
                            else None
                        ),
                    )
                    if job.video_id is not None:
                        video = await videos_repo.get_by_id(job.video_id)
                        entry = InferenceHistory(
                            video_id=job.video_id,
                            user_id=job.user_id,
                            credits_used=job.credits_reserved,
                        )
                        action_val = (
                            job.action_id
                            if isinstance(job.action_id, Action)
                            else Action(int(job.action_id))
                        )
                        if action_val == Action.CLASSIFICATION and job.predicted_label is not None:
                            detail = InferenceHistoryClassification(
                                ground_truth=(
                                    int(video.is_violent)
                                    if video is not None and video.is_violent is not None
                                    else None
                                ),
                                prediction=int(job.predicted_label),
                                inference_history=entry,
                            )
                            await history_repo.add_inference_history_classification(detail)
                        elif action_val == Action.PEOPLE_TRACKING and job.tracked_people_count is not None:
                            detail = InferenceHistoryPeopleTracking(
                                people_tracked=job.tracked_people_count,
                                inference_history=entry,
                            )
                            await history_repo.add_inference_history_classification(detail)
                else:
                    error_msg = str(payload.get("error_message") or "Inference failed.")
                    await jobs_repo.mark_failed(job, error_msg)
                    await users_repo.refund_credits_atomic(job.user_id, job.credits_reserved)

                try:
                    await get_users_updated().notify_inference_job_updated(
                        user_id=job.user_id,
                        job_id=str(job.id),
                        job_status=job.status,
                    )
                except Exception:
                    logger.warning("Failed to publish WS notification for job_id=%s", job_id)

            await message.ack()
        except Exception:
            logger.exception("Error processing inference result for job_id=%s", job_id)
            await message.nack(requeue=True)

    async def close(self) -> None:
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
