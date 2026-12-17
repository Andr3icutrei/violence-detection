import json
import logging

import aio_pika
from aio_pika import ExchangeType
from aio_pika.abc import AbstractIncomingMessage

from api.routers.datasets_ws_router import get_datasets_updated
from core.config import get_settings
from core.database import SessionLocal
from helpers.bucket_helper import delete_dataset_videos, delete_inference_model_object
from models import Video
from models.dataset_status import DatasetStatus
from repositories.datasets_repository import DatasetsRepository
from repositories.inference_models_repository import InferenceModelsRepository

logger = logging.getLogger("violens_service.dataset_ingestion_consumer")


class DatasetIngestionConsumer:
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
        queue = await self._channel.declare_queue("dataset.ingestion.results", durable=True)
        await queue.bind(exchange, routing_key="dataset.ingestion.completed")
        await queue.bind(exchange, routing_key="dataset.ingestion.failed")
        await queue.consume(self.handle_message)
        logger.info("Listening for dataset ingestion results on queue 'dataset.ingestion.results'")

    async def handle_message(self, message: AbstractIncomingMessage) -> None:
        try:
            payload = json.loads(message.body.decode("utf-8"))
            dataset_id = int(payload["dataset_id"])
            routing_key = message.routing_key or ""
        except Exception as exc:
            logger.error("Dropping malformed dataset ingestion result: %s", exc)
            await message.reject(requeue=False)
            return

        try:
            async with SessionLocal() as session:
                datasets_repo = DatasetsRepository(session)
                models_repo = InferenceModelsRepository(session)
                dataset = await datasets_repo.get_by_id_with_videos(dataset_id)
                if dataset is None:
                    await message.ack()
                    return

                if routing_key == "dataset.ingestion.completed":
                    for item in payload.get("videos", []):
                        session.add(
                            Video(
                                name=str(item["name"]),
                                path=str(item["path"]),
                                duration=float(item["duration"]),
                                frame_rate=float(item["frame_rate"]),
                                dataset_id=dataset.id,
                            )
                        )
                    dataset.comment = None
                    await datasets_repo.save(dataset)
                else:
                    error_msg = str(payload.get("error_message") or "Media ingestion failed.")
                    dataset_name = str(dataset.name)
                    model_id = dataset.inference_model_id
                    model_key = payload.get("model_key")
                    dataset.status = DatasetStatus.REJECTED
                    dataset.comment = f"Ingestion failed: {error_msg}"
                    dataset.inference_model_id = None
                    await datasets_repo.delete(dataset)
                    try:
                        await delete_dataset_videos(dataset_name)
                    except Exception:
                        logger.warning("Failed cleaning up R2 videos for failed dataset %s", dataset_name)
                    if model_key:
                        try:
                            await delete_inference_model_object(str(model_key))
                        except Exception:
                            logger.warning("Failed cleaning up R2 model %s", model_key)
                    if model_id:
                        model_record = await models_repo.get_by_id(model_id)
                        if model_record is not None:
                            await models_repo.delete(model_record)

            try:
                await get_datasets_updated().broadcast_dataset_updated(dataset_id)
            except Exception:
                logger.warning("Failed WS broadcast after ingestion for dataset_id=%d", dataset_id)

            await message.ack()
        except Exception:
            logger.exception("Error handling dataset ingestion result for dataset_id=%d", dataset_id)
            await message.nack(requeue=True)

    async def close(self) -> None:
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
