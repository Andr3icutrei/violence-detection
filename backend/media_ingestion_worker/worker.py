import asyncio
import json
import logging
import os
import tempfile

import aio_pika
from aio_pika import DeliveryMode, ExchangeType, Message
from aio_pika.abc import AbstractIncomingMessage

from config import Settings
from storage import R2StorageClient
from validator import extract_video_metadata, validate_3dcnn_onnx_file

logger = logging.getLogger("media_ingestion_worker.worker")


class MediaIngestionWorker:
    def __init__(self, settings: Settings, storage: R2StorageClient):
        self.settings = settings
        self.storage = storage
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._exchange: aio_pika.abc.AbstractExchange | None = None

    async def start(self) -> None:
        self._connection = await aio_pika.connect_robust(self.settings.rabbitmq_url)
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=self.settings.rabbitmq_prefetch_count)

        self._exchange = await self._channel.declare_exchange(
            self.settings.rabbitmq_exchange,
            ExchangeType.TOPIC,
            durable=True,
        )
        queue = await self._channel.declare_queue(self.settings.rabbitmq_queue, durable=True)
        await queue.bind(self._exchange, routing_key="dataset.ingested")
        await queue.consume(self.handle_message)
        logger.info("MediaIngestionWorker listening on queue '%s'", self.settings.rabbitmq_queue)

    async def _publish(self, routing_key: str, payload: dict) -> None:
        if self._exchange is None:
            return
        msg = Message(
            body=json.dumps(payload).encode("utf-8"),
            content_type="application/json",
            delivery_mode=DeliveryMode.PERSISTENT,
        )
        await self._exchange.publish(msg, routing_key=routing_key)

    async def handle_message(self, message: AbstractIncomingMessage) -> None:
        try:
            payload = json.loads(message.body.decode("utf-8"))
            dataset_id = int(payload["dataset_id"])
            dataset_name = str(payload["dataset_name"])
            video_keys = list(payload["video_keys"])
            model_key = str(payload["model_key"])
        except Exception as exc:
            logger.error("Dropping malformed dataset.ingested message: %s", exc)
            await message.reject(requeue=False)
            return

        temp_paths: list[str] = []
        try:
            # 1. Download and validate ONNX model
            fd, model_temp = tempfile.mkstemp(suffix=".onnx")
            os.close(fd)
            temp_paths.append(model_temp)
            await self.storage.download_to_file(
                self.settings.bucket_name_models,
                model_key,
                model_temp,
            )
            await asyncio.to_thread(validate_3dcnn_onnx_file, model_temp)

            # 2. Download each video and extract duration / fps
            extracted_videos: list[dict] = []
            for key in video_keys:
                vfd, video_temp = tempfile.mkstemp(suffix=".mp4")
                os.close(vfd)
                temp_paths.append(video_temp)
                size_bytes = await self.storage.download_to_file(
                    self.settings.bucket_name_datasets,
                    key,
                    video_temp,
                )
                duration, fps = await asyncio.to_thread(extract_video_metadata, video_temp)
                extracted_videos.append(
                    {
                        "name": os.path.basename(key),
                        "path": key,
                        "duration": duration,
                        "frame_rate": fps,
                        "size_bytes": size_bytes,
                    }
                )
                if os.path.exists(video_temp):
                    os.remove(video_temp)

            await self._publish(
                "dataset.ingestion.completed",
                {
                    "dataset_id": dataset_id,
                    "dataset_name": dataset_name,
                    "videos": extracted_videos,
                },
            )
            await message.ack()
            logger.info("Ingested dataset_id=%d (%d videos)", dataset_id, len(extracted_videos))
        except Exception as exc:
            logger.exception("Ingestion failed for dataset_id=%d", dataset_id)
            await self._publish(
                "dataset.ingestion.failed",
                {
                    "dataset_id": dataset_id,
                    "dataset_name": dataset_name,
                    "model_key": model_key,
                    "error_message": str(exc),
                },
            )
            await message.ack()
        finally:
            for path in temp_paths:
                if path and os.path.exists(path):
                    os.remove(path)

    async def close(self) -> None:
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
