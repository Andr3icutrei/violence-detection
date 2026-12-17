import json
import logging
import os

import aio_pika
from aio_pika import DeliveryMode, ExchangeType, Message
from aio_pika.abc import AbstractIncomingMessage

from helpers.bucket_helper import upload_object_from_file
from services.classification_service import ClassificationService
from services.inference_runtime import InferenceRuntime

logger = logging.getLogger("classification_service.worker")


class ClassificationWorker:
    def __init__(self, inference_runtime: InferenceRuntime):
        self.classification_service = ClassificationService(inference_runtime)
        self.rabbitmq_url = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/")
        self.exchange_name = os.getenv("RABBITMQ_EXCHANGE", "violens.events")
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._exchange: aio_pika.abc.AbstractExchange | None = None

    async def start(self) -> None:
        self._connection = await aio_pika.connect_robust(self.rabbitmq_url)
        self._channel = await self._connection.channel()
        # Process one GPU job at a time to prevent VRAM exhaustion
        await self._channel.set_qos(prefetch_count=1)

        self._exchange = await self._channel.declare_exchange(
            self.exchange_name,
            ExchangeType.TOPIC,
            durable=True,
        )
        queue = await self._channel.declare_queue("inference.classification", durable=True)
        await queue.bind(self._exchange, routing_key="inference.classification.requested")
        await queue.consume(self.handle_message)
        logger.info("ClassificationWorker listening on queue 'inference.classification'")

    async def _publish_result(self, routing_key: str, payload: dict) -> None:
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
            job_id = str(payload["job_id"])
            video_path = str(payload["video_path"])
            inference_model_path = str(payload["inference_model_path"])
        except Exception as exc:
            logger.error("Dropping malformed classification job message: %s", exc)
            await message.reject(requeue=False)
            return

        overlay_path = ""
        temp_video_path = ""
        try:
            result, temp_video_path = await self.classification_service.classify_and_occlusion_video(
                video_path=video_path,
                inference_model_path=inference_model_path,
            )
            overlay_path = result.video_path
            ext = os.path.splitext(overlay_path)[1].lower() or ".mp4"
            content_type = "video/x-msvideo" if ext == ".avi" else "video/mp4"
            result_key = f"results/{job_id}{ext}"

            await upload_object_from_file(overlay_path, result_key, content_type=content_type)
            await self._publish_result(
                "inference.completed",
                {
                    "job_id": job_id,
                    "status": "COMPLETED",
                    "result_video_key": result_key,
                    "predicted_label": str(result.predicted_label),
                    "confidence": float(result.confidence),
                    "predicted_class_probability": float(result.predicted_class_probability),
                },
            )
            await message.ack()
            logger.info("Completed classification job_id=%s -> %s", job_id, result_key)
        except Exception as exc:
            logger.exception("Classification job_id=%s failed", job_id)
            await self._publish_result(
                "inference.failed",
                {
                    "job_id": job_id,
                    "status": "FAILED",
                    "error_message": str(exc),
                },
            )
            await message.ack()
        finally:
            for path in (overlay_path, temp_video_path):
                if path and os.path.exists(path):
                    os.remove(path)

    async def close(self) -> None:
        if self._connection and not self._connection.is_closed:
            await self._connection.close()
