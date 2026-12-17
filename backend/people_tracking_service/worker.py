import json
import logging
import os

import aio_pika
from aio_pika import DeliveryMode, ExchangeType, Message
from aio_pika.abc import AbstractIncomingMessage

from helpers.bucket_helper import upload_object_from_file
from services.inference_runtime import InferenceRuntime
from services.people_tracking import PeopleTrackingService

logger = logging.getLogger("people_tracking_service.worker")


class PeopleTrackingWorker:
    def __init__(self, inference_runtime: InferenceRuntime):
        self.tracking_service = PeopleTrackingService(inference_runtime)
        self.rabbitmq_url = os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672/")
        self.exchange_name = os.getenv("RABBITMQ_EXCHANGE", "violens.events")
        self._connection: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._exchange: aio_pika.abc.AbstractExchange | None = None

    async def start(self) -> None:
        self._connection = await aio_pika.connect_robust(self.rabbitmq_url)
        self._channel = await self._connection.channel()
        # Process one GPU job at a time to protect VRAM and YOLO tracker state
        await self._channel.set_qos(prefetch_count=1)

        self._exchange = await self._channel.declare_exchange(
            self.exchange_name,
            ExchangeType.TOPIC,
            durable=True,
        )
        queue = await self._channel.declare_queue("inference.tracking", durable=True)
        await queue.bind(self._exchange, routing_key="inference.tracking.requested")
        await queue.consume(self.handle_message)
        logger.info("PeopleTrackingWorker listening on queue 'inference.tracking'")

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
        except Exception as exc:
            logger.error("Dropping malformed tracking job message: %s", exc)
            await message.reject(requeue=False)
            return

        overlay_path = ""
        temp_video_path = ""
        try:
            overlay_path, people_tracked, temp_video_path = await self.tracking_service.people_tracking(
                video_path=video_path,
            )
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
                    "tracked_people_count": int(people_tracked),
                },
            )
            await message.ack()
            logger.info("Completed people tracking job_id=%s -> %s", job_id, result_key)
        except Exception as exc:
            logger.exception("People tracking job_id=%s failed", job_id)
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
