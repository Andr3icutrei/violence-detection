import asyncio
import logging
import signal

from config import get_settings
from consumer import NotificationConsumer
from sender import SmtpEmailSender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("notification_service")


async def run() -> None:
    settings = get_settings()
    sender = SmtpEmailSender(settings)
    consumer = NotificationConsumer(settings, sender)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows event loops do not support add_signal_handler
            pass

    await consumer.start()
    logger.info("notification_service started")
    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        logger.info("notification_service shutting down")
        await consumer.close()


if __name__ == "__main__":
    asyncio.run(run())
