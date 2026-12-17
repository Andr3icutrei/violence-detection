import asyncio
import logging
import signal

from config import get_settings
from storage import R2StorageClient
from worker import MediaIngestionWorker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("media_ingestion_worker")


async def run() -> None:
    settings = get_settings()
    storage = R2StorageClient(settings)
    worker = MediaIngestionWorker(settings, storage)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await worker.start()
    logger.info("media_ingestion_worker started")
    try:
        await stop_event.wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        logger.info("media_ingestion_worker shutting down")
        await worker.close()


if __name__ == "__main__":
    asyncio.run(run())
