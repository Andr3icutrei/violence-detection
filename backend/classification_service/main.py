import logging
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from core.routers import classification_router
from exception_handling.exception_handler import global_exception_handler

from services.inference_runtime import load_inference_runtime
from worker import ClassificationWorker

logger = logging.getLogger("classification_service.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    inference_runtime = load_inference_runtime()
    app.state.inference_runtime = inference_runtime
    worker = ClassificationWorker(inference_runtime)
    try:
        await worker.start()
    except Exception as exc:
        logger.warning("ClassificationWorker did not start (RabbitMQ unavailable): %s", exc)
    try:
        yield
    finally:
        await worker.close()
        app.state.videos_service = None
        app.state.inference_runtime = None

app = FastAPI(title="Violence People tracking API", lifespan=lifespan)

app.include_router(classification_router.router)

origins = [
    "https://localhost:8000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(Exception, global_exception_handler)

@app.get("/")
def root():
    return {"message": "Violence Detection API is running"}

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8002,
        ssl_keyfile="./key.pem",
        ssl_certfile="./cert.pem"
    )