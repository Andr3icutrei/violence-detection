import uvicorn
from contextlib import asynccontextmanager

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from apscheduler.triggers.cron import CronTrigger

from api.routers import users_router, auth_router, videos_router, datasets_router, inference_actions_router, \
    inference_history_router, users_ws_router, datasets_ws_router, credits_router
from api.routers.users_ws_router import get_users_updated
from core.config import get_settings
from core.database import SessionLocal
from exception_handling.exception_handler import global_exception_handler
from notifier.user_events_notifier import UserEventsNotifier
from repositories.users_repository import UsersRepository
from services.users_service import UsersService

@asynccontextmanager
async def lifespan(app: FastAPI):
    trigger = CronTrigger(hour=0, minute=0)
    scheduler.add_job(cron_wrapper, trigger=trigger)
    scheduler.start()
    try:
        yield
    finally:
        scheduler.shutdown()
        app.state.videos_service = None
        app.state.inference_runtime = None


scheduler = AsyncIOScheduler()
app = FastAPI(title="Violence Detection API", lifespan=lifespan)

app.include_router(users_router.router)
app.include_router(videos_router.router)
app.include_router(auth_router.router)
app.include_router(datasets_router.router)
app.include_router(inference_actions_router.router)
app.include_router(inference_history_router.router)
app.include_router(users_ws_router.router)
app.include_router(datasets_ws_router.router)
app.include_router(credits_router.router)

origins = get_settings().cors_allow_origins_list

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Predicted-Label",
        "X-Confidence",
        "X-Predicted-Class-Probability",
        "X-Tracked-People-Count"
    ],
)

app.add_exception_handler(Exception, global_exception_handler)

async def cron_wrapper():
    async with SessionLocal() as session:
        users_repo = UsersRepository(session)
        notifier = UserEventsNotifier(get_users_updated())
        users_service = UsersService(users_repo, notifier)
        await users_service.update_all_users_credits()

@app.get("/")
def root():
    return {"message": "Violence Detection API is running"}

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        ssl_keyfile="./key.pem",
        ssl_certfile="./cert.pem"
    )