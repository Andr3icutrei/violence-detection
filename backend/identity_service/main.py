from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from fastapi import FastAPI
from sqlalchemy import select, update
import uvicorn

from config import get_settings
from database import Base, SessionLocal, _engine
from models import CreditReservation, IdentityUser, PlatformSetting, ReservationStatus
from routers import internal_credits_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("identity_service")

scheduler = AsyncIOScheduler()


async def refill_daily_credits() -> None:
    async with SessionLocal() as session:
        setting_res = await session.execute(
            select(PlatformSetting).where(PlatformSetting.key == "default_credits")
        )
        row = setting_res.scalars().first()
        delta = int(row.value) if row is not None else get_settings().default_credits
        if delta <= 0:
            return
        await session.execute(
            update(IdentityUser)
            .where(IdentityUser.is_active == True, IdentityUser.is_banned == False)
            .values(credits=IdentityUser.credits + delta)
        )
        await session.commit()
        logger.info("Applied daily credit refill (+%d) to active non-banned users", delta)


async def sweep_expired_reservations() -> None:
    now = datetime.now(timezone.utc)
    async with SessionLocal() as session:
        res = await session.execute(
            select(CreditReservation)
            .where(
                CreditReservation.status == ReservationStatus.HELD.value,
                CreditReservation.expires_at < now,
            )
            .with_for_update(skip_locked=True)
        )
        expired = list(res.scalars().all())
        if not expired:
            return
        for reservation in expired:
            await session.execute(
                update(IdentityUser)
                .where(IdentityUser.id == reservation.user_id)
                .values(credits=IdentityUser.credits + reservation.amount)
            )
            reservation.status = ReservationStatus.RELEASED.value
            session.add(reservation)
        await session.commit()
        logger.info("Released %d expired credit reservation(s)", len(expired))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        async with _engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    except Exception as exc:
        logger.warning("Could not initialize identity_service tables on startup: %s", exc)

    scheduler.add_job(refill_daily_credits, trigger=CronTrigger(hour=0, minute=0))
    scheduler.add_job(
        sweep_expired_reservations,
        trigger=IntervalTrigger(minutes=get_settings().credit_sweeper_interval_minutes),
    )
    scheduler.start()
    try:
        yield
    finally:
        scheduler.shutdown()


app = FastAPI(title="VIOLENS Identity & Credits Service", lifespan=lifespan)
app.include_router(internal_credits_router.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "identity_service"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003)
