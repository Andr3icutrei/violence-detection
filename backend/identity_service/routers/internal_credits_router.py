from datetime import datetime, timedelta, timezone
import uuid
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from database import get_db
from models import (
    CreditReservation,
    IdentityInferenceAction,
    IdentityUser,
    PlatformSetting,
    ReservationStatus,
)
from schemas import (
    BatchUsersRequestDto,
    CommitCreditsRequestDto,
    DefaultCreditsSettingDto,
    ReleaseCreditsRequestDto,
    ReservationStatusResponseDto,
    ReserveCreditsRequestDto,
    ReserveCreditsResponseDto,
    UserIdentityDto,
)
from violens_auth.dependencies import require_internal_auth
from violens_auth.internal_jwt import AUD_IDENTITY, ISSUER_GATEWAY, ISSUER_VIOLENS

router = APIRouter(
    prefix="/internal",
    tags=["Internal Identity & Credits"],
    dependencies=[
        Depends(
            require_internal_auth(
                audience=AUD_IDENTITY,
                issuers=(ISSUER_VIOLENS, ISSUER_GATEWAY),
            )
        )
    ],
)


@router.post("/credits/reserve", response_model=ReserveCreditsResponseDto, status_code=status.HTTP_200_OK)
async def reserve_credits(
    payload: ReserveCreditsRequestDto,
    db: AsyncSession = Depends(get_db),
) -> ReserveCreditsResponseDto:
    existing_res = await db.execute(
        select(CreditReservation).where(
            CreditReservation.idempotency_key == payload.idempotency_key
        )
    )
    existing = existing_res.scalars().first()
    if existing is not None:
        user_res = await db.execute(select(IdentityUser).where(IdentityUser.id == existing.user_id))
        user = user_res.scalars().first()
        return ReserveCreditsResponseDto(
            reservation_id=str(existing.id),
            user_id=existing.user_id,
            action_id=existing.action_id,
            amount=existing.amount,
            status=existing.status,
            remaining_credits=user.credits if user is not None else 0,
        )

    action_res = await db.execute(
        select(IdentityInferenceAction).where(
            IdentityInferenceAction.action_id == payload.action_id
        )
    )
    action = action_res.scalars().first()
    if action is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Inference action not found.")

    user_res = await db.execute(
        select(IdentityUser).where(IdentityUser.id == payload.user_id).with_for_update()
    )
    user = user_res.scalars().first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    if user.is_banned:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User is banned.")
    if user.credits < action.credits:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Not enough credits to perform this action.",
        )

    user.credits -= action.credits
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=get_settings().credit_reservation_ttl_seconds
    )
    reservation = CreditReservation(
        id=uuid.uuid4(),
        user_id=user.id,
        action_id=action.action_id,
        amount=action.credits,
        status=ReservationStatus.HELD.value,
        idempotency_key=payload.idempotency_key,
        expires_at=expires_at,
    )
    db.add(user)
    db.add(reservation)
    await db.commit()
    await db.refresh(reservation)

    return ReserveCreditsResponseDto(
        reservation_id=str(reservation.id),
        user_id=reservation.user_id,
        action_id=reservation.action_id,
        amount=reservation.amount,
        status=reservation.status,
        remaining_credits=user.credits,
    )


@router.post("/credits/commit", response_model=ReservationStatusResponseDto, status_code=status.HTTP_200_OK)
async def commit_credits(
    payload: CommitCreditsRequestDto,
    db: AsyncSession = Depends(get_db),
) -> ReservationStatusResponseDto:
    try:
        res_id = uuid.UUID(payload.reservation_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid reservation_id.") from exc

    result = await db.execute(
        select(CreditReservation).where(CreditReservation.id == res_id).with_for_update()
    )
    reservation = result.scalars().first()
    if reservation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reservation not found.")

    if reservation.status == ReservationStatus.COMMITTED.value:
        return ReservationStatusResponseDto(reservation_id=str(reservation.id), status=reservation.status)
    if reservation.status == ReservationStatus.RELEASED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot commit a reservation that was already released.",
        )

    reservation.status = ReservationStatus.COMMITTED.value
    reservation.external_ref = payload.external_ref
    db.add(reservation)
    await db.commit()
    return ReservationStatusResponseDto(reservation_id=str(reservation.id), status=reservation.status)


@router.post("/credits/release", response_model=ReservationStatusResponseDto, status_code=status.HTTP_200_OK)
async def release_credits(
    payload: ReleaseCreditsRequestDto,
    db: AsyncSession = Depends(get_db),
) -> ReservationStatusResponseDto:
    try:
        res_id = uuid.UUID(payload.reservation_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid reservation_id.") from exc

    result = await db.execute(
        select(CreditReservation).where(CreditReservation.id == res_id).with_for_update()
    )
    reservation = result.scalars().first()
    if reservation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reservation not found.")

    if reservation.status == ReservationStatus.RELEASED.value:
        return ReservationStatusResponseDto(reservation_id=str(reservation.id), status=reservation.status)
    if reservation.status == ReservationStatus.COMMITTED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot release a reservation that was already committed.",
        )

    user_res = await db.execute(
        select(IdentityUser).where(IdentityUser.id == reservation.user_id).with_for_update()
    )
    user = user_res.scalars().first()
    if user is not None:
        user.credits += reservation.amount
        db.add(user)

    reservation.status = ReservationStatus.RELEASED.value
    db.add(reservation)
    await db.commit()
    return ReservationStatusResponseDto(reservation_id=str(reservation.id), status=reservation.status)


@router.get("/users/{user_id}", response_model=UserIdentityDto, status_code=status.HTTP_200_OK)
async def get_user_identity(
    user_id: int,
    db: AsyncSession = Depends(get_db),
) -> UserIdentityDto:
    res = await db.execute(select(IdentityUser).where(IdentityUser.id == user_id))
    user = res.scalars().first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserIdentityDto(
        id=user.id,
        email=user.email,
        credits=user.credits,
        is_admin=user.is_admin,
        is_active=user.is_active,
        is_banned=user.is_banned,
    )


@router.post("/users/batch", response_model=List[UserIdentityDto], status_code=status.HTTP_200_OK)
async def get_users_batch(
    payload: BatchUsersRequestDto,
    db: AsyncSession = Depends(get_db),
) -> List[UserIdentityDto]:
    if not payload.user_ids:
        return []
    res = await db.execute(select(IdentityUser).where(IdentityUser.id.in_(payload.user_ids)))
    users = res.scalars().all()
    return [
        UserIdentityDto(
            id=u.id,
            email=u.email,
            credits=u.credits,
            is_admin=u.is_admin,
            is_active=u.is_active,
            is_banned=u.is_banned,
        )
        for u in users
    ]


@router.get("/settings/default_credits", response_model=DefaultCreditsSettingDto)
async def get_default_credits(db: AsyncSession = Depends(get_db)) -> DefaultCreditsSettingDto:
    res = await db.execute(select(PlatformSetting).where(PlatformSetting.key == "default_credits"))
    row = res.scalars().first()
    val = int(row.value) if row is not None else get_settings().default_credits
    return DefaultCreditsSettingDto(default_credits=val)


@router.patch("/settings/default_credits", response_model=DefaultCreditsSettingDto)
async def update_default_credits(
    payload: DefaultCreditsSettingDto,
    db: AsyncSession = Depends(get_db),
) -> DefaultCreditsSettingDto:
    res = await db.execute(select(PlatformSetting).where(PlatformSetting.key == "default_credits"))
    row = res.scalars().first()
    if row is None:
        row = PlatformSetting(key="default_credits", value=str(payload.default_credits))
    else:
        row.value = str(payload.default_credits)
    db.add(row)
    await db.commit()
    return DefaultCreditsSettingDto(default_credits=payload.default_credits)
