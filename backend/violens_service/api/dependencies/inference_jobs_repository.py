from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import get_db
from repositories.inference_jobs_repository import InferenceJobsRepository


def get_inference_jobs_repository(db: AsyncSession = Depends(get_db)) -> InferenceJobsRepository:
    return InferenceJobsRepository(db)
