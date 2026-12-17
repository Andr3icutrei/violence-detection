from datetime import datetime, timezone
import uuid

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from models.inference_job import InferenceJob, InferenceJobStatus


class InferenceJobsRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, job: InferenceJob) -> InferenceJob:
        try:
            self.db.add(job)
            await self.db.commit()
            await self.db.refresh(job)
            return job
        except SQLAlchemyError as exc:
            await self.db.rollback()
            raise exc

    async def get_by_id(self, job_id: uuid.UUID) -> InferenceJob | None:
        result = await self.db.execute(select(InferenceJob).where(InferenceJob.id == job_id))
        return result.scalars().first()

    async def mark_completed(
        self,
        job: InferenceJob,
        *,
        result_video_key: str,
        predicted_label: str | None = None,
        confidence: float | None = None,
        predicted_class_probability: float | None = None,
        tracked_people_count: int | None = None,
    ) -> InferenceJob:
        now = datetime.now(timezone.utc)
        job.status = InferenceJobStatus.COMPLETED.value
        job.result_video_key = result_video_key
        job.predicted_label = predicted_label
        job.confidence = confidence
        job.predicted_class_probability = predicted_class_probability
        job.tracked_people_count = tracked_people_count
        job.updated_at = now
        job.completed_at = now
        try:
            self.db.add(job)
            await self.db.commit()
            await self.db.refresh(job)
            return job
        except SQLAlchemyError as exc:
            await self.db.rollback()
            raise exc

    async def mark_failed(self, job: InferenceJob, error_message: str) -> InferenceJob:
        now = datetime.now(timezone.utc)
        job.status = InferenceJobStatus.FAILED.value
        job.error_message = error_message
        job.updated_at = now
        job.completed_at = now
        try:
            self.db.add(job)
            await self.db.commit()
            await self.db.refresh(job)
            return job
        except SQLAlchemyError as exc:
            await self.db.rollback()
            raise exc
