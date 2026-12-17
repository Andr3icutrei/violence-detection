import asyncio
import os
import tempfile
import uuid
from dataclasses import dataclass
from typing import List, Sequence

import httpx
from fastapi import HTTPException
from starlette import status

from core.config import get_settings
from helpers.bucket_helper import get_presigned_url
from helpers.rabbitmq_publisher import publish_inference_job

from models import Video, InferenceHistory, User, InferenceModel
from models.action import Action
from models.dataset_status import DatasetStatus
from models.inference_action import InferenceAction
from models.inference_history_classification import InferenceHistoryClassification
from models.inference_history_people_tracking import InferenceHistoryPeopleTracking
from models.inference_job import InferenceJob, InferenceJobStatus
from repositories.inference_actions_repository import InferenceActionsRepository
from repositories.inference_history_repository import InferenceHistoryRepository
from repositories.inference_jobs_repository import InferenceJobsRepository
from repositories.users_repository import UsersRepository
from repositories.videos_repository import VideosRepository
from repositories.inference_models_repository import InferenceModelsRepository
from schemas.videos_schema import InferenceJobResponseDto

@dataclass
class InferenceVideoResult:
    video_path: str
    predicted_label: str
    confidence: float
    predicted_class_probability: float

class VideosService:
    def __init__(
        self,
        videos_repository: VideosRepository,
        inference_history_repository: InferenceHistoryRepository,
        users_repository: UsersRepository,
        inference_actions_repository: InferenceActionsRepository,
        inference_models_repository: InferenceModelsRepository,
        inference_jobs_repository: InferenceJobsRepository | None = None,
    ):
        self.videos_repository = videos_repository
        self.inference_history_repository = inference_history_repository
        self.users_repository = users_repository
        self.inference_actions_repository = inference_actions_repository
        self.inference_models_repository = inference_models_repository
        self.inference_jobs_repository = inference_jobs_repository

    async def get_videos_paged(
        self,
        search_term: str | None,
        dataset_id: int | None,
        is_violent: bool | None = None,
        dataset_status: DatasetStatus | None = None,
        asc: bool = True,
        page: int = 0,
        page_size: int = 40,
    ) -> List[Video]:
        videos: Sequence[Video] = await (
            self.videos_repository.get_videos_paged(search_term, dataset_id, is_violent, dataset_status, asc, page, page_size))

        tasks = [get_presigned_url(video.path) for video in videos]
        presigned_urls = await asyncio.gather(*tasks)

        result = []
        for video, url in zip(videos, presigned_urls):
            video.path = url
            result.append(video)

        return result

    async def exists_video(self, video_uid: str) -> bool:
        video: Video = await self.videos_repository.get_by_uid(video_uid)
        return video is not None

    @staticmethod
    def _to_label(is_violent: bool) -> str:
        return "violent" if is_violent else "non-violent"

    async def _get_user_or_404(self, user_id: int) -> User:
        user = await self.users_repository.get_by_id(user_id)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="User not found."
            )
        return user

    async def _get_video_or_404(self, video_id: int, *, for_classification: bool = False) -> Video:
        video = await (
            self.videos_repository.get_by_id_for_classification(video_id)
            if for_classification
            else self.videos_repository.get_by_id(video_id)
        )
        if video is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Video not found."
            )
        return video

    async def _reserve_credits(self, user_id: int, action: InferenceAction) -> None:
        remaining = await self.users_repository.deduct_credits_atomic(user_id, action.credits)
        if remaining is None:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail="Not enough credits to perform this action."
            )

    async def _refund_credits(self, user_id: int, action: InferenceAction) -> None:
        try:
            await self.users_repository.refund_credits_atomic(user_id, action.credits)
        except Exception:
            pass

    @staticmethod
    async def _raise_for_non_200(response: httpx.Response) -> None:
        if response.status_code != 200:
            detail = (await response.aread()).decode("utf-8", errors="ignore")
            raise HTTPException(status_code=response.status_code, detail=detail)

    @staticmethod
    def _video_suffix(content_type: str) -> str:
        normalized = (content_type or "").lower()
        return ".avi" if "x-msvideo" in normalized or "video/avi" in normalized else ".mp4"

    async def _stream_to_temp_file(self, response: httpx.Response) -> str:
        suffix = self._video_suffix(response.headers.get("content-type"))
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        output_path = temp_file.name
        temp_file.close()

        with open(output_path, "wb") as output_file:
            async for chunk in response.aiter_bytes():
                output_file.write(chunk)

        return output_path

    async def _get_inference_action(self, action: Action) -> InferenceAction:
        return await self.inference_actions_repository.get_inference_action_by_action_id(action)

    async def _get_inference_model_or_500(self, video: Video) -> InferenceModel:
        if not video.dataset.inference_model_id:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="No inference model configured for this video's dataset."
            )
        model_record = await self.inference_models_repository.get_by_id(video.dataset.inference_model_id)
        if model_record is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Inference model record not found for this video's dataset."
            )
        return model_record

    async def _fetch_streamed_video(
        self,
        url: str,
        params: dict[str, str],
        timeout_seconds: float,
    ) -> tuple[str, dict[str, str]]:
        async with httpx.AsyncClient(verify=get_settings().internal_http_verify) as client:
            async with client.stream(
                "GET",
                url,
                params=params,
                timeout=timeout_seconds,
            ) as response:
                await self._raise_for_non_200(response)
                output_path = await self._stream_to_temp_file(response)
                headers = {key.lower(): value for key, value in response.headers.items()}
        return output_path, headers

    @staticmethod
    def _parse_classification_headers(headers: dict[str, str]) -> tuple[str, str, str]:
        predicted_label = headers.get("x-predicted-label")
        confidence_header = headers.get("x-confidence")
        probability_header = headers.get("x-predicted-class-probability")
        if not predicted_label or confidence_header is None or probability_header is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Classification response headers are missing.",
            )
        return predicted_label, confidence_header, probability_header

    @staticmethod
    def _parse_people_tracking_headers(headers: dict[str, str]) -> str:
        tracked_header = headers.get("x-tracked-people-count")
        if tracked_header is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="People tracking response headers are missing.",
            )
        return tracked_header

    async def _persist_classification_history(
        self,
        video: Video,
        user_id: int,
        inference_action: InferenceAction,
        predicted_label: str,
    ) -> None:
        inference_entry = InferenceHistory(
            video_id=video.id,
            user_id=user_id,
            credits_used=inference_action.credits
        )
        inference_classification = InferenceHistoryClassification(
            ground_truth=int(video.is_violent) if video.is_violent is not None else None,
            prediction=int(predicted_label),
            inference_history=inference_entry
        )
        try:
            await self.inference_history_repository.add_inference_history_classification(
                inference_classification
            )
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error while adding an inference history classification entry: {str(e)}"
            ) from e

    async def _persist_people_tracking_history(
        self,
        video: Video,
        user_id: int,
        inference_action: InferenceAction,
        tracked_header: str,
    ) -> None:
        inference_entry = InferenceHistory(
            video_id=video.id,
            user_id=user_id,
            credits_used=inference_action.credits
        )
        inference_classification = InferenceHistoryPeopleTracking(
            people_tracked=int(tracked_header),
            inference_history=inference_entry
        )
        try:
            await self.inference_history_repository.add_inference_history_classification(
                inference_classification
            )
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error while adding an inference history classification entry: {str(e)}"
            ) from e

    async def classify_and_occlusion_video(self, video_id: int, current_user: User) -> InferenceVideoResult:
        overlay_video_path: str | None = None
        should_cleanup = True
        credits_reserved = False
        await self._get_user_or_404(current_user.id)
        inference_action = await self._get_inference_action(Action.CLASSIFICATION)
        video = await self._get_video_or_404(video_id, for_classification=True)
        model_record = await self._get_inference_model_or_500(video)
        await self._reserve_credits(current_user.id, inference_action)
        credits_reserved = True

        try:
            settings = get_settings()
            overlay_video_path, headers = await self._fetch_streamed_video(
                f"{settings.require('classification_service_url')}/classification/classify_video_gradcam_stream",
                {"video_path": video.path, "inference_model_path": model_record.path},
                settings.inference_http_timeout_seconds,
            )
            predicted_label, confidence_header, probability_header = self._parse_classification_headers(headers)

            await self._persist_classification_history(
                video,
                current_user.id,
                inference_action,
                predicted_label,
            )
            credits_reserved = False
            should_cleanup = False
            return InferenceVideoResult(
                video_path=overlay_video_path,
                predicted_label=predicted_label,
                confidence=float(confidence_header),
                predicted_class_probability=float(probability_header),
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Error during classification."
            ) from e
        finally:
            if credits_reserved:
                await self._refund_credits(current_user.id, inference_action)
            if should_cleanup and overlay_video_path and os.path.exists(overlay_video_path):
                os.remove(overlay_video_path)

    async def people_tracking(self, video_id: int, current_user: User) -> tuple[str, int]:
        output_video_path: str | None = None
        should_cleanup = True
        credits_reserved = False
        await self._get_user_or_404(current_user.id)
        inference_action = await self._get_inference_action(Action.PEOPLE_TRACKING)
        video = await self._get_video_or_404(video_id)
        await self._reserve_credits(current_user.id, inference_action)
        credits_reserved = True
        settings = get_settings()
        try:
            output_video_path, headers = await self._fetch_streamed_video(
                f"{settings.require('people_tracking_service_url')}/people_tracking/stream",
                {"video_path": video.path},
                settings.inference_http_timeout_seconds,
            )
            tracked_header = self._parse_people_tracking_headers(headers)

            await self._persist_people_tracking_history(
                video,
                current_user.id,
                inference_action,
                tracked_header,
            )
            credits_reserved = False
            should_cleanup = False
            return output_video_path, int(tracked_header)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to build browser-compatible tracking video.",
            ) from exc
        finally:
            if credits_reserved:
                await self._refund_credits(current_user.id, inference_action)
            if should_cleanup and output_video_path and os.path.exists(output_video_path):
                os.remove(output_video_path)

    async def create_inference_job(
        self,
        video_id: int,
        action_id: int,
        current_user: User,
    ) -> InferenceJobResponseDto:
        if self.inference_jobs_repository is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Inference jobs repository is not configured.",
            )
        try:
            action = Action(action_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported inference action_id: {action_id}",
            ) from exc

        await self._get_user_or_404(current_user.id)
        inference_action = await self._get_inference_action(action)
        is_classification = action == Action.CLASSIFICATION
        video = await self._get_video_or_404(video_id, for_classification=is_classification)
        model_path: str | None = None
        if is_classification:
            model_record = await self._get_inference_model_or_500(video)
            model_path = model_record.path

        await self._reserve_credits(current_user.id, inference_action)
        job = InferenceJob(
            id=uuid.uuid4(),
            user_id=current_user.id,
            video_id=video.id,
            action_id=action,
            credits_reserved=inference_action.credits,
            status=InferenceJobStatus.QUEUED.value,
        )
        try:
            created_job = await self.inference_jobs_repository.create(job)
            routing_key = (
                "inference.classification.requested"
                if is_classification
                else "inference.tracking.requested"
            )
            payload = {
                "job_id": str(created_job.id),
                "user_id": current_user.id,
                "video_id": video.id,
                "video_path": video.path,
                "action_id": int(action.value),
            }
            if model_path is not None:
                payload["inference_model_path"] = model_path
            await publish_inference_job(routing_key, payload)
        except Exception as exc:
            await self._refund_credits(current_user.id, inference_action)
            if job.id is not None:
                try:
                    await self.inference_jobs_repository.mark_failed(job, "Failed to enqueue inference job.")
                except Exception:
                    pass
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to enqueue inference job.",
            ) from exc

        return InferenceJobResponseDto(
            job_id=str(created_job.id),
            video_id=created_job.video_id,
            action_id=int(created_job.action_id.value if isinstance(created_job.action_id, Action) else created_job.action_id),
            status=created_job.status,
        )

    async def get_inference_job(self, job_id: str, current_user: User) -> InferenceJobResponseDto:
        if self.inference_jobs_repository is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Inference jobs repository is not configured.",
            )
        try:
            parsed_id = uuid.UUID(job_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid job ID format.",
            ) from exc

        job = await self.inference_jobs_repository.get_by_id(parsed_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Inference job not found.",
            )
        if job.user_id != current_user.id and not current_user.is_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to access this inference job.",
            )

        result_url: str | None = None
        if job.status == InferenceJobStatus.COMPLETED.value and job.result_video_key:
            result_url = await get_presigned_url(job.result_video_key)

        action_val = int(job.action_id.value if isinstance(job.action_id, Action) else job.action_id)
        return InferenceJobResponseDto(
            job_id=str(job.id),
            video_id=job.video_id,
            action_id=action_val,
            status=job.status,
            result_video_url=result_url,
            predicted_label=job.predicted_label,
            confidence=job.confidence,
            predicted_class_probability=job.predicted_class_probability,
            tracked_people_count=job.tracked_people_count,
            error_message=job.error_message,
        )
