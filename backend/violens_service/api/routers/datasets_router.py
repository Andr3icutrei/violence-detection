from typing import List

from fastapi import APIRouter, Depends
from starlette import status

from api.dependencies import get_datasets_service
from models.dataset_status import DatasetStatus
from schemas.datasets_schema import DatasetResponseDto, CreateDatasetRequestDto, DatasetToReviewResponseDto, \
    DatasetWithVideosResponseDto, ReviewDatasetRequestDto, EditDatasetRequestDto, DatasetsStatsResponseDto, \
    ValidateModelRequestDto, ValidateModelResponseDto, PresignedUploadRequestDto, PresignedUploadResponseDto, \
    FinalizeDatasetUploadRequestDto, FinalizeDatasetUploadResponseDto
from services.auth_service import get_current_admin_user, get_current_user

router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"],
)

@router.get("/get_accepted_datasets", response_model=List[DatasetResponseDto], status_code=status.HTTP_200_OK)
async def get_accepted_datasets(
    current_user = Depends(get_current_user),
    datasets_service = Depends(get_datasets_service)
):
    return await datasets_service.get_accepted_datasets()

@router.post("/create_unofficial_dataset", status_code=status.HTTP_200_OK)
async def create_unofficial_dataset(
    create_dataset_dto: CreateDatasetRequestDto = Depends(CreateDatasetRequestDto.as_form),
    current_user = Depends(get_current_user),
    datasets_service = Depends(get_datasets_service)
):
    await datasets_service.create_unofficial_dataset(create_dataset_dto, current_user.id)


@router.post("/upload-urls", response_model=PresignedUploadResponseDto, status_code=status.HTTP_200_OK)
async def create_dataset_upload_urls(
    request: PresignedUploadRequestDto,
    current_user = Depends(get_current_user),
    datasets_service = Depends(get_datasets_service),
) -> PresignedUploadResponseDto:
    return await datasets_service.create_presigned_upload_urls(request, current_user.id)


@router.post("/finalize", response_model=FinalizeDatasetUploadResponseDto, status_code=status.HTTP_202_ACCEPTED)
async def finalize_dataset_upload(
    request: FinalizeDatasetUploadRequestDto,
    current_user = Depends(get_current_user),
    datasets_service = Depends(get_datasets_service),
) -> FinalizeDatasetUploadResponseDto:
    return await datasets_service.finalize_direct_dataset_upload(request, current_user.id)

@router.get("/get_datasets", response_model=List[DatasetToReviewResponseDto], status_code=status.HTTP_200_OK)
async def get_datasets(
    search_term: str | None = None,
    page: int = 1,
    page_size: int = 10,
    dataset_status: DatasetStatus | None = None,
    is_official: bool | None = None,
    current_user = Depends(get_current_user),
    datasets_service = Depends(get_datasets_service)
):
    return await datasets_service.get_datasets(search_term, page, page_size, dataset_status, is_official)

@router.get("/get_dataset_videos/{dataset_id}", response_model=DatasetWithVideosResponseDto, status_code=status.HTTP_200_OK)
async def get_dataset_videos(
    dataset_id: int,
    current_admin_user = Depends(get_current_admin_user),
    datasets_service = Depends(get_datasets_service)
):
    return await datasets_service.get_dataset_videos(dataset_id)

@router.patch("/review_dataset/{dataset_id}", response_model=DatasetResponseDto, status_code=status.HTTP_200_OK)
async def review_dataset(
    dataset_id: int,
    request: ReviewDatasetRequestDto,
    current_admin_user = Depends(get_current_admin_user),
    datasets_service = Depends(get_datasets_service)
):
    result = await datasets_service.review_dataset(dataset_id, request.is_approved, request.videos, request.review_comment, request.excluded_video_ids)
    return result

@router.delete("/delete_dataset/{dataset_id}", status_code=status.HTTP_200_OK)
async def delete_dataset(
    dataset_id: int,
    current_admin_user = Depends(get_current_admin_user),
    datasets_service = Depends(get_datasets_service)
):
    await datasets_service.delete_dataset(dataset_id)

@router.patch("/edit_dataset/{dataset_id}", response_model=DatasetResponseDto, status_code=status.HTTP_200_OK)
async def edit_dataset(
    dataset_id: int,
    request: EditDatasetRequestDto,
    current_admin_user=Depends(get_current_admin_user),
    datasets_service = Depends(get_datasets_service)
):
    result = await datasets_service.edit_dataset(dataset_id, request.videos, request.excluded_video_ids)
    return result

@router.post("/validate_dataset_model/{dataset_id}", response_model=ValidateModelResponseDto, status_code=status.HTTP_200_OK)
async def validate_dataset_model(
    dataset_id: int,
    request: ValidateModelRequestDto,
    current_admin_user=Depends(get_current_admin_user),
    datasets_service = Depends(get_datasets_service)
):
    result = await datasets_service.validate_dataset_model(dataset_id, request.videos, request.excluded_video_ids)
    return result

@router.get("/get_datasets_stats", response_model=DatasetsStatsResponseDto, status_code=status.HTTP_200_OK)
async def get_datasets_stats(
    datasets_service = Depends(get_datasets_service),
    current_admin_user = Depends(get_current_admin_user)
):
    return await datasets_service.get_datasets_stats()
