import { Injectable } from '@angular/core';
import { HttpClient, HttpParams, HttpResponse } from '@angular/common/http';
import { Observable, throwError, timer } from 'rxjs';
import { filter, switchMap, take } from 'rxjs/operators';
import { VideoResponseDto } from '../../core/api/models/video-response-dto';
import { environment } from '../../../environments/environment';
import { DatasetStatus } from '../../core/api/models/dataset-status';

export interface InferenceJobResponse {
  job_id: string;
  video_id: number | null;
  action_id: number;
  status: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED';
  result_video_url?: string | null;
  predicted_label?: string | null;
  confidence?: number | null;
  predicted_class_probability?: number | null;
  tracked_people_count?: number | null;
  error_message?: string | null;
}

@Injectable({
  providedIn: 'root',
})
export class VideosService {
  constructor(private httpClient: HttpClient) {}

  public getVideosPaged(
    asc: boolean,
    page: number,
    page_size: number,
    search_term?: string,
    dataset_id?: number,
    dataset_status?: DatasetStatus
  ): Observable<VideoResponseDto[]> {
    let params = new HttpParams().set('page', page).set('page_size', page_size).set('asc', asc);
    if (search_term) {
      params = params.set('search_term', search_term);
    }
    if (dataset_id && dataset_id !== 0) {
      params = params.set('dataset_id', dataset_id);
    }
    if (dataset_status) {
      params = params.set('dataset_status', dataset_status);
    }
    return this.httpClient.get<VideoResponseDto[]>(`${environment.apiUrl}videos/get_videos_paged`, {
      params: params,
      withCredentials: true,
    });
  }

  public existsVideo(uid: string): Observable<boolean> {
    return this.httpClient.get<boolean>(`${environment.apiUrl}videos/exists_video/${uid}`, {
      withCredentials: true,
    });
  }

  public createInferenceJob(videoId: number, actionId: number): Observable<InferenceJobResponse> {
    return this.httpClient.post<InferenceJobResponse>(
      `${environment.apiUrl}videos/inference/jobs`,
      { videoId, actionId },
      { withCredentials: true },
    );
  }

  public getInferenceJob(jobId: string): Observable<InferenceJobResponse> {
    return this.httpClient.get<InferenceJobResponse>(
      `${environment.apiUrl}videos/inference/jobs/${jobId}`,
      { withCredentials: true },
    );
  }

  public runInferenceJobAndPoll(
    videoId: number,
    actionId: number,
    pollIntervalMs = 2000,
  ): Observable<InferenceJobResponse> {
    return this.createInferenceJob(videoId, actionId).pipe(
      switchMap((created) =>
        timer(0, pollIntervalMs).pipe(
          switchMap(() => this.getInferenceJob(created.job_id)),
          filter((job) => job.status === 'COMPLETED' || job.status === 'FAILED'),
          take(1),
        ),
      ),
    );
  }

  public inferenceVideo(videoId: number, selectedActionId: number): Observable<HttpResponse<Blob>> {
    const responseOptions = {
      withCredentials: true,
      observe: 'response' as const,
      responseType: 'blob' as const,
    };

    if (selectedActionId === 10) {
      return this.httpClient.post(
        `${environment.apiUrl}videos/classify_video_gradcam/${videoId}`,
        null,
        responseOptions,
      );
    } else if (selectedActionId === 20) {
      return this.httpClient.post(
        `${environment.apiUrl}videos/people_tracking/${videoId}`,
        null,
        responseOptions,
      );
    }

    return throwError(() =>
      new Error(`Unsupported inference action id received: ${selectedActionId}`),
    );
  }
}
