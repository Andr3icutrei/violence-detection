import { Injectable } from '@angular/core';
import { webSocket } from 'rxjs/webSocket';
import { Observable, Subject, timer } from 'rxjs';
import { retry, share } from 'rxjs/operators';
import { environment } from '../../../environments/environment';

export interface DatasetUpdatedPayload {
  type: string;
  data: {
    datasetId: number;
    updatedAt: string;
  };
}

@Injectable({
  providedIn: 'root',
})
export class DatasetUpdatedService {
  private readonly WS_ENDPOINT = environment.wsUrl + 'datasets_ws/dataset_updated';
  private readonly localUpdates$ = new Subject<void>();
  private sharedStream$: Observable<DatasetUpdatedPayload> | null = null;

  public connect(): Observable<DatasetUpdatedPayload> {
    if (!this.sharedStream$) {
      this.sharedStream$ = webSocket<DatasetUpdatedPayload>(this.WS_ENDPOINT).pipe(
        retry({
          delay: (_error, retryCount) => timer(Math.min(1000 * 2 ** (retryCount - 1), 30000)),
        }),
        share({
          resetOnRefCountZero: () => timer(5000),
        }),
      );
    }
    return this.sharedStream$;
  }

  public updates(): Observable<void> {
    return this.localUpdates$.asObservable();
  }

  public emitUpdate(): void {
    this.localUpdates$.next();
  }

  /**
   * Kept as a no-op for backward compatibility; connection lifecycle is managed
   * automatically via RxJS reference counting so child modals cannot tear down
   * a parent component's active subscription.
   */
  public disconnect(): void {}
}
