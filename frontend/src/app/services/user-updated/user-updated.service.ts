import { Injectable } from '@angular/core';
import { Observable, timer } from 'rxjs';
import { retry, share } from 'rxjs/operators';
import { environment } from '../../../environments/environment';
import { webSocket } from 'rxjs/webSocket';

export interface UserUpdatedPayload {
  type: string;
  data: {
    userId: number;
    updatedAt: string;
  };
}

@Injectable({
  providedIn: 'root',
})
export class UserUpdatedService {
  private readonly WS_ENDPOINT = environment.wsUrl + 'users_ws/user-updated';
  private sharedStream$: Observable<UserUpdatedPayload> | null = null;

  public connect(): Observable<UserUpdatedPayload> {
    if (!this.sharedStream$) {
      this.sharedStream$ = webSocket<UserUpdatedPayload>(this.WS_ENDPOINT).pipe(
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

  public disconnect(): void {}
}
