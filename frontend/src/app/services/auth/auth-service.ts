import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { environment } from '../../../environments/environment';
import { Observable, throwError } from 'rxjs';
import { catchError, shareReplay, tap } from 'rxjs/operators';
import { UserResponseDto } from '../../core/api/models/user-response-dto';
import { SocialAuthService } from '@abacritt/angularx-social-login';

@Injectable({
  providedIn: 'root',
})
export class AuthService {
  private meRequest$: Observable<UserResponseDto> | null = null;

  constructor(private http: HttpClient, private socialAuthService: SocialAuthService) {}

  public clearSessionCache(): void {
    this.meRequest$ = null;
  }

  public login(email: string, password: string): Observable<UserResponseDto> {
    if (!email || !password) {
      throw new Error('Email and password are required for registration.');
    }
    const body = {
      email: email,
      password: password,
    };
    return this.http.post<UserResponseDto>(environment.apiUrl + 'auth/login', body, { withCredentials: true }).pipe(
      tap(() => this.clearSessionCache()),
    );
  }

  public loginWithGoogle(tokenId: string): Observable<UserResponseDto> {
    const body = { tokenId };
    return this.http.post<UserResponseDto>(environment.apiUrl + 'auth/google-login', body, { withCredentials: true }).pipe(
      tap(() => this.clearSessionCache()),
    );
  }

  public logout(): Observable<void> {
    return this.http.post<void>(environment.apiUrl + 'auth/logout', null, { withCredentials: true }).pipe(
      tap({
        next: () => {
          this.clearSessionCache();
          this.socialAuthService.signOut().catch(() => {});
        },
        error: () => {
          this.clearSessionCache();
          this.socialAuthService.signOut().catch(() => {});
        },
      }),
    );
  }

  public me(forceRefresh = false): Observable<UserResponseDto> {
    if (forceRefresh || !this.meRequest$) {
      this.meRequest$ = this.http
        .get<UserResponseDto>(environment.apiUrl + 'auth/me', { withCredentials: true })
        .pipe(
          shareReplay({ bufferSize: 1, refCount: false }),
          catchError((err) => {
            this.clearSessionCache();
            return throwError(() => err);
          }),
        );
    }
    return this.meRequest$;
  }
}
