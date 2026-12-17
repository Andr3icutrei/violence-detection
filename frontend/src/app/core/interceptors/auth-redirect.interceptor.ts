import { HttpErrorResponse, HttpInterceptorFn } from '@angular/common/http';
import { inject } from '@angular/core';
import { Router } from '@angular/router';
import { catchError, throwError } from 'rxjs';
import { AuthService } from '../../services/auth/auth-service';

const AUTH_EXCLUDE_PATHS: string[] = [
  '/auth/login',
  '/auth/google-login',
  '/users/create',
  '/users/verify_account',
  '/users/resend_verification_email',
  '/users/verify_reset_password_token',
  '/users/request_reset_password',
  '/users/reset_password',
];

const shouldSkipRedirect = (url: string): boolean => AUTH_EXCLUDE_PATHS.some((path) => url.includes(path));

let isRedirectingToLogin = false;

export const authRedirectInterceptor: HttpInterceptorFn = (req, next) => {
  const router = inject(Router);
  const authService = inject(AuthService);

  return next(req).pipe(
    catchError((err: unknown) => {
      if (err instanceof HttpErrorResponse && err.status === 401 && !shouldSkipRedirect(req.url)) {
        authService.clearSessionCache();
        const currentUrl = router.url;
        if (!isRedirectingToLogin && !currentUrl.startsWith('/portal/login')) {
          isRedirectingToLogin = true;
          router
            .navigate(['/portal/login'], { queryParams: { returnUrl: currentUrl } })
            .finally(() => {
              isRedirectingToLogin = false;
            });
        }
      }

      return throwError(() => err);
    }),
  );
};
