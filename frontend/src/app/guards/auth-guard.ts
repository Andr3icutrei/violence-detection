import { CanActivateFn, Router } from '@angular/router';
import { inject } from '@angular/core';
import { AuthService } from '../services/auth/auth-service';
import { UserResponseDto } from '../core/api/models/user-response-dto';
import { catchError, map } from 'rxjs/operators';
import { of } from 'rxjs';

export const authGuard: CanActivateFn = (route, state) => {
  const authService = inject(AuthService);
  const router = inject(Router);

  return authService.me().pipe(
    map((data: UserResponseDto) => {
      const adminRole: boolean = !!data.is_admin;
      if (route.data['role'] === 'admin' && !adminRole) {
        return router.createUrlTree(['/dashboard'], { queryParams: { returnUrl: state.url } });
      }
      return true;
    }),
    catchError(() => {
      authService.clearSessionCache();
      return of(router.createUrlTree(['/portal/login'], { queryParams: { returnUrl: state.url } }));
    }),
  );
};
