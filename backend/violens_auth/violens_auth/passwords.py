from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

BCRYPT_MAX_PASSWORD_BYTES = 72


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password[:BCRYPT_MAX_PASSWORD_BYTES])


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password[:BCRYPT_MAX_PASSWORD_BYTES], hashed_password)


__all__ = ["BCRYPT_MAX_PASSWORD_BYTES", "get_password_hash", "pwd_context", "verify_password"]
