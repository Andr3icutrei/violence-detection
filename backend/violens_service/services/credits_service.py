import os

from dotenv import load_dotenv
from fastapi import HTTPException

from core.config import get_settings


class CreditsService:
    async def get_credits_cronjob_update(self) -> int:
        load_dotenv(override=True)
        raw_value = os.getenv("DEFAULT_CREDITS")
        if raw_value is None:
            raise HTTPException(
                status_code=500,
                detail="Error loading DEFAULT_CREDITS from environment variables."
            )
        try:
            return int(raw_value)
        except ValueError as e:
            raise HTTPException(
                status_code=500,
                detail="DEFAULT_CREDITS must be a valid integer."
            ) from e

    async def patch_credits_cronjob_update(self, new_credits: int) -> None:
        if new_credits < 0:
            raise HTTPException(status_code=400, detail="DEFAULT_CREDITS must be non-negative.")
        try:
            load_dotenv()
            with open(".env", "r", encoding="utf-8") as file:
                lines = file.readlines()
            updated = False
            with open(".env", "w", encoding="utf-8") as file:
                for line in lines:
                    if line.startswith("DEFAULT_CREDITS="):
                        file.write(f"DEFAULT_CREDITS={new_credits}\n")
                        updated = True
                    else:
                        file.write(line)
                if not updated:
                    file.write(f"\nDEFAULT_CREDITS={new_credits}\n")
            os.environ["DEFAULT_CREDITS"] = str(new_credits)
            get_settings.cache_clear()
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail="Error updating DEFAULT_CREDITS in environment variables."
            ) from e