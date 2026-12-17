import aiofiles
import aioboto3

from config import Settings


class R2StorageClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._session = aioboto3.Session()

    async def download_to_file(
        self,
        bucket: str,
        object_key: str,
        target_path: str,
        chunk_size: int = 1024 * 1024,
    ) -> int:
        total_bytes = 0
        async with self._session.client(
            service_name="s3",
            endpoint_url=f"https://{self.settings.account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=self.settings.access_key,
            aws_secret_access_key=self.settings.secret_aws_key,
            region_name="auto",
        ) as s3_client:
            response = await s3_client.get_object(Bucket=bucket, Key=object_key)
            async with aiofiles.open(target_path, "wb") as out:
                while True:
                    chunk = await response["Body"].read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    await out.write(chunk)
        return total_bytes
