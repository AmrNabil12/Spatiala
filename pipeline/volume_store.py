"""Profile-aware S3 staging and verified atomic downloads; never connects to a GPU worker."""
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

from .job_protocol import validate_glb


class VolumeStore:
    def __init__(self, settings, client=None):
        self.bucket = settings.s3_bucket
        endpoint = urlsplit(settings.s3_endpoint)
        if endpoint.scheme != 'https' or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError('Configure a trusted HTTPS S3 endpoint locally')
        if not self.bucket or '/' in self.bucket:
            raise ValueError('Invalid configured S3 bucket')
        if client is None:
            import boto3
            from botocore.config import Config
            session = boto3.Session(profile_name=settings.s3_profile or None)
            client = session.client('s3', region_name=settings.s3_region,
                endpoint_url=settings.s3_endpoint,
                config=Config(signature_version='s3v4', s3={'addressing_style': 'path'},
                    connect_timeout=15, read_timeout=60,
                    retries={'mode': 'standard', 'total_max_attempts': 5},
                    request_checksum_calculation='when_required', response_checksum_validation='when_required'))
        self.client = client

    def upload(self, key, path):
        # Inputs are bounded to 32 MiB; one PUT avoids provider-specific multipart behavior.
        path = Path(path)
        if path.stat().st_size > 32 * 1024**2:
            raise ValueError('Staged input exceeds 32 MiB')
        with path.open('rb') as stream:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=stream)

    def json(self, key):
        from botocore.exceptions import ClientError
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            # RunPod may use either the standard NoSuchKey or generic HTTP 404 code.
            if error.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 404:
                return None
            raise
        with response['Body'] as body:
            data = body.read(65537)
        if len(data) > 65536:
            raise ValueError('Oversized artifact metadata')
        result = json.loads(data)
        if not isinstance(result, dict):
            raise ValueError('Expected an artifact metadata object')
        return result

    def download(self, artifact, destination):
        from botocore.exceptions import BotoCoreError, ClientError
        destination = Path(destination)
        partial = destination.with_name('.' + destination.name + '.' + uuid.uuid4().hex + '.part')
        for attempt in range(3):
            try:
                response = self.client.get_object(Bucket=self.bucket, Key=artifact['key'])
                digest, size = hashlib.sha256(), 0
                with response['Body'] as body, partial.open('wb') as stream:
                    for block in iter(lambda: body.read(1024 * 1024), b''):
                        size += len(block)
                        if size > artifact['bytes']:
                            raise ValueError('GLB exceeds manifest size')
                        digest.update(block)
                        stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
                if size != artifact['bytes'] or digest.hexdigest() != artifact['sha256']:
                    raise ValueError('GLB size/checksum mismatch; generation will not be resubmitted')
                validate_glb(partial)
                os.replace(partial, destination)
                return destination
            except ClientError as error:
                status = error.response.get('ResponseMetadata', {}).get('HTTPStatusCode', 0)
                if attempt == 2 or status in {401, 403} or (status < 500 and status not in {404, 429}):
                    raise
            except (BotoCoreError, OSError, ValueError):
                if attempt == 2:
                    raise
            finally:
                partial.unlink(missing_ok=True)
            time.sleep(2 ** attempt)
