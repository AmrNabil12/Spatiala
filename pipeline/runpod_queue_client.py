"""Queue control plane plus durable S3 receipts. Ambiguous submissions are never retried."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
import uuid

import httpx

from .job_protocol import SCHEMA_VERSION, fingerprint, identifier, sha256_file, validate_manifest

log = logging.getLogger(__name__)


def save_receipt(path, payload):
    path = Path(path)
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class RunpodQueueClient:
    def __init__(self, settings, volume, http_client=None):
        self.settings, self.volume = settings, volume
        self.http = http_client

    def _validate_config(self):
        s = self.settings
        if not re.fullmatch(r'[a-zA-Z0-9_-]{8,64}', s.endpoint_id) or not s.api_key:
            endpoint_var = ('SPATIALA_RUNPOD_1536_ENDPOINT_ID' if s.pipeline_type == '1536_cascade'
                            else 'SPATIALA_RUNPOD_ENDPOINT_ID')
            raise ValueError(f'Configure {endpoint_var} and a queue API key (RUNPOD_API_KEY or route-specific key)')

    def _api(self, method, route, **kwargs):
        self._validate_config()
        s = self.settings
        address = f'https://api.runpod.ai/v2/{s.endpoint_id}/{route}'
        headers = {'Authorization': 'Bearer ' + s.api_key}
        if self.http is not None:
            response = self.http.request(method, address, headers=headers, **kwargs)
        else:
            with httpx.Client(timeout=60, follow_redirects=False) as client:
                response = client.request(method, address, headers=headers, **kwargs)
        # Do not include response bodies, which might echo secrets, in error messages.
        response.raise_for_status()
        return response.json()

    def execution_timeout_ms(self):
        # The worker endpoint's execution timeout must also allow this value.
        # Keep standard jobs at their existing limit unless explicitly configured.
        key = ('SPATIALA_RUNPOD_1536_EXECUTION_TIMEOUT_SECONDS'
               if self.settings.pipeline_type == '1536_cascade'
               else 'SPATIALA_RUNPOD_EXECUTION_TIMEOUT_SECONDS')
        value = os.getenv(key, '1800')
        try:
            seconds = int(value)
        except ValueError as error:
            raise ValueError(f'{key} must be an integer from 60 to 3600 seconds') from error
        if not 60 <= seconds <= 3600:
            raise ValueError(f'{key} must be an integer from 60 to 3600 seconds')
        return seconds * 1000

    def submit(self, image, params, receipt_path, name, input_path, *, cavity=None):
        self._validate_config()
        execution_timeout = self.execution_timeout_ms()
        job_id = uuid.uuid4().hex
        sha = sha256_file(image)
        fp = fingerprint(sha, params)
        receipt = {'schema_version': SCHEMA_VERSION, 'client_job_id': job_id,
                   'input_sha256': sha, 'params': params, 'request_fingerprint': fp,
                   'name': name, 'input_path': str(input_path), 'state': 'STAGED',
                   'endpoint_id': self.settings.endpoint_id,
                   'execution_timeout_ms': execution_timeout}
        if cavity is not None:
            receipt['cavity_config_sha256'] = cavity.digest()
        # Persist identity before staging/submission so Ctrl-C never loses it.
        save_receipt(receipt_path, receipt)
        self.volume.upload(f'queue-jobs/{job_id}/input.png', image)
        receipt['state'] = 'SUBMISSION_UNKNOWN'
        save_receipt(receipt_path, receipt)
        try:
            result = self._api('POST', 'run', json={'input': {
                'schema_version': SCHEMA_VERSION, 'client_job_id': job_id,
                'input_sha256': sha, 'params': params,
                **({'cavity': cavity.model_dump()} if cavity is not None else {})},
                'policy': {'executionTimeout': execution_timeout, 'ttl': 86400000}})
            queue_id = result['id']
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', queue_id):
                raise ValueError('Invalid queue ID')
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise RuntimeError(f'Submission outcome uncertain; keep {receipt_path} and reconcile. '
                               'Do not automatically submit another generation.') from error
        receipt.update(queue_id=queue_id, state=result.get('status', 'IN_QUEUE'))
        save_receipt(receipt_path, receipt)
        return receipt

    def completion(self, receipt):
        job_id = identifier(receipt['client_job_id'])
        if receipt.get('schema_version') != SCHEMA_VERSION:
            raise ValueError('Unsupported receipt schema')
        fp = fingerprint(receipt['input_sha256'], receipt['params'])
        if fp != receipt['request_fingerprint']:
            raise ValueError('Receipt fingerprint mismatch')
        result = self.volume.json(f'queue-jobs/{job_id}/manifest.json')
        if result is not None and result.get('cavity_config_sha256') != receipt.get('cavity_config_sha256'):
            raise ValueError('Diagnostic configuration mismatch')
        return None if result is None else validate_manifest(result, job_id, fp)

    def wait(self, receipt):
        deadline = time.monotonic() + self.settings.timeout_seconds
        last_state = None
        terminal_since = None
        while True:
            result = self.completion(receipt)
            if result is not None:
                return result
            if not receipt.get('queue_id'):
                raise RuntimeError('Submission is uncertain or not accepted. No completed manifest; '
                                   'reconcile the queue before an explicit resubmission.')
            if receipt['endpoint_id'] != self.settings.endpoint_id:
                raise ValueError('Receipt endpoint differs from configured endpoint; no fallback routing')
            queue_id = receipt['queue_id']
            if not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', queue_id):
                raise ValueError('Invalid receipt queue ID')
            try:
                status = self._api('GET', 'status/' + queue_id).get('status')
            except httpx.HTTPStatusError as error:
                if error.response.status_code in {401, 403}:
                    raise
                if error.response.status_code != 404 and error.response.status_code < 500:
                    raise
                status = 'UNKNOWN' if error.response.status_code == 404 else 'UNREACHABLE'
            except httpx.TransportError:
                status = 'UNREACHABLE'
            progress = self.volume.json(f"queue-jobs/{receipt['client_job_id']}/status.json")
            if progress is not None and progress.get('request_fingerprint') != receipt['request_fingerprint']:
                raise ValueError('Progress fingerprint mismatch')
            state = (status, (progress or {}).get('stage'))
            if state != last_state:
                log.info('Job %s: %s (%s)', receipt['client_job_id'], *state)
                last_state = state
            if status in {'FAILED', 'CANCELLED', 'TIMED_OUT', 'COMPLETED', 'UNKNOWN'}:
                terminal_since = terminal_since or time.monotonic()
                if time.monotonic() - terminal_since > min(60, self.settings.timeout_seconds):
                    raise RuntimeError(f'Queue job is {status} without a valid durable completion. '
                                       'Keep the receipt; do not regenerate to retry a download.')
            else:
                terminal_since = None
            if time.monotonic() >= deadline:
                raise TimeoutError('Queue wait timed out; the job was not cancelled. Resume using the receipt.')
            time.sleep(max(.05, min(self.settings.poll_interval, 30)))

    def download(self, receipt_path, destination):
        receipt = json.loads(Path(receipt_path).read_text(encoding='utf-8'))
        # This check permits S3-only resume without any queue API key or endpoint request.
        result = self.completion(receipt) or self.wait(receipt)
        self.volume.download(result['artifact'], destination)
        receipt['state'] = 'LOCAL_VERIFIED'
        save_receipt(receipt_path, receipt)
        return receipt
