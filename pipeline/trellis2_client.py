"""Spatiala reconstruction through two pipeline-specific RunPod queues and independent S3 delivery."""
from __future__ import annotations
import json
import logging
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from .config import OUTPUT_DIR, Trellis2Settings, safe_name, resolve_queue
from .runpod_queue_client import RunpodQueueClient
from .volume_store import VolumeStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trellis2Result:
    """Output paths for one TRELLIS.2 reconstruction."""

    name: str
    glb_path: Path
    input_path: Path

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "glb": self.glb_path.as_posix(),
            "input": self.input_path.as_posix(),
        }



class Trellis2RemoteReconstructor:
    def __init__(self, settings=None, http_client=None, volume_store=None):
        self.settings = settings or Trellis2Settings()
        self.transport = os.getenv('SPATIALA_TRANSPORT', 'runpod_queue_s3')
        if self.transport not in ('runpod_queue_s3', 'runpod_queue_stream', 'runpod_queue_drive'):
            raise ValueError('Unsupported transport')
        if any(os.getenv(k) for k in ('TRELLIS2_POD_URL', 'TRELLIS2_API_KEY',
                                      'TRELLIS2_1536_POD_URL', 'TRELLIS2_1536_API_KEY')):
            log.warning('Legacy GPU endpoint settings are ignored. Configure the two queue endpoint IDs.')
        self._volume = volume_store
        self._http = http_client

    def _queue(self, pipeline_type=None, texture_size=None, transport=None):
        transport = transport or self.transport
        if transport in ('runpod_queue_stream', 'runpod_queue_drive'):
            if not self.settings.endpoint_id.strip():
                raise ValueError('Streaming requires an explicit experimental --endpoint-id')
            from .stream_client import StreamClient
            return StreamClient(resolve_queue(self.settings, pipeline_type, texture_size), self._http, transport=transport)
        if transport != 'runpod_queue_s3':
            raise ValueError('Unsupported receipt transport')
        if self._volume is None:
            self._volume = VolumeStore(self.settings)
        return RunpodQueueClient(resolve_queue(self.settings, pipeline_type, texture_size), self._volume, self._http)

    def health(self):
        """Control-plane queue health; never a GPU-worker HTTP request."""
        return RunpodQueueClient(resolve_queue(self.settings), None, self._http)._api('GET', 'health')

    def resume(self, receipt_path):
        receipt_path = Path(receipt_path).resolve()
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        queue = self._queue(receipt['params']['pipeline_type'], receipt['params']['texture_size'],
                            receipt.get('transport', 'runpod_queue_s3'))
        info = queue.download(receipt_path, receipt_path.parent / 'mesh.glb')
        params = info['params']
        name = safe_name(f"{info['name']}_{params['pipeline_type']}_{params['texture_size']}")
        return Trellis2Result(name=name, glb_path=receipt_path.parent / 'mesh.glb',
                              input_path=Path(info['input_path']))

    def reconstruct(self, image_path, out_dir):
        source = Path(image_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        receipt = out_dir / 'job-receipt.json'
        if receipt.exists():
            raise FileExistsError(f'Existing submission receipt: {receipt}. Resume it instead of regenerating.')
        input_copy = out_dir / ('input' + source.suffix.lower())
        if input_copy != source:
            shutil.copy2(source, input_copy)
        upload = input_copy
        s = self.settings
        if s.enhance_2d:
            from .image_prep import enhance_image_for_3d
            upload = enhance_image_for_3d(source, out_dir / 'input_enhanced.png',
                                         api_key=s.gemini_api_key, model=s.gemini_model)
        params = {key: getattr(s, key) for key in ('pipeline_type', 'seed', 'decimation_target',
                  'texture_size', 'remesh', 'remesh_band', 'remesh_project',
                  'preprocess_image', 'extension_webp')}
        queue = self._queue()
        queue.submit(upload, params, receipt, safe_name(source.stem), upload)
        log.info('Submission receipt saved: %s', receipt)
        return self.resume(receipt)

    def reconstruct_many(self, image_paths: Iterable[str | Path], output_root=OUTPUT_DIR):
        run_dir = Path(output_root) / datetime.now().strftime('%Y%m%d_%H%M%S')
        return [self.reconstruct(path, run_dir / f'{i:02d}_{safe_name(Path(path).stem)}')
                for i, path in enumerate(image_paths)]
