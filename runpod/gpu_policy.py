"""One explicitly approved 48 GB-class device for all routes; no tier fallback."""
import os

DEVICE_BUDGET_BYTES = 45_000_000_000
APPROVED_NAMES = {'NVIDIA L40', 'NVIDIA RTX 6000 Ada Generation'}


def validate_device(name, total_bytes, count=1, approved_name=None):
    approved = {approved_name} if approved_name is not None else APPROVED_NAMES
    if not approved <= APPROVED_NAMES:
        raise ValueError('Only L40 and RTX 6000 Ada are approved')
    if count != 1 or name not in approved or not 44 * 1024**3 <= total_bytes <= 49 * 1024**3:
        raise ValueError(f'All pipelines require one approved 48 GB GPU (L40 or RTX 6000 Ada); '
                         f'found {name}, {total_bytes} bytes, count={count}')
    return {'name': name, 'total_bytes': total_bytes, 'budget_bytes': DEVICE_BUDGET_BYTES}


def validate_cuda(torch):
    if not torch.cuda.is_available():
        raise ValueError('CUDA is required on the queue worker')
    properties = torch.cuda.get_device_properties(0)
    return validate_device(properties.name, properties.total_memory, torch.cuda.device_count())
