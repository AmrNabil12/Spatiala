import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import math
from .utils import manual_cast


# PyTorch 2.7's vectorized CUDA LayerNorm multiplies blockIdx.x by row
# width in 32 bits. Keep each launch below the signed 32-bit element limit.
_LAYER_NORM_MAX_ELEMENTS = (1 << 31) - 1


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    """Run the same per-row normalization without overflowing CUDA offsets."""
    if x.numel() <= _LAYER_NORM_MAX_ELEMENTS:
        return F.layer_norm(x, normalized_shape, weight, bias, eps)
    width = math.prod(normalized_shape)
    rows = x.reshape(-1, *normalized_shape)
    batch_rows = max(1, _LAYER_NORM_MAX_ELEMENTS // width)
    logging.getLogger(__name__).info(
        'LayerNorm: rows=%d width=%d batches=%d (32-bit CUDA index protection)',
        len(rows), width, math.ceil(len(rows) / batch_rows))
    output = None
    for start in range(0, len(rows), batch_rows):
        end = start + batch_rows
        normalized = F.layer_norm(rows[start:end], normalized_shape, weight, bias, eps)
        if output is None:
            output = normalized.new_empty(rows.shape)
        output[start:end] = normalized
        del normalized
    return output.reshape(x.shape)


class LayerNorm32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = manual_cast(x, torch.float32)
        o = layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return manual_cast(o, x_dtype)
    

class GroupNorm32(nn.GroupNorm):
    """
    A GroupNorm layer that converts to float32 before the forward pass.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype = x.dtype
        x = manual_cast(x, torch.float32)
        o = super().forward(x)
        return manual_cast(o, x_dtype)
    
    
class ChannelLayerNorm32(LayerNorm32):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        DIM = x.dim()
        x = x.permute(0, *range(2, DIM), 1).contiguous()
        x = super().forward(x)
        x = x.permute(0, DIM-1, *range(1, DIM-1)).contiguous()
        return x
