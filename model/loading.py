"""Shared single-device weight placement for video QA backends."""
import torch


def load_pretrained(model_class, model_path, *, device=None, dtype='auto', **kwargs):
    """Load all weights on one device using config dtype by default (float32 on CPU)."""
    device = torch.device(device or 'cuda:0')
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda:0')
    if dtype is None:
        dtype = 'auto'
    if dtype == 'auto' and device.type == 'cpu':
        dtype = torch.float32
    return model_class.from_pretrained(
        model_path, device_map=str(device), low_cpu_mem_usage=True, dtype=dtype, **kwargs)
