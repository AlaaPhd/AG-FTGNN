import torch


def amp_dtype(device, mode):
    if mode == "off" or device.type != "cuda":
        return None
    if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16
