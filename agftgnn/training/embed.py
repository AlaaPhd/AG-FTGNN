import numpy as np
import torch


@torch.inference_mode()
def embed(model, dataset, rows, args, device, dtype):
    """Extract fixed CLS embeddings for the European similarity graph."""
    model.eval()
    vectors = np.empty((len(rows), args.width), dtype=np.float32)
    for start in range(0, len(rows), args.batch_size):
        block = rows[start:start + args.batch_size]
        features = torch.from_numpy(dataset.features[block]).to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            encoded = model.tabular(features, None)
        vectors[start:start + len(block)] = encoded.float().cpu().numpy()
    return vectors
