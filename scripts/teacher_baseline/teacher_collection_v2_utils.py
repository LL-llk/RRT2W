import hashlib

import numpy as np
import torch


def _stable_float32_numpy(value):
    if torch.is_tensor(value):
        array = value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    else:
        array = np.asarray(value, dtype=np.float32)
        array = np.ascontiguousarray(array)
    return array


def stable_tensor_sha256(value):
    array = _stable_float32_numpy(value)
    digest = hashlib.sha256()
    digest.update(str(tuple(array.shape)).encode("utf-8"))
    digest.update(b"|")
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(b"|")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def candidate_set_hash(candidate_actions):
    return stable_tensor_sha256(candidate_actions)


def candidate_action_hashes(candidate_actions):
    array = _stable_float32_numpy(candidate_actions)
    if array.ndim == 0:
        return [stable_tensor_sha256(array)]
    return [stable_tensor_sha256(array[i]) for i in range(array.shape[0])]
