"""Validate the allocated GPU backend before starting the paper-scale run."""
import math
import cudaq
import torch

if not torch.cuda.is_available():
    raise RuntimeError('GPU required: refusing a CPU fallback')
print('Torch GPU:', torch.cuda.get_device_name(0), flush=True)
cudaq.set_target('nvidia', option='fp64')

@cudaq.kernel
def rotation_check(theta: float):
    q = cudaq.qvector(1)
    exp_pauli(theta, q, 'X')

for op, expected in [(cudaq.spin.y(0), math.sin(.2)), (cudaq.spin.z(0), math.cos(.2))]:
    actual = cudaq.observe(rotation_check, op, .1).expectation()
    if abs(actual-expected)>1e-10:
        raise RuntimeError(f'CUDA-Q GPU rotation check failed: {actual} vs {expected}')
print('PASS: nvidia/fp64 GPU rotation convention and expectations', flush=True)
