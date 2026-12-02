import cudaq
import numpy as np

def get_identity(n_qubits):
    In = cudaq.spin.i(0)
    for q in range(1, n_qubits):
        In = In * cudaq.spin.i(q)
    return 1.0 * cudaq.SpinOperator(In)