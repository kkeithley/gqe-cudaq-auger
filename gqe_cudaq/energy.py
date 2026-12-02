from abc import ABC, abstractmethod
from mpi4py import MPI
import torch, cudaq
import cudaq_solvers as solvers
from gqe_cudaq.utils.cudaq_util import get_identity

class EnergyEstimator(ABC):
    @abstractmethod
    def estimate(self, state):
        """Estimate and return a scalar reward."""
        
    @abstractmethod
    def get_vocab_size(self):
        """Return the vocabulary size (number of operators in the pool)."""


class CUDAQXEnergyEstimator(EnergyEstimator):
    def __init__(self, molecule, params, mpi, numQPUs):
        self.hamiltonian = cudaq.SpinOperator(molecule.make_hamiltonian().qubit_operator)
        self.n_qubits = molecule.n_orbitals * 2
        self.n_electrons = molecule.n_electrons
        operators = self.build_operator_pool(molecule)
        pool = []
        pool.append(get_identity(self.n_qubits))  # Add identity operator
        for o in operators:
            for p in params:
                pool.append(p * o)
        self.pool = pool
        self.mpi = mpi
        self.numQPUs = numQPUs
    
    
    def build_operator_pool(self, molecule, threshold=1e-6):
        nqubit = molecule.n_orbitals * 2
        u = molecule.make_uccsd_ansatz(initial_amplitudes="mp2", threshold=threshold, trotter_steps=1, include_reference_ansatz=False)
        p_strings = set()
        for g in u.gates:
            for p in g.generator.paulistrings:
                p_array = ["I"] * nqubit
                for k, v in p.items():
                    p_array[k] = v
                p_string = "".join(p_array)
                p_strings.add(p_string)
        paulis = []
        for p_string in sorted(p_strings):
            term_op = None
            for q, p in enumerate(p_string):
                if p == 'X':
                    piece = cudaq.spin.x(q)
                elif p == 'Y':
                    piece = cudaq.spin.y(q)
                elif p == 'Z':
                    piece = cudaq.spin.z(q)
                else:
                    continue
                term_op = piece if term_op is None else (term_op * piece)
            paulis.append(cudaq.SpinOperator(term_op))
        print(f"Number of uccsd_pauli operators: {len(paulis)}")
        return paulis
    
        
    def get_vocab_size(self):
        return len(self.pool)
                
    @torch.no_grad()
    def estimate(self, state):
        """Compute cost for given operator sequences.
        
        Supports distributed computation using MPI if available.
        
        Args:
            idx_output: Indices of selected operators
            pool: Pool of quantum operators
            **kwargs: Additional arguments passed to cost function
            
        Returns:
            torch.Tensor: Computed costs for each sequence
            
        Raises:
            RuntimeError: If cost function returns invalid type
        """
        res = []
        idx_output = state["idx"]
        pool = self.pool
        if cudaq.mpi.is_initialized():
            rank = cudaq.mpi.rank()
            numRanks = cudaq.mpi.num_ranks()
            total_elements = len(idx_output)
            elements_per_rank = total_elements // numRanks
            remainder = total_elements % numRanks
            start = rank * elements_per_rank + min(rank, remainder)
            end = start + elements_per_rank + (1 if rank < remainder else 0)
            # This MPI rank owns rows[start:end]
            res = [
                self.cost([pool[j]
                            for j in row], qpu_id=i % self.numQPUs)
                for i, row in enumerate(idx_output[start:end])
            ]
        else:
            res = [
                self.cost([pool[j]
                            for j in row], qpu_id=i % self.numQPUs)
                for i, row in enumerate(idx_output)
            ]



        if isinstance(res[0], tuple) and len(res[0]) == 2:
            res = [
                getScalarFromHandleFunctor(handle)
                for (handle, getScalarFromHandleFunctor) in res
            ]

        if not isinstance(res[0], float):
            raise RuntimeError(
                'Invalid return type detected from user cost function.')

        # Need to perform MPI all gather here
        if cudaq.mpi.is_initialized():
            res = MPI.COMM_WORLD.allgather(res)
            res = [x for xs in res for x in xs]

        return torch.tensor(res, dtype=torch.float)
    

    def term_coefficients(self, op: cudaq.SpinOperator) -> list[complex]:
        return [term.evaluate_coefficient() for term in op]


    def term_words(self, op: cudaq.SpinOperator):
        return [term.get_pauli_word(self.n_qubits) for term in op]
    
    def cost(self, sampled_ops, **kwargs):
        full_coeffs = []
        full_words = []

        for op in sampled_ops:
            full_coeffs += [c.real for c in self.term_coefficients(op)]
            full_words += self.term_words(op)
        
        if self.mpi:
            handle = cudaq.observe_async(self.kernel,
                                        self.hamiltonian,
                                        self.n_qubits,
                                        self.n_electrons,
                                        full_coeffs,
                                        full_words,
                                        qpu_id=kwargs['qpu_id'])
            return handle, lambda res: res.get().expectation()
        else:
            return cudaq.observe(self.kernel, self.hamiltonian, self.n_qubits, self.n_electrons,
                                full_coeffs, full_words).expectation()

    
    # Kernel that applies the selected operators
    @cudaq.kernel
    def kernel(n_qubits: int, n_electrons: int, coeffs: list[float], words: list[cudaq.pauli_word]):
        q = cudaq.qvector(n_qubits)

        for i in range(n_electrons):
            x(q[i])

        for i in range(len(coeffs)):
            exp_pauli(coeffs[i], q, words[i])
