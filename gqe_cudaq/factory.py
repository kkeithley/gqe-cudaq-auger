import cudaq
import cudaq_solvers as solvers
from hydra.utils import instantiate
from gqe_cudaq.loss import CombinedLoss, ExpLogitMatchingLoss, GRPOLoss, GSPOLoss, CPOLoss
from gqe_cudaq.data.dummy import DummyDataset
from gqe_cudaq.energy import CUDAQXEnergyEstimator
from omegaconf.dictconfig import DictConfig
import tequila as tq

class Factory:
    def __init__(self):
        self.molecule = None
        self.estimator = None
        
    def create_model(self, cfg):
        vocab_size = self.create_energy_estimator(cfg).get_vocab_size()
        print(f"Vocab size: {vocab_size}")
        cfg.vocab_size = vocab_size
        return instantiate(cfg.model, vocab_size=vocab_size)

    def create_temperature_scheduler(self, cfg):
        return instantiate(cfg.trainer.temperature_scheduler)
    
    def create_dataset(self, cfg):
        return DummyDataset(total=cfg.trainer.num_samples)
    
    def create_molecule(self, cfg):
        if self.molecule is not None:
            return self.molecule
        molecule = instantiate(cfg.molecule)

        # get acrive orbital inddices
        cudaq.set_target("nvidia", option="fp64")
        full_molecule =  solvers.create_molecule(molecule.geometry, molecule.basis, spin=0, charge=0)
        ncore = (full_molecule.n_electrons - molecule.nele_cas) // 2
        active_orbitals = range(ncore, ncore + molecule.norb_cas)

        # create tequila molecule
        geometry_lines = [f"{atom_type} {coords[0]} {coords[1]} {coords[2]}" for atom_type, coords in molecule.geometry]
        geometry_str = "\n".join(geometry_lines)
        molecule = tq.chemistry.Molecule(
            geometry=geometry_str, basis_set=molecule.basis, active_orbitals=active_orbitals, transformation="jordan-wigner"
        )
        self.molecule = molecule
        return molecule
    
    def get_reference_energy(self, cfg):
        cfg_molecule = instantiate(cfg.molecule)
        cudaq.set_target("nvidia", option="fp64")
        mol = solvers.create_molecule(
            cfg_molecule.geometry,
            cfg_molecule.basis,
            spin=0,
            charge=0,
            nele_cas=cfg_molecule.nele_cas,
            norb_cas=cfg_molecule.norb_cas,
            ccsd=True,
            casci=True,
        )
        return mol.energies
        
    def create_loss_fn(self, cfg):
        loss_fn_spec = cfg.trainer.loss.spec
        def _get_loss_instance(name: str):
            match name:
                case "l-match":
                    return ExpLogitMatchingLoss(cfg.trainer.loss.energy_offset)
                case "grpo":
                    assert cfg.trainer.batch_size == cfg.trainer.num_samples, "batch_size must be equal to num_samples for GRPO training"
                    return GRPOLoss(cfg.trainer.loss.clip_grpo_ratio)
                case "gspo":
                    assert cfg.trainer.batch_size == cfg.trainer.num_samples, "batch_size must be equal to num_samples for GRPO training"
                    return GSPOLoss(cfg.trainer.loss.clip_grpo_ratio)
                case _:
                    raise ValueError(f"Unknown loss function name: {name}")

        if isinstance(loss_fn_spec, DictConfig):
            losses = [( _get_loss_instance(name), float(weight)) for name, weight in dict(loss_fn_spec).items()]
            return CombinedLoss(losses)

        raise TypeError("loss specification must be dict")
    
    def create_energy_estimator(self, cfg):
        if self.estimator is not None:
            return self.estimator
        if cfg.energy_estimator.spec == "cudaq":
            cudaqTarget = cudaq.get_target()
            numQPUs = cudaqTarget.num_qpus()
            self.estimator = CUDAQXEnergyEstimator(self.create_molecule(cfg), params=cfg.energy_estimator.params, mpi=cfg.energy_estimator.mpi, numQPUs=numQPUs)
            return self.estimator

        raise ValueError(f"Unknown energy estimator specification: {cfg.energy_estimator.spec}")