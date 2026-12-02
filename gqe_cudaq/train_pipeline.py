# Modified by Shunsuke Yamamoto: retain raw training inputs in checkpoints.
# SPDX-License-Identifier: Apache-2.0
import torch
import numpy as np
from torch.utils.data import DataLoader
import random
import pytorch_lightning as pl
from torch.nn import functional as F
from gqe_cudaq.data.buffer import ReplayBuffer, BufferDataset


class TrainPipeline(pl.LightningModule):
    def __init__(self, factory, config):
        super().__init__()
        self.config = config
        self.factory = factory
        self.loss_fn = self.factory.create_loss_fn(config)
        self.reference_energies = self.factory.get_reference_energy(config)
        self.energy_estimator = self.factory.create_energy_estimator(config)
        self.model = self.factory.create_model(config)
        self.scheduler = self.factory.create_temperature_scheduler(self.config)
        self.ngates = config.ngates
        self.num_samples = config.trainer.num_samples
        self.best_energy = torch.inf
        self.best_seq = None
        self.warmup_size = config.trainer.warmup_size
        self.buffer = ReplayBuffer(size=config.trainer.buffer_size)
        self.epoch_rollout_min_energy = None

    def on_fit_start(self):
        while len(self.buffer) < self.warmup_size:
            self.collect_rollout(log=False)
        super().on_fit_start()

    def on_train_epoch_start(self):
        self.collect_rollout(log=True)
        super().on_train_epoch_start()
    
    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        self.print(f"best energy (full): {float(self.best_energy):.9f}")
        if self.epoch_rollout_min_energy is not None:
            self.log(
                "energy min",
                self.epoch_rollout_min_energy,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                logger=True,
            )

    def collect_rollout(self, log=False):
        state = {
            "idx": torch.zeros(
                (self.config.trainer.num_samples, 1),
                dtype=torch.long,
                device=self.device,
            )
        }
        with torch.no_grad():
            for _ in range(self.ngates):
                next_tokens = self.model.act(
                    state, self.scheduler.get_inverse_temperature()
                )
                state = self.update_state(state, next_tokens)
            energies = self.energy_estimator.estimate(state).to(self.device)
            # log-probs under the behavior policy at rollout time
            old_log_probs = self.model.log_prob(
                state["idx"], self.scheduler.get_inverse_temperature()
            )
            for seq, energy, olp in zip(state["idx"], energies, old_log_probs):
                self.buffer.push(seq, energy, olp)

            self.epoch_rollout_min_energy = energies.min().detach()
        self.scheduler.update(energies=energies)


    def training_step(self, batch, _):
        for _, v in batch.items():
            v = v.to(self.device)
        full_logits = self.model.log_prob(
            batch["idx"], self.scheduler.get_inverse_temperature()
        )
        gate_seqs = batch["idx"][:, 1:]
        energies = batch["energy"]
        context = {
            "old_log_probs": batch["old_log_probs"],
            "energies": energies,
            "gate_seqs": gate_seqs,
        }
        loss = self.loss_fn(full_logits, context)
        if energies.min() < self.best_energy:
            self.best_energy = energies.min()
            self.best_seq = batch["idx"][energies.argmin()].detach().cpu()
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log(
            "energy mean",
            energies.mean(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        self.log(
            "energy std",
            energies.std(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        self.log(
            "best energy",
            self.best_energy,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        self.log(
            "inv temperature",
            self.scheduler.get_inverse_temperature(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        for key in self.config.reference_keys:
            if key in self.reference_energies:
                self.log(
                    f"best energy - {key}",
                    self.best_energy - self.reference_energies[key],
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    logger=True,
                )
        return loss

    def update_state(self, state, next_token):
        state["idx"] = torch.cat((state["idx"], next_token.unsqueeze(1)), dim=1)
        return state

    def configure_optimizers(self):
        base_lr = self.config.trainer.optimizer.lr
        weight_decay = self.config.trainer.optimizer.weight_decay
        if hasattr(torch.optim, self.config.trainer.optimizer.cls):
            optimizer_class = getattr(torch.optim, self.config.trainer.optimizer.cls)
        else:
            raise ValueError(
                f"Optimizer '{self.config.trainer.optimizer.cls}' not found in torch.optim or pytorch_optimizer"
            )
        optimizer = optimizer_class(
            self.model.parameters(), lr=base_lr, weight_decay=weight_decay
        )
        return {"optimizer": optimizer}

    def train_dataloader(self):
        return DataLoader(
            BufferDataset(self.buffer, self.config.trainer.step_per_epoch),
            batch_size=self.config.trainer.batch_size,
            shuffle=False,
        )

    def on_save_checkpoint(self, checkpoint):
        checkpoint["extra_info"] = {
            "inverse_temperature": self.scheduler.get_inverse_temperature(),
            "best_energy": self.best_energy,
            "best_seq": self.best_seq,
        }
        mol, estimator = self.factory.molecule, self.energy_estimator
        integrals = mol.integral_manager
        space = integrals.active_space

        def pauli_terms(operator):
            return list(zip(
                estimator.term_words(operator),
                [float(coefficient.real) for coefficient in estimator.term_coefficients(operator)],
            ))

        checkpoint["extra_info"]["training_inputs"] = {
            "schema_version": 1,
            "pyscf_molecule": mol.pyscf_molecule.dumps(),
            "mo_coeff": integrals.orbital_coefficients.tolist(),
            "reference_occupied_spatial_orbitals": list(map(int, space.reference_orbitals)),
            "active_spatial_orbitals": list(map(int, space.active_orbitals)),
            "frozen_occupied_spatial_orbitals": list(map(int, space.frozen_reference_orbitals)),
            "num_qubits": int(estimator.n_qubits),
            "num_electrons": int(estimator.n_electrons),
            "hamiltonian": pauli_terms(estimator.hamiltonian),
            "operator_pool": [pauli_terms(operator) for operator in estimator.pool],
        }
        self.buffer.save(f"{self.config.output}/replay_buffer.pkl")

    def on_load_checkpoint(self, checkpoint):
        extra_info = checkpoint.get("extra_info", {})
        if "inverse_temperature" in extra_info:
            self.scheduler.current = extra_info["inverse_temperature"]
        if "best_energy" in extra_info:
            self.best_energy = extra_info["best_energy"]
        if "best_seq" in extra_info:
            self.best_seq = extra_info["best_seq"]
        self.buffer.load(f"{self.config.output}/replay_buffer.pkl")
        self.sanity_check()

    def sanity_check(self):
        print("Running sanity check on loaded checkpoint...")
        state = {"idx": self.best_seq.to(self.device).unsqueeze(0)}
        energy = self.energy_estimator.estimate(state)[0]
        assert (
            self.best_energy - energy < 1e-6
        ), f"Sanity check failed: best_energy={self.best_energy}, re-evaluated energy={energy}"
        print("Sanity check passed. Model can generate a sequence.")

    def set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Ensure deterministic behavior
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
