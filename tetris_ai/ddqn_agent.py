"""Double DQN over reachable candidate placements."""
import copy
import numpy as np
import torch
from .agent import DQNAgent
from .model import DuelingDQNModel, FORMAT_VERSION

class DDQNAgent(DQNAgent):
    def __init__(self, update_target_every=1000, loaded_step=None,
                 loaded_epsilon_val=None, candidate_batch_size=256, **kwargs):
        if "model" not in kwargs:
            kwargs["model"] = DuelingDQNModel()
        if candidate_batch_size <= 0:
            raise ValueError("candidate_batch_size must be positive")
        self.candidate_batch_size = candidate_batch_size
        kwargs.setdefault("memory_n_step", 1)
        if kwargs["memory_n_step"] != 1:
            raise ValueError("Candidate Double DQN uses one-step replay")
        super().__init__(**kwargs)
        if hasattr(self.model,'reset_optimizer'):
            if self.model.optimizer.state:
                raise ValueError('Construct agent before loading optimizer state')
            self.model.reset_optimizer()  # Bind only trainable parameters after device transfer.
        self.target_model = copy.deepcopy(self.model).eval()
        if hasattr(self.model,'model_config'):
            del self.target_model.optimizer
        self.target_model.requires_grad_(False)
        self.update_target_every = update_target_every
        if loaded_epsilon_val is not None:
            self.epsilon_val = loaded_epsilon_val
        self.step = loaded_step or 0
        self._step_epsilon()

    def tensors(self, states):
        return (torch.as_tensor(np.asarray([s[0] for s in states]), dtype=torch.float32, device=self.device).unsqueeze(1),
                torch.as_tensor(np.asarray([s[1] for s in states]), dtype=torch.float32, device=self.device),
                torch.as_tensor(np.asarray([s[2] for s in states]), dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def replay_targets(self, batch):
        """One-step Double DQN, with bounded batches across ragged action sets.

        Evaluate only the online-selected action with the target network. Keep
        terminal rows out of both networks, even if stale candidates are present.
        """
        if any(t[4] != 1 for t in batch):
            raise ValueError("Candidate Double DQN requires one-step transitions")
        targets = torch.tensor([t[2] for t in batch], dtype=torch.float32, device=self.device)
        rows, groups, flat = [], [], []
        for row, (_, candidates, _, done, _) in enumerate(batch):
            if not done and candidates:
                rows.append(row)
                groups.append((len(flat), len(candidates)))
                flat.extend(candidates)
        if flat:
            values = torch.cat([
                self.model(*self.tensors(flat[start:start+self.candidate_batch_size])).flatten()
                for start in range(0, len(flat), self.candidate_batch_size)
            ])
            # One device synchronization for all selections, rather than one per transition.
            indices = torch.stack([values[start:start+count].argmax()+start
                                   for start, count in groups]).cpu().tolist()
            best = [flat[index] for index in indices]
            bootstrap = self.target_model(*self.tensors(best)).flatten()
            targets[torch.as_tensor(rows, device=self.device)] += self.discount * bootstrap
        return targets.unsqueeze(1)

    def train(self, batch_size=32, *, auxiliary_loss=None):
        if len(self.memory) < max(self.replay_start_size, batch_size):
            return 0., 0.
        batch, indices, weights = self.memory.sample(batch_size)
        targets = self.replay_targets(batch)
        self.model.train()
        predictions = self.model(*self.tensors([t[0] for t in batch]))
        if predictions.shape!=targets.shape or weights.shape!=targets.shape:
            raise ValueError('Q predictions, targets and replay importance weights must all have shape[B,1]')
        errors = (predictions - targets).detach().abs().flatten()
        loss = (weights.to(self.device) * torch.nn.functional.smooth_l1_loss(
            predictions, targets, reduction="none")).mean()
        self.model.optimizer.zero_grad()
        objective = loss if auxiliary_loss is None else loss + auxiliary_loss
        objective.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.model.optimizer.step()
        self.memory.update_priorities(indices, errors.cpu().numpy())
        self.last_loss = loss.item()
        self.last_target = targets.mean().item()
        # Recover base-return Q from the potential-shaped Q for meaningful charts.
        correction = 0.
        if getattr(self.model, "observation_version", 0) >= 4:
            correction = float(np.mean([t[0][1][-1] for t in batch]))
        self.last_base_q = predictions.mean().item() + correction
        return predictions.mean().item(), errors.mean().item()

    def increment_step(self):
        super().increment_step()
        if self.step % self.update_target_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    def load_model(self, filename):
        state = torch.load(filename, map_location=self.device, weights_only=True)
        if state.get("format_version") != getattr(self.model, "observation_version", FORMAT_VERSION):
            raise ValueError("Weights must match the training observation version")
        if state.get('architecture','classic') != getattr(self.model,'architecture','classic'):
            raise ValueError('Weights must match the training architecture')
        from .model import checkpoint_model_config
        if checkpoint_model_config(state)!=getattr(self.model,'model_config',{}):
            raise ValueError('Weights must match model_config')
        self.model.load_state_dict(state["state_dict"])
        self.target_model.load_state_dict(self.model.state_dict())
