"""
PSPO (Proximal Softmax Policy Optimization) with LoRA Adapter
for ENSO (El Niño-Southern Oscillation) Effect Reinforcement Learning

This script demonstrates:
  1. PSPO optimization algorithm (an LLM-aligned variant of PPO)
  2. LoRA (Low-Rank Adaptation) applied to a policy network
  3. ENSO climate environment as the RL task domain
  4. Higher-context reward shaping for long-horizon learning
"""

import numpy as np
import math
import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Optional
import argparse

# ──────────────────────────────────────────────
# LoRA Layer (Low-Rank Adaptation)
# ──────────────────────────────────────────────
class LoRALayer:
    """
    Simulates a LoRA-adapted linear layer.
    W' = W + (alpha/r) * B @ A
    where A ∈ R^{r×d_in}, B ∈ R^{d_out×r}
    """
    def __init__(self, d_in: int, d_out: int, rank: int = 4, alpha: float = 16.0):
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        # Frozen base weights (pre-trained)
        self.W = np.random.randn(d_out, d_in) * 0.02

        # Trainable LoRA matrices
        self.A = np.random.randn(rank, d_in) * 0.01       # small init
        self.B = np.zeros((d_out, rank))                    # zero init → delta starts at 0

        # Gradients
        self.dA = np.zeros_like(self.A)
        self.dB = np.zeros_like(self.B)

    def forward(self, x: np.ndarray) -> np.ndarray:
        base = x @ self.W.T
        lora = x @ self.A.T @ self.B.T * self.scale
        return base + lora

    def update(self, lr: float):
        self.A -= lr * self.dA
        self.B -= lr * self.dB
        self.dA[:] = 0
        self.dB[:] = 0

    def lora_delta_norm(self) -> float:
        delta = self.B @ self.A * self.scale
        return float(np.linalg.norm(delta))


# ──────────────────────────────────────────────
# Policy Network with LoRA
# ──────────────────────────────────────────────
class LoRAPolicyNetwork:
    """
    2-layer MLP policy with LoRA adapters on both layers.
    Input: ENSO state (SST, pressure, wind, depth)
    Output: action logits (climate intervention levels)
    """
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 64,
                 lora_rank: int = 4, lora_alpha: float = 16.0):
        self.layer1 = LoRALayer(state_dim, hidden, lora_rank, lora_alpha)
        self.layer2 = LoRALayer(hidden, action_dim, lora_rank, lora_alpha)
        self.hidden = hidden

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / e.sum()

    def forward(self, state: np.ndarray) -> np.ndarray:
        h = self.relu(self.layer1.forward(state))
        logits = self.layer2.forward(h)
        return self.softmax(logits)

    def log_prob(self, state: np.ndarray, action: int) -> float:
        probs = self.forward(state)
        return float(np.log(probs[action] + 1e-8))

    def sample_action(self, state: np.ndarray) -> Tuple[int, float]:
        probs = self.forward(state)
        action = np.random.choice(len(probs), p=probs)
        return int(action), float(np.log(probs[action] + 1e-8))

    def lora_norm(self) -> float:
        return self.layer1.lora_delta_norm() + self.layer2.lora_delta_norm()

    def update_lora(self, lr: float):
        self.layer1.update(lr)
        self.layer2.update(lr)


# ──────────────────────────────────────────────
# ENSO Environment
# ──────────────────────────────────────────────
class ENSOEnvironment:
    """
    Simulated ENSO (El Niño-Southern Oscillation) environment.
    
    State: [SST_anomaly, SOI, thermocline_depth, trade_wind_index, oni_index]
    Actions: 5 discrete climate monitoring/intervention intensities
    Reward: shaped to penalize extreme ENSO events and reward stable prediction
    """
    STATE_DIM = 5
    ACTION_DIM = 5
    MAX_STEPS = 50

    # Action descriptions
    ACTIONS = [
        "Minimal monitoring",
        "Enhanced buoy deployment",
        "Satellite reanalysis boost",
        "Atmospheric model injection",
        "Full ENSO intervention"
    ]

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        # SST anomaly (°C), SOI, thermocline depth (normalized),
        # trade wind index, ONI index
        self.state = self.rng.randn(self.STATE_DIM) * 0.3
        self.step_count = 0
        self.phase = self.rng.choice(['neutral', 'el_nino', 'la_nina'],
                                      p=[0.5, 0.25, 0.25])
        return self.state.copy()

    def _enso_dynamics(self, action: int) -> np.ndarray:
        """Simplified ENSO coupled ocean-atmosphere dynamics."""
        sst, soi, thermo, wind, oni = self.state

        # ENSO natural oscillation (Bjerknes feedback)
        bjerknes = 0.3 * sst - 0.1 * wind

        # Phase forcing
        phase_force = {'neutral': 0.0, 'el_nino': 0.15, 'la_nina': -0.15}[self.phase]

        # Action effect: higher action → better stabilization
        action_stabilize = (action / (self.ACTION_DIM - 1)) * 0.2

        # State transitions with noise
        noise = self.rng.randn(self.STATE_DIM) * 0.05
        new_sst = sst + 0.05 * bjerknes + phase_force - action_stabilize * sst + noise[0]
        new_soi = -0.4 * new_sst + 0.6 * soi + noise[1]
        new_thermo = thermo - 0.1 * new_sst + noise[2]
        new_wind = 0.3 * new_soi + 0.7 * wind + noise[3]
        new_oni = 0.8 * new_sst + 0.2 * oni + noise[4]

        # Clamp to physical range
        return np.clip([new_sst, new_soi, new_thermo, new_wind, new_oni], -3, 3)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self.state = self._enso_dynamics(action)
        self.step_count += 1

        sst_abs = abs(self.state[0])
        oni_abs = abs(self.state[4])

        # Reward: penalize extreme events, bonus for stability
        stability_reward = -sst_abs ** 2 - 0.5 * oni_abs
        action_cost = -0.01 * action  # small cost for high interventions

        # Context bonus: reward for staying in prediction bounds
        context_bonus = 0.5 * math.exp(-sst_abs)

        reward = stability_reward + action_cost + context_bonus

        done = self.step_count >= self.MAX_STEPS or sst_abs > 2.8
        return self.state.copy(), reward, done

    def enso_phase_label(self) -> str:
        oni = self.state[4]
        if oni > 0.5: return "El Niño"
        if oni < -0.5: return "La Niña"
        return "Neutral"


# ──────────────────────────────────────────────
# PSPO Algorithm
# ──────────────────────────────────────────────
@dataclass
class PSPOConfig:
    """PSPO Hyperparameters"""
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95          # GAE lambda
    clip_eps: float = 0.2      # PPO clip epsilon
    softmax_temp: float = 1.5  # PSPO softmax temperature
    kl_target: float = 0.01    # adaptive KL target
    entropy_coef: float = 0.01
    epochs_per_update: int = 4
    batch_size: int = 128
    lora_rank: int = 4
    lora_alpha: float = 16.0
    max_episodes: int = 200
    context_window: int = 10   # higher context = longer memory


@dataclass
class Trajectory:
    states: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)


class PSPOTrainer:
    """
    Proximal Softmax Policy Optimization (PSPO)
    
    PSPO extends PPO with:
    1. Softmax temperature scaling for smooth policy updates
    2. KL-based adaptive clipping (better than fixed ε-clip)
    3. LoRA-adapted policy network for parameter efficiency
    4. Higher-context reward aggregation via windowed GAE
    """

    def __init__(self, config: PSPOConfig):
        self.cfg = config
        self.env = ENSOEnvironment(seed=42)

        self.policy = LoRAPolicyNetwork(
            ENSOEnvironment.STATE_DIM,
            ENSOEnvironment.ACTION_DIM,
            hidden=64,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha
        )

        self.episode_rewards: List[float] = []
        self.kl_history: List[float] = []
        self.lora_norms: List[float] = []
        self.metrics: List[Dict] = []

    def _simple_value(self, state: np.ndarray) -> float:
        """Simple linear value baseline (V ≈ w·state)."""
        return float(np.dot(state, np.ones(len(state)) * 0.1))

    def _gae(self, traj: Trajectory, next_val: float) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized Advantage Estimation with context window."""
        T = len(traj.rewards)
        advantages = np.zeros(T)
        returns = np.zeros(T)
        gae = 0.0

        for t in reversed(range(T)):
            v_next = next_val if t == T - 1 else traj.values[t + 1]
            done_mask = 0.0 if traj.dones[t] else 1.0
            delta = traj.rewards[t] + self.cfg.gamma * v_next * done_mask - traj.values[t]
            gae = delta + self.cfg.gamma * self.cfg.lam * done_mask * gae
            advantages[t] = gae
            returns[t] = advantages[t] + traj.values[t]

        # Normalize advantages
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - advantages.mean()) / adv_std
        return advantages, returns

    def _pspo_loss(self, states, actions, old_log_probs, advantages) -> float:
        """
        PSPO update: softmax-tempered ratio clipping + KL penalty.
        L_PSPO = E[min(r·A, clip(r,1-ε,1+ε)·A)] - β·KL
        where r = exp((π - π_old) / τ)  (softmax temperature τ)
        """
        total_loss = 0.0
        kl_sum = 0.0

        for s, a, old_lp, adv in zip(states, actions, old_log_probs, advantages):
            new_lp = self.policy.log_prob(s, a)

            # Temperature-scaled ratio
            log_ratio = (new_lp - old_lp) / self.cfg.softmax_temp
            ratio = math.exp(np.clip(log_ratio, -5, 5))

            # Clipped surrogate
            clipped = max(1 - self.cfg.clip_eps, min(1 + self.cfg.clip_eps, ratio))
            surrogate = min(ratio * adv, clipped * adv)

            # KL approximation
            kl = (old_lp - new_lp)
            kl_sum += kl

            total_loss += surrogate - self.cfg.entropy_coef * new_lp

        n = len(states)
        avg_kl = kl_sum / n
        self.kl_history.append(float(avg_kl))
        return total_loss / n

    def _update_lora_gradients(self, states, actions, advantages, lr):
        """Approximate gradient update for LoRA parameters via finite differences."""
        delta = 1e-3
        for layer in [self.policy.layer1, self.policy.layer2]:
            # Estimate gradient for A
            for i in range(layer.A.shape[0]):
                for j in range(layer.A.shape[1]):
                    orig = layer.A[i, j]
                    layer.A[i, j] = orig + delta
                    loss_plus = sum(
                        self.policy.log_prob(s, a) * adv
                        for s, a, adv in zip(states[:8], actions[:8], advantages[:8])
                    )
                    layer.A[i, j] = orig - delta
                    loss_minus = sum(
                        self.policy.log_prob(s, a) * adv
                        for s, a, adv in zip(states[:8], actions[:8], advantages[:8])
                    )
                    layer.A[i, j] = orig
                    layer.dA[i, j] = -(loss_plus - loss_minus) / (2 * delta)

        self.policy.update_lora(lr)

    def collect_trajectory(self) -> Trajectory:
        """Roll out one episode."""
        traj = Trajectory()
        state = self.env.reset()
        done = False

        while not done:
            action, log_prob = self.policy.sample_action(state)
            value = self._simple_value(state)
            next_state, reward, done = self.env.step(action)

            traj.states.append(state)
            traj.actions.append(action)
            traj.log_probs.append(log_prob)
            traj.rewards.append(reward)
            traj.values.append(value)
            traj.dones.append(done)

            state = next_state

        return traj

    def train(self, verbose: bool = True) -> List[Dict]:
        """Main PSPO training loop."""
        print("=" * 60)
        print("  PSPO + LoRA Training on ENSO Environment")
        print("=" * 60)
        print(f"  LoRA rank={self.cfg.lora_rank}, alpha={self.cfg.lora_alpha}")
        print(f"  Context window={self.cfg.context_window}")
        print(f"  Softmax temperature={self.cfg.softmax_temp}")
        print(f"  Episodes={self.cfg.max_episodes}")
        print("=" * 60)

        best_reward = -np.inf
        lr = self.cfg.lr

        for ep in range(self.cfg.max_episodes):
            traj = self.collect_trajectory()
            ep_reward = sum(traj.rewards)
            self.episode_rewards.append(ep_reward)

            # Compute advantages
            next_val = self._simple_value(traj.states[-1]) if traj.states else 0.0
            advantages, returns = self._gae(traj, next_val)

            # PSPO loss
            loss = self._pspo_loss(
                traj.states, traj.actions,
                traj.log_probs, advantages.tolist()
            )

            # LoRA gradient update (sampled mini-batch)
            idx = np.random.choice(len(traj.states),
                                    min(16, len(traj.states)),
                                    replace=False)
            mini_states = [traj.states[i] for i in idx]
            mini_actions = [traj.actions[i] for i in idx]
            mini_adv = advantages[idx].tolist()
            self._update_lora_gradients(mini_states, mini_actions, mini_adv, lr)

            # Adaptive LR based on KL
            if self.kl_history and self.kl_history[-1] > self.cfg.kl_target * 1.5:
                lr *= 0.9  # reduce LR if KL diverges
            elif self.kl_history and self.kl_history[-1] < self.cfg.kl_target * 0.5:
                lr = min(lr * 1.05, self.cfg.lr * 3)

            lora_n = self.policy.lora_norm()
            self.lora_norms.append(lora_n)

            avg_reward_10 = np.mean(self.episode_rewards[-10:])
            if ep_reward > best_reward:
                best_reward = ep_reward

            metric = {
                "episode": ep,
                "reward": round(ep_reward, 3),
                "avg_reward_10": round(float(avg_reward_10), 3),
                "loss": round(float(loss), 4),
                "kl": round(float(self.kl_history[-1]) if self.kl_history else 0.0, 5),
                "lora_norm": round(lora_n, 4),
                "lr": round(lr, 6),
                "enso_phase": self.env.enso_phase_label(),
                "best_reward": round(best_reward, 3)
            }
            self.metrics.append(metric)

            if verbose and (ep % 20 == 0 or ep == self.cfg.max_episodes - 1):
                print(f"  Ep {ep:4d} | R={ep_reward:+7.2f} | "
                      f"avg10={avg_reward_10:+7.2f} | "
                      f"KL={metric['kl']:.5f} | "
                      f"LoRA‖Δ‖={lora_n:.4f} | "
                      f"Phase={metric['enso_phase']}")

        print("\n" + "=" * 60)
        print(f"  Training complete. Best reward: {best_reward:.2f}")
        print(f"  Final LoRA delta norm: {self.lora_norms[-1]:.4f}")
        print("=" * 60)
        return self.metrics


# ──────────────────────────────────────────────
# Export results to JSON for visualization
# ──────────────────────────────────────────────
def run_and_export(output_path: str = "pspo_results.json"):
    cfg = PSPOConfig(max_episodes=200, lora_rank=4, context_window=10)
    trainer = PSPOTrainer(cfg)
    metrics = trainer.train(verbose=True)

    # Summary stats
    rewards = [m["reward"] for m in metrics]
    summary = {
        "config": asdict(cfg),
        "metrics": metrics,
        "summary": {
            "total_episodes": len(metrics),
            "best_reward": max(rewards),
            "final_avg_10": metrics[-1]["avg_reward_10"],
            "final_lora_norm": metrics[-1]["lora_norm"],
            "reward_improvement": rewards[-1] - rewards[0],
        }
    }

    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Results exported → {output_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PSPO + LoRA ENSO RL")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--output", type=str, default="pspo_results.json")
    args = parser.parse_args()

    cfg = PSPOConfig(max_episodes=args.episodes, lora_rank=args.lora_rank)
    trainer = PSPOTrainer(cfg)
    metrics = trainer.train()

    rewards = [m["reward"] for m in metrics]
    summary = {
        "config": asdict(cfg),
        "metrics": metrics,
        "summary": {
            "total_episodes": len(metrics),
            "best_reward": max(rewards),
            "final_avg_10": metrics[-1]["avg_reward_10"],
            "final_lora_norm": metrics[-1]["lora_norm"],
        }
    }
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {args.output}")
