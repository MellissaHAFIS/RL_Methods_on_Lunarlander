# 🚀 Reinforcement Learning on LunarLander-v3
### Comparative Study of RL Algorithms — Tabular, Deep, and Policy-Based Methods

> **M2 IASD (IA, Systèmes, Données) — Université Paris Dauphine PSL**  
> *Mellissa HAFIS — January 2026*

---

## 📌 Overview

This project implements and compares **5 Reinforcement Learning algorithms** on the `LunarLander-v3` environment (Gymnasium), covering the full spectrum from classical tabular methods to modern deep policy optimization. The goal: land a lunar module safely between two flags using only reward signals — no labeled data, no predefined rules.

Both the **discrete** and **continuous** action variants of the environment are explored, enabling a rigorous side-by-side comparison across algorithm families.

---

## 🎯 What Was Done

| Environment | Algorithms Implemented |
|---|---|
| `LunarLander-v3` (discrete actions) | Q-Learning (tabular), SARSA, Deep Q-Network (DQN) |
| `LunarLanderContinuous-v3` (continuous actions) | Proximal Policy Optimization (PPO), Advantage Actor-Critic (A2C) |

Each algorithm was studied across multiple axes: **convergence speed**, **learning stability**, **final performance**, **hyperparameter sensitivity**, and **robustness to stochasticity**.

---

## 📁 Repository Structure

```
RL_Methods_on_Lunarlander/
│
├── Projet_RL_M2IASD_Mellissa_HAFIS_lunar_lander_discret.ipynb   # Q-Learning, SARSA, DQN
├── Projet_RL_M2IASD_Mellissa_HAFIS_lunar_lander_continu.ipynb   # PPO, A2C
├── dqn_lunar_lander.pth                                          # Saved DQN model weights
├── Rapport_projet_RL_Exploration_methodes_RL_Lunar_Lander.pdf    # Full technical report
└── roadmap.md
```

---

## 🧪 Algorithms & Key Results

### Part 1 — Discrete Action Space

#### Q-Learning (Tabular, Off-Policy)
- State space discretized into ~2.56M states (10 bins for positions/speeds, 8 for angle)
- Bellman update: `Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]`
- Studied impact of ε-decay strategies (fixed, linear, exponential) and discount factor γ
- **Result: mean reward ≈ −260** — tabular approach cannot generalize in continuous state spaces

#### SARSA (Tabular, On-Policy)
- Same discretization as Q-Learning for fair comparison
- On-policy update uses the action *actually taken*, making it more conservative
- More stable training curves than Q-Learning, but still unable to solve the environment
- **Result: mean reward ≈ −139 ± 38** — improvement over baseline but no successful landings

#### Deep Q-Network (DQN)
- Neural network replaces the Q-table → direct generalization on continuous states
- Key components: **experience replay buffer** + **target network** for stability
- Training phases clearly identified: random (0–100 eps) → progressive learning (100–1800 eps) → high performance (1800–4000 eps)
- **Result: solved the environment** — reward > 200 achieved after ~1800 episodes ✅

---

### Part 2 — Continuous Action Space

#### PPO — Proximal Policy Optimization
- Actor-Critic architecture with Gaussian policy for continuous actions
- Clipping mechanism limits policy update magnitude: `L^CLIP = E[min(r_t·A_t, clip(r_t, 1-ε, 1+ε)·A_t)]`
- Advantage estimation via **GAE** (λ=0.95, γ=0.99)
- 7 configurations tested systematically (budget, architecture, learning rate, aggressiveness)

| Config | Reward | Std | Time | Notes |
|---|---|---|---|---|
| **Option 5 (Best)** | **278.37** | ±21.05 | 12.2 min | Best overall trade-off |
| Option 1 | 274.36 | ±11.61 | 7.6 min | Most stable |
| Option 4 Run1 | 251.65 | ±91.68 | 9.8 min | Good but unstable |
| Option 2 (aggressive) | 242.71 | ±69.45 | 9.3 min | Solid |
| Option 3 (insufficient budget) | −93.16 | ±28.72 | 2.3 min | Failed |

Best config: `total_timesteps=3M, steps_per_update=4096, hidden_dim=128, γ=0.99, lr=3e-4`

#### A2C — Advantage Actor-Critic
- Simpler on-policy method: direct gradient updates, no clipping, no multi-epoch optimization
- Higher gradient variance and lower sample efficiency than PPO
- Best result achieved by increasing `steps_per_update` to 50 (better GAE estimation)
- **Result: mean reward ≈ 194 ± 102** — close to threshold but less stable than PPO

#### PPO vs A2C Head-to-Head

| Metric | PPO | A2C |
|---|---|---|
| Final Reward | **278 ± 21** | 194 ± 102 |
| Stability | Excellent | Unstable |
| Convergence | Complete | Partial |
| Sample Efficiency | ~800× higher | Baseline |

---

## 💡 Key Findings

1. **Tabular methods hit a hard ceiling** — the ~2.56M discrete states cause combinatorial explosion and lose critical information through discretization. Neither Q-Learning nor SARSA could solve the environment regardless of hyperparameter tuning.

2. **Neural function approximation is a qualitative leap** — DQN was the first algorithm to solve the discrete environment, demonstrating that generalization across similar states is essential for complex control tasks.

3. **PPO > A2C for this task** — the clipping mechanism and multi-epoch optimization give PPO dramatically better sample efficiency and stability. A2C's direct gradient updates lead to high variance (±102 vs ±21 for PPO).

4. **Budget alone doesn't fix bad hyperparameters** — increasing training steps from 3M to 5M with a too-conservative learning rate (1e-4) in A2C led to near-zero learning. Hyperparameter quality outweighs raw compute.

5. **On-policy vs off-policy trade-off confirmed empirically** — SARSA (on-policy) was more stable but less performant than Q-Learning (off-policy), consistent with theory. PPO (policy-based) outperformed DQN (value-based) in continuous settings.

---

## 🛠️ Tech Stack

- **Python**, **Jupyter Notebook**
- **Gymnasium** (LunarLander-v3, LunarLanderContinuous-v3)
- **PyTorch** (DQN, PPO, A2C neural networks)
- **NumPy**, **Matplotlib**

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/MellissaHAFIS/RL_Methods_on_Lunarlander.git
cd RL_Methods_on_Lunarlander

# Install dependencies
pip install gymnasium[box2d] torch numpy matplotlib

# Run discrete notebook (Q-Learning, SARSA, DQN)
jupyter notebook Projet_RL_M2IASD_Mellissa_HAFIS_lunar_lander_discret.ipynb

# Run continuous notebook (PPO, A2C)
jupyter notebook Projet_RL_M2IASD_Mellissa_HAFIS_lunar_lander_continu.ipynb
```

To load the pre-trained DQN model:
```python
import torch
model = DQN(state_size=8, action_size=4)
model.load_state_dict(torch.load('dqn_lunar_lander.pth'))
model.eval()
```

---

## 📄 Full Report

The complete technical report (methodology, equations, experimental results, figures) is available as a PDF: [`Rapport_projet_RL_Exploration_methodes_RL_Lunar_Lander.pdf`](./Rapport_projet_RL_Exploration_methodes_RL_Lunar_Lander.pdf)

---

## 👩‍💻 Author

**Mellissa HAFIS**  
M2 IASD — Université Paris Dauphine PSL (alternance)  

---

*This project was conducted as part of the M2 IASD curriculum, exploring the full landscape of RL methods from classical tabular approaches to modern actor-critic architectures.*
