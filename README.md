<a id="top"></a>

<div align="center">
  <img src="assets/grassmannmp-banner.png" alt="GrassmannMP project banner" width="100%">
  <h1>GrassmannMP</h1>
  <p><strong>Grassmann Manifold Learning for Multi-follower Stackelberg Games</strong></p>
  <p><strong>🎉 We are thrilled to announce that GrassmannMP has been accepted to AAAI'27!</strong></p>
  <p>
    <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
    <img alt="PyTorch 2.6" src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white">
    <img alt="Research code" src="https://img.shields.io/badge/status-research%20code-6A5ACD">
  </p>
  <p>
    An online learning framework that represents simultaneous heterogeneous-follower responses as an action-dependent subspace on a Grassmann manifold.
  </p>
</div>

<p align="center">
  <img src="assets/teaser.png" alt="GrassmannMP motivation, representation, and benchmark summary" width="100%">
</p>

<a id="contents"></a>

## 🗂️ Table of Contents

- [Overview](#overview)
- [Method](#method)
- [Theoretical Scope](#theoretical-scope)
- [Results](#results)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Outputs](#outputs)
- [Project Structure](#project-structure)
- [Citation](#citation)

[⬆ Back to top](#top)

<a id="overview"></a>

## 📌 Overview

GrassmannMP studies the online Stackelberg setting in which one leader commits to an action and all $K$ heterogeneous followers respond in every round. Instead of modeling those responses independently, the paper stacks their learned embeddings into a response matrix and summarizes its dominant coalition geometry with a rank-$k$ subspace.

The repository contains simulators and experimental entry points for:

- the multi-player Newsvendor Pricing Game (NPG); and
- a multi-player one-dimensional ($\mathbb{R}^1$) Stackelberg game.

The core idea is deliberately invariant to the choice of basis for the learned subspace: a subspace is represented by its orthogonal projector rather than by a particular set of singular vectors.

[⬆ Back to top](#top)

<a id="method"></a>

## 🏛️ Method

For a candidate leader action $a$, GrassmannMP proceeds in four conceptual steps:

1. A frozen response model embeds each follower's best response as $m_j(a) \in \mathbb{R}^n$.
2. The embeddings are stacked into $M_K(a) \in \mathbb{R}^{K \times n}$.
3. A thin singular value decomposition extracts the top-$k$ right-singular subspace, with projector

   $$P(a) = V(a)V(a)^\top \in \mathrm{Gr}(k,n).$$

4. The paper's learner applies linear optimism to the lifted projector feature $\psi(a)=\mathrm{vec}(P(a))$ and selects the action with the largest upper-confidence score.

This representation discards the ordering of followers, the arbitrary basis of the subspace, and the singular values. These invariances motivate a compact coalition-level representation, but they also make projector-feature realizability a substantive modeling assumption.

[⬆ Back to top](#top)

<a id="theoretical-scope"></a>

## 📐 Theoretical Scope

Let the global projector-feature span dimension be

$$
d_{\psi}=\mathrm{dim}\!\left(\mathrm{span}\!\left\lbrace\psi(a)\mid a\in\mathcal{A}\right\rbrace\right).
$$

Because every projector is symmetric, $d_\psi \leq n(n+1)/2$. Under an exact off-policy response oracle, a uniform spectral gap, exact projector-feature realizability, sub-Gaussian noise, and controlled action-optimization error, the paper proves a high-probability OFUL guarantee with worst-case dependence $\widetilde{\mathcal{O}}(d_\psi\sqrt{T})$ for fixed problem scales.

The local Grassmann dimension $k(n-k)$ describes the geometry of $\mathrm{Gr}(k,n)$, but it does **not** generally upper-bound the global linear span $d_\psi$. The guarantee therefore does not claim a generic $k(n-k)$-based improvement over ambient linear-bandit baselines.

[⬆ Back to top](#top)

<a id="results"></a>

## 📊 Results

The paper reports the following descriptive point estimates at $T=200$ with three heterogeneous followers:

| Benchmark | Final cumulative regret ↓ | Final average regret ↓ | Regret AUC ↓ | Final cumulative reward ↑ | Average rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-player NPG | **5.68** | **0.0284** | **3.2368** | **110.887** | **1.00** |
| Multi-player $\mathbb{R}^1$ Stackelberg | 331.49 | 1.6574 | **206.834** | 1922.64 | 1.75 |

On NPG, the reported Regret AUC is 38.05% lower than the next-lowest baseline value (3.2368 versus 5.2253). On the $\mathbb{R}^1$ benchmark, GrassmannMP has the lowest reported Regret AUC and the second-lowest final cumulative regret among applicable methods.

The reported cross-follower reward variance on the $\mathbb{R}^1$ benchmark is 4308.53. It is 0.23% below NeuralUCB's point estimate, but the paper provides no uncertainty statistics and does not interpret this difference as a fairness guarantee.

<p align="center">
  <img src="assets/follower-scaling.png" alt="Reported GrassmannMP results as the number of NPG followers varies" width="92%">
</p>

<p align="center"><em>Reported NPG point estimates for K ∈ {5, 10, 15, 20, 25, 30}; error bars and seed-level outputs are unavailable for this sweep.</em></p>

[⬆ Back to top](#top)

<a id="installation"></a>

## 📦 Installation

The pinned environment targets Python 3.11 and PyTorch 2.6.0 with CUDA 11.8.

```bash
git clone https://github.com/TechCloud-x/GrassmannMP.git
cd GrassmannMP

conda create -n grassmannmp python=3.11 -y
conda activate grassmannmp

python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
```

`requirements.txt` is a captured environment rather than a cross-platform lockfile. It includes the Windows-only package `pywin32==311`; omit that entry from an environment-specific copy when installing on Linux or a Slurm cluster.

CPU execution is selected automatically when CUDA is unavailable, although the full experimental suite is computationally intensive.

[⬆ Back to top](#top)

<a id="quick-start"></a>

## 🚀 Quick Start

Run the NPG experiment with:

```bash
python main_multi_player_npg_learn.py
```

Run the one-dimensional Stackelberg experiment with:

```bash
python main_multi_player_stack1.py
```

Slurm launchers are included as `run_main_muti_npg.sh` and `run_main_muti_stack1.sh`. They contain cluster-specific partition, module, Conda, compiler, and proxy settings; review and sanitize them for your environment before submission.

[⬆ Back to top](#top)

<a id="outputs"></a>

## 💾 Outputs

The entry points create timestamped output directories automatically:

```text
saved_data/<experiment>_<YYYYMMDD_HHMMSS>/
├── results.txt
├── metric_result.txt
├── average_regret.png
├── average_regret.pdf
├── average_reward.png
└── average_reward.pdf

saved_models/<experiment>_<YYYYMMDD_HHMMSS>/
└── config_snapshot.pkl
```

`results.txt` stores every trial's reward and regret curves. `metric_result.txt` summarizes final regret, average regret, Regret AUC, cumulative reward, and cross-follower reward variance.

[⬆ Back to top](#top)

<a id="project-structure"></a>

## 🗃️ Project Structure

```text
GrassmannMP/
├── assets/                         # Project banner and manuscript-derived figures
├── common/                         # Shared utilities, metrics, plotting, and I/O
├── embeddings/                     # Normalizing-flow components
├── games/multi/                    # NPG and R¹ Stackelberg simulators
├── MultiBaselines/                 # Multi-follower learners and registries
├── ol/                             # Online-learning utilities
├── main_multi_player_npg_learn.py  # NPG experiment entry point
├── main_multi_player_stack1.py     # R¹ Stackelberg entry point
├── run_main_muti_npg.sh            # Cluster-specific NPG launcher
├── run_main_muti_stack1.sh         # Cluster-specific R¹ launcher
└── requirements.txt                # Pinned Python environment
```

[⬆ Back to top](#top)

<a id="citation"></a>

## 📚 Citation

If you find this work useful, please cite:

```bibtex
@article{li2026grassmannmp,
  title={{GrassmannMP}: Grassmann Manifold Learning for Multi-follower Stackelberg Games},
  author={Li, Qixiu and Li, Xiaoyong and Zhu, Xiang and He, Zhongzhi and Zhang, Yuehua},
  journal={arXiv preprint arXiv:2612.05186},
  eprint={2612.05186},
  archivePrefix={arXiv},
  year={2026}
}
```

[⬆ Back to top](#top)
