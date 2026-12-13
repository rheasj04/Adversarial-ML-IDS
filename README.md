# Adversarial-ML-IDS

Constrained adversarial attacks against ML-based network intrusion detection systems (NIDS), a set of defences, and a game-theoretic layer that treats attacker and defender as players choosing strategies.

The experiments use **NSL-KDD**. Every adversarial example is a **realizable network record**. The attacker can only change features they could actually control (padding, delays, decoy connections). Some features can only go up. Counts stay integers and rates stay multiples of 0.01. Nothing in the attacked flow that makes it an attack is touched.

## What's inside

| Module | Contents |
|---|---|
| [advids/data.py](advids/data.py) | NSL-KDD download, preprocessing, and per-feature threat-model annotations (immutable / mutable / increase-only). `Preprocessor.repair` maps any vector back onto a valid record. |
| [advids/models.py](advids/models.py) | Detectors: PyTorch MLP (with optional constrained adversarial training), Random Forest, Gradient Boosting, benign-only Autoencoder. |
| [advids/attacks.py](advids/attacks.py) | FGSM, PGD (with adaptive-attack penalties), and a score-based black-box random search for non-differentiable models. All attacks respect the constraints. |
| [advids/defenses.py](advids/defenses.py) | Feature squeezing, Autoencoder guard on top of the adversarially trained MLP, and a majority-vote ensemble. Detector thresholds are calibrated to a fixed extra false-positive budget. |
| [advids/game.py](advids/game.py) | Zero-sum Nash via LP, fictitious play, strong Stackelberg equilibrium (multiple-LPs), and double oracle. |
| [advids/experiment.py](advids/experiment.py) | End-to-end pipeline and `Config`. |
| [advids/plots.py](advids/plots.py) | Figures. |

### Pipeline

1. **Data**: download and cache NSL-KDD, split train/val, preprocess (122 features, 22 mutable, 7 increase-only).
2. **Detectors**: train 7 defender configurations: MLP, AT-MLP, RF, GBDT, Squeeze(MLP), AE+AT-MLP, Vote(AT-MLP, RF, GBDT).
3. **Attacks**: 11 attacker strategies (none, white-box, adaptive, black-box) run on malicious test flows, with a check that every output satisfies the constraints.
4. **Game**: build the attacker × defender payoff matrix (defender loss = evasion rate + *w* × FPR) and solve it for Nash and Stackelberg equilibria.
5. **Sweeps**: evasion vs. perturbation budget ε, and equilibrium vs. false-alarm cost *w*.
6. **Double oracle**: on the MLP sub-game, grow both strategy sets with best responses (retrained MLPs and EOT-PGD attacks) until neither side can improve.

## Setup

Requires Python 3.9+.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

NSL-KDD (KDDTrain+ / KDDTest+) downloads into `data/` on the first run.

## Usage

```bash
python main.py              # full run (~5-20 min on CPU)
python main.py --quick      # smoke run (~2-4 min), writes to results_quick/
python main.py --eps 0.2 --out results_eps0.2
```

| Flag | Default | Meaning |
|---|---|---|
| `--quick` | off | Smaller, faster configuration |
| `--eps` | `0.1` | L∞ perturbation budget in scaled [0, 1] feature units |
| `--fpr-weight` | `2.0` | Defender cost of one false alarm relative to one miss |
| `--out` | `results` | Output directory |
| `--data` | `data` | Dataset cache directory |
| `--seed` | `0` | Random seed |

For other settings (epochs, PGD steps, number of attacked flows, sweep grids), edit `Config` in [advids/experiment.py](advids/experiment.py).

### Outputs

Each run writes to its output directory:

- `summary.md`: tables for clean performance, evasion rates, attack success rates, constraint validity, and the game-theoretic analysis
- `results.json`: all raw numbers
- `figures/`: `evasion_heatmap.png`, `equilibrium.png`, `eps_sweep.png`, `fpr_weight_sweep.png`, `double_oracle.png`

## Results

Full tables are in [results/summary.md](results/summary.md) (ε = 0.1) and [results_eps0.2/summary.md](results_eps0.2/summary.md) (ε = 0.2).

**Clean performance on KDDTest+**

| Defender | Accuracy | F1 | FPR |
|---|---|---|---|
| MLP | 0.803 | 0.804 | 0.072 |
| AT-MLP | 0.805 | 0.807 | 0.079 |
| RF | 0.768 | 0.750 | 0.027 |
| GBDT | 0.787 | 0.775 | 0.028 |
| Squeeze(MLP) | 0.821 | 0.826 | 0.081 |
| AE+AT-MLP | 0.834 | 0.841 | 0.083 |
| Vote(AT-MLP,RF,GBDT) | 0.793 | 0.783 | 0.028 |

**Worst-case evasion rate across all 11 attacks**

| Defender | ε = 0.1 | ε = 0.2 |
|---|---|---|
| MLP | 0.349 | 0.444 |
| AT-MLP | 0.319 | 0.323 |
| RF | 0.779 | 0.957 |
| GBDT | 0.440 | 0.895 |
| Squeeze(MLP) | 0.328 | 0.378 |
| AE+AT-MLP | **0.267** | **0.272** |
| Vote | 0.437 | 0.851 |

Key findings:

- **Tree models are the most fragile.** Black-box search against RF reaches 78% evasion at ε = 0.1 and 96% at ε = 0.2, even though RF has the lowest false-positive rate.
- **Adversarial training plus an autoencoder guard is the most robust.** AE+AT-MLP has the best worst-case loss at both budgets, and its worst-case evasion barely changes as ε doubles.
- **The vote ensemble doesn't help under attack.** It inherits the weakness of its tree members (85% evasion at ε = 0.2).
- **Randomising which defence you deploy rarely pays off.** At the default *w* = 2, the Nash equilibrium puts all or almost all weight on AE+AT-MLP. A mixed strategy gives a small gain only when false alarms are very expensive (*w* = 5–10 at ε = 0.2). When false alarms dominate, the ensemble becomes the best choice because of its low FPR.
- **All adversarial records are valid.** No immutable feature changes, no monotonicity violations, and no out-of-range values for any attack.

## Tests

```bash
pytest
```

- [tests/test_constraints.py](tests/test_constraints.py): projection respects the threat model, repair produces valid records, categorical and content features stay immutable.
- [tests/test_game.py](tests/test_game.py): solvers checked on known games (rock-paper-scissors, dominated strategies, Stackelberg commitment advantage, fictitious play vs. LP agreement, double oracle recovering the full game).

## References

- Goodfellow et al., *Explaining and Harnessing Adversarial Examples*, 2015 (FGSM)
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, 2018 (PGD, adversarial training)
- Tramer et al., *On Adaptive Attacks to Adversarial Example Defenses*, 2020
- Andriushchenko et al., *Square Attack*, 2020
- Xu et al., *Feature Squeezing*, 2018
- Sheatsley et al., *Adversarial Examples for Network Intrusion Detection Systems*, 2021 (constrained attacks)
- Conitzer & Sandholm, *Computing the Optimal Strategy to Commit To*, 2006
- McMahan et al., *Planning in the Presence of Cost Functions Controlled by an Adversary*, 2003 (double oracle)
- Tavallaee et al., *A Detailed Analysis of the KDD CUP 99 Data Set*, 2009 (NSL-KDD)
