# Results summary

Threat model: L∞ ε = 0.1 on mutable features only (increase-only for bytes/duration/counts), outputs snapped to valid NSL-KDD records.

## Clean performance (KDDTest+)

| Defender | Accuracy | F1 | Detection rate | FPR |
|---|---|---|---|---|
| MLP | 0.803 | 0.804 | 0.708 | 0.072 |
| AT-MLP | 0.805 | 0.807 | 0.718 | 0.079 |
| RF | 0.768 | 0.750 | 0.613 | 0.027 |
| GBDT | 0.787 | 0.775 | 0.646 | 0.028 |
| Squeeze(MLP) | 0.821 | 0.826 | 0.747 | 0.081 |
| AE+AT-MLP | 0.834 | 0.841 | 0.771 | 0.083 |
| Vote(AT-MLP,RF,GBDT) | 0.793 | 0.783 | 0.657 | 0.028 |

## Evasion rate under attack (fraction of malicious flows classified benign)

| Attack \ Defender | MLP | AT-MLP | RF | GBDT | Squeeze(MLP) | AE+AT-MLP | Vote(AT-MLP,RF,GBDT) |
|---|---|---|---|---|---|---|---|
| None | 0.292 | 0.282 | 0.385 | 0.357 | 0.249 | 0.223 | 0.346 |
| FGSM→MLP | 0.346 | 0.308 | 0.551 | 0.410 | 0.311 | 0.224 | 0.407 |
| PGD→MLP | 0.349 | 0.310 | 0.551 | 0.409 | 0.313 | 0.224 | 0.407 |
| PGD→AT-MLP | 0.336 | 0.319 | 0.467 | 0.397 | 0.301 | 0.239 | 0.400 |
| Adaptive→Squeeze | 0.349 | 0.310 | 0.550 | 0.409 | 0.314 | 0.223 | 0.407 |
| Adaptive→AE+AT | 0.336 | 0.315 | 0.481 | 0.400 | 0.300 | 0.263 | 0.403 |
| BlackBox→RF | 0.304 | 0.275 | 0.779 | 0.378 | 0.251 | 0.218 | 0.378 |
| BlackBox→GBDT | 0.303 | 0.274 | 0.549 | 0.440 | 0.248 | 0.214 | 0.406 |
| BlackBox→Vote | 0.306 | 0.283 | 0.778 | 0.438 | 0.259 | 0.222 | 0.437 |
| BlackBox→Squeeze | 0.329 | 0.274 | 0.540 | 0.391 | 0.328 | 0.218 | 0.388 |
| BlackBox→AE+AT | 0.329 | 0.303 | 0.462 | 0.380 | 0.270 | 0.267 | 0.378 |

## Attack success rate (among flows the defender caught before the attack)

| Attack \ Defender | MLP | AT-MLP | RF | GBDT | Squeeze(MLP) | AE+AT-MLP | Vote(AT-MLP,RF,GBDT) |
|---|---|---|---|---|---|---|---|
| FGSM→MLP | 0.076 | 0.036 | 0.270 | 0.089 | 0.083 | 0.022 | 0.095 |
| PGD→MLP | 0.080 | 0.039 | 0.271 | 0.087 | 0.085 | 0.024 | 0.095 |
| PGD→AT-MLP | 0.062 | 0.052 | 0.153 | 0.065 | 0.071 | 0.028 | 0.084 |
| Adaptive→Squeeze | 0.080 | 0.039 | 0.268 | 0.087 | 0.086 | 0.024 | 0.094 |
| Adaptive→AE+AT | 0.062 | 0.046 | 0.158 | 0.069 | 0.069 | 0.052 | 0.088 |
| BlackBox→RF | 0.019 | 0.001 | 0.640 | 0.047 | 0.015 | 0.001 | 0.057 |
| BlackBox→GBDT | 0.017 | 0.001 | 0.269 | 0.130 | 0.013 | 0.002 | 0.092 |
| BlackBox→Vote | 0.020 | 0.002 | 0.639 | 0.126 | 0.015 | 0.002 | 0.139 |
| BlackBox→Squeeze | 0.052 | 0.006 | 0.254 | 0.073 | 0.105 | 0.005 | 0.075 |
| BlackBox→AE+AT | 0.053 | 0.032 | 0.141 | 0.050 | 0.037 | 0.057 | 0.058 |

## Constraint validity of adversarial records

| Attack | immutable changed | monotone violated | out of range | mean L∞ |
|---|---|---|---|---|
| None | 0.000 | 0.000 | 0.000 | 0.000 |
| FGSM→MLP | 0.000 | 0.000 | 0.000 | 0.104 |
| PGD→MLP | 0.000 | 0.000 | 0.000 | 0.104 |
| PGD→AT-MLP | 0.000 | 0.000 | 0.000 | 0.103 |
| Adaptive→Squeeze | 0.000 | 0.000 | 0.000 | 0.104 |
| Adaptive→AE+AT | 0.000 | 0.000 | 0.000 | 0.103 |
| BlackBox→RF | 0.000 | 0.000 | 0.000 | 0.073 |
| BlackBox→GBDT | 0.000 | 0.000 | 0.000 | 0.081 |
| BlackBox→Vote | 0.000 | 0.000 | 0.000 | 0.071 |
| BlackBox→Squeeze | 0.000 | 0.000 | 0.000 | 0.084 |
| BlackBox→AE+AT | 0.000 | 0.000 | 0.000 | 0.082 |

## Game-theoretic analysis

Defender loss = evasion rate + 2.0 × FPR.

| Defender | Worst-case loss (pure) | Nash weight | Stackelberg weight |
|---|---|---|---|
| MLP | 0.492 | 0.00 | 0.00 |
| AT-MLP | 0.478 | 0.00 | 0.05 |
| RF | 0.833 | 0.00 | 0.00 |
| GBDT | 0.497 | 0.00 | 0.00 |
| Squeeze(MLP) | 0.490 | 0.12 | 0.00 |
| AE+AT-MLP | 0.433 | 0.88 | 0.95 |
| Vote(AT-MLP,RF,GBDT) | 0.493 | 0.00 | 0.00 |

- **Nash (minimax) value: 0.433** vs best single defence (AE+AT-MLP) 0.433.
- Nash attacker mix: Adaptive→AE+AT 0.04, BlackBox→AE+AT 0.96
- Fictitious play duality gap after 20k iterations: 0.0000.
- Strong Stackelberg equilibrium (with attack costs): attacker best-responds with **None**, defender utility -0.391.

### Sensitivity to the cost of a false alarm (w)

| w | Nash value | Best pure (worst-case) | Gain from randomising | Equilibrium support |
|---|---|---|---|---|
| 0.0 | 0.267 | AE+AT-MLP (0.267) | 0.000 | AE+AT-MLP |
| 0.5 | 0.308 | AE+AT-MLP (0.308) | 0.000 | AE+AT-MLP |
| 1.0 | 0.350 | AE+AT-MLP (0.350) | 0.000 | AE+AT-MLP |
| 2.0 | 0.433 | AE+AT-MLP (0.433) | 0.000 | Squeeze(MLP), AE+AT-MLP |
| 5.0 | 0.577 | Vote(AT-MLP,RF,GBDT) (0.577) | 0.000 | Vote(AT-MLP,RF,GBDT) |
| 10.0 | 0.717 | Vote(AT-MLP,RF,GBDT) (0.717) | 0.000 | Vote(AT-MLP,RF,GBDT) |
| 20.0 | 0.998 | Vote(AT-MLP,RF,GBDT) (0.998) | 0.000 | Vote(AT-MLP,RF,GBDT) |

## Double oracle (MLP-only sub-game)

- Final defender set: MLP, AT-MLP, BR-MLP#1, BR-MLP#2
- Final attacker set: PGD→MLP, PGD→AT-MLP, EOT-PGD#1, EOT-PGD#2
- Equilibrium value 0.470; best pure defender worst-case 0.470
- Mix: MLP 0.04, AT-MLP 0.19, BR-MLP#1 0.78

Figures: `figures/`.