# Results summary

Threat model: L∞ ε = 0.2 on mutable features only (increase-only for bytes/duration/counts), outputs snapped to valid NSL-KDD records.

## Clean performance (KDDTest+)

| Defender | Accuracy | F1 | Detection rate | FPR |
|---|---|---|---|---|
| MLP | 0.803 | 0.804 | 0.708 | 0.072 |
| AT-MLP | 0.809 | 0.812 | 0.726 | 0.081 |
| RF | 0.768 | 0.750 | 0.613 | 0.027 |
| GBDT | 0.787 | 0.775 | 0.646 | 0.028 |
| Squeeze(MLP) | 0.821 | 0.826 | 0.747 | 0.081 |
| AE+AT-MLP | 0.831 | 0.837 | 0.766 | 0.085 |
| Vote(AT-MLP,RF,GBDT) | 0.793 | 0.783 | 0.657 | 0.028 |

## Evasion rate under attack (fraction of malicious flows classified benign)

| Attack \ Defender | MLP | AT-MLP | RF | GBDT | Squeeze(MLP) | AE+AT-MLP | Vote(AT-MLP,RF,GBDT) |
|---|---|---|---|---|---|---|---|
| None | 0.292 | 0.271 | 0.385 | 0.357 | 0.249 | 0.229 | 0.346 |
| FGSM→MLP | 0.424 | 0.284 | 0.750 | 0.821 | 0.368 | 0.164 | 0.595 |
| PGD→MLP | 0.442 | 0.291 | 0.812 | 0.839 | 0.378 | 0.180 | 0.667 |
| PGD→AT-MLP | 0.371 | 0.323 | 0.535 | 0.564 | 0.326 | 0.249 | 0.462 |
| Adaptive→Squeeze | 0.444 | 0.291 | 0.806 | 0.841 | 0.376 | 0.187 | 0.667 |
| Adaptive→AE+AT | 0.370 | 0.313 | 0.513 | 0.505 | 0.323 | 0.271 | 0.433 |
| BlackBox→RF | 0.306 | 0.258 | 0.957 | 0.712 | 0.254 | 0.216 | 0.679 |
| BlackBox→GBDT | 0.303 | 0.228 | 0.660 | 0.895 | 0.253 | 0.181 | 0.559 |
| BlackBox→Vote | 0.306 | 0.273 | 0.956 | 0.893 | 0.257 | 0.228 | 0.851 |
| BlackBox→Squeeze | 0.356 | 0.243 | 0.770 | 0.770 | 0.356 | 0.201 | 0.635 |
| BlackBox→AE+AT | 0.360 | 0.305 | 0.497 | 0.448 | 0.296 | 0.272 | 0.416 |

## Attack success rate (among flows the defender caught before the attack)

| Attack \ Defender | MLP | AT-MLP | RF | GBDT | Squeeze(MLP) | AE+AT-MLP | Vote(AT-MLP,RF,GBDT) |
|---|---|---|---|---|---|---|---|
| FGSM→MLP | 0.187 | 0.028 | 0.594 | 0.724 | 0.158 | 0.013 | 0.382 |
| PGD→MLP | 0.211 | 0.036 | 0.694 | 0.751 | 0.171 | 0.013 | 0.493 |
| PGD→AT-MLP | 0.111 | 0.072 | 0.255 | 0.326 | 0.103 | 0.033 | 0.179 |
| Adaptive→Squeeze | 0.214 | 0.036 | 0.685 | 0.755 | 0.169 | 0.014 | 0.492 |
| Adaptive→AE+AT | 0.109 | 0.057 | 0.210 | 0.236 | 0.099 | 0.055 | 0.134 |
| BlackBox→RF | 0.023 | 0.001 | 0.931 | 0.562 | 0.012 | 0.001 | 0.515 |
| BlackBox→GBDT | 0.023 | 0.001 | 0.456 | 0.837 | 0.019 | 0.001 | 0.329 |
| BlackBox→Vote | 0.021 | 0.002 | 0.928 | 0.834 | 0.012 | 0.001 | 0.772 |
| BlackBox→Squeeze | 0.093 | 0.003 | 0.631 | 0.650 | 0.142 | 0.002 | 0.449 |
| BlackBox→AE+AT | 0.097 | 0.047 | 0.187 | 0.150 | 0.067 | 0.056 | 0.112 |

## Constraint validity of adversarial records

| Attack | immutable changed | monotone violated | out of range | mean L∞ |
|---|---|---|---|---|
| None | 0.000 | 0.000 | 0.000 | 0.000 |
| FGSM→MLP | 0.000 | 0.000 | 0.000 | 0.200 |
| PGD→MLP | 0.000 | 0.000 | 0.000 | 0.200 |
| PGD→AT-MLP | 0.000 | 0.000 | 0.000 | 0.198 |
| Adaptive→Squeeze | 0.000 | 0.000 | 0.000 | 0.200 |
| Adaptive→AE+AT | 0.000 | 0.000 | 0.000 | 0.196 |
| BlackBox→RF | 0.000 | 0.000 | 0.000 | 0.140 |
| BlackBox→GBDT | 0.000 | 0.000 | 0.000 | 0.158 |
| BlackBox→Vote | 0.000 | 0.000 | 0.000 | 0.137 |
| BlackBox→Squeeze | 0.000 | 0.000 | 0.000 | 0.161 |
| BlackBox→AE+AT | 0.000 | 0.000 | 0.000 | 0.155 |

## Game-theoretic analysis

Defender loss = evasion rate + 2.0 × FPR.

| Defender | Worst-case loss (pure) | Nash weight | Stackelberg weight |
|---|---|---|---|
| MLP | 0.587 | 0.00 | 0.00 |
| AT-MLP | 0.486 | 0.00 | 0.00 |
| RF | 1.011 | 0.00 | 0.00 |
| GBDT | 0.952 | 0.00 | 0.00 |
| Squeeze(MLP) | 0.539 | 0.00 | 0.00 |
| AE+AT-MLP | 0.441 | 1.00 | 0.95 |
| Vote(AT-MLP,RF,GBDT) | 0.907 | 0.00 | 0.05 |

- **Nash (minimax) value: 0.441** vs best single defence (AE+AT-MLP) 0.441.
- Nash attacker mix: BlackBox→AE+AT 1.00
- Fictitious play duality gap after 20k iterations: 0.0000.
- Strong Stackelberg equilibrium (with attack costs): attacker best-responds with **PGD→AT-MLP**, defender utility -0.423.

### Sensitivity to the cost of a false alarm (w)

| w | Nash value | Best pure (worst-case) | Gain from randomising | Equilibrium support |
|---|---|---|---|---|
| 0.0 | 0.272 | AE+AT-MLP (0.272) | 0.000 | AE+AT-MLP |
| 0.5 | 0.314 | AE+AT-MLP (0.314) | 0.000 | AE+AT-MLP |
| 1.0 | 0.357 | AE+AT-MLP (0.357) | 0.000 | AE+AT-MLP |
| 2.0 | 0.441 | AE+AT-MLP (0.441) | 0.000 | AE+AT-MLP |
| 5.0 | 0.683 | AE+AT-MLP (0.695) | 0.012 | AE+AT-MLP, Vote(AT-MLP,RF,GBDT) |
| 10.0 | 1.064 | AE+AT-MLP (1.118) | 0.054 | MLP, AE+AT-MLP, Vote(AT-MLP,RF,GBDT) |
| 20.0 | 1.411 | Vote(AT-MLP,RF,GBDT) (1.411) | 0.000 | Vote(AT-MLP,RF,GBDT) |

## Double oracle (MLP-only sub-game)

- Final defender set: MLP, AT-MLP, BR-MLP#1, BR-MLP#2
- Final attacker set: PGD→MLP, PGD→AT-MLP, EOT-PGD#1, EOT-PGD#2
- Equilibrium value 0.468; best pure defender worst-case 0.468
- Mix: BR-MLP#2 1.00

Figures: `figures/`.