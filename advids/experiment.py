"""End-to-end experiment: train detectors -> run constrained attacks -> build
the empirical attacker/defender game -> solve it -> double oracle."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from . import attacks as atk
from . import game, plots
from .data import load_nsl_kdd
from .defenses import AEGuard, Ensemble, FeatureSqueezing, Single
from .models import Autoencoder, TorchMLP, gradient_boosting, margin, random_forest


@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "results"
    eps: float = 0.1             # L_inf budget in scaled units (10% of feature range)
    epochs: int = 8
    pgd_steps: int = 30
    n_attack: int = 3000         # malicious test flows attacked
    bb_iters: int = 150
    fpr_weight: float = 2.0      # defender cost of 1 false alarm relative to 1 miss
    fpr_budget: float = 0.01     # extra FPR allowed for detector-style defences
    sweep_eps: tuple = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
    n_sweep: int = 1000
    fpr_weights: tuple = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    do_iters: int = 4
    do_epochs: int = 5
    n_do_train: int = 8000       # malicious train flows attacked per DO attack strategy
    seed: int = 0

    @classmethod
    def quick(cls, **kw):
        base = dict(epochs=3, pgd_steps=15, n_attack=800, bb_iters=50, n_sweep=400,
                    do_iters=2, do_epochs=2, n_do_train=3000,
                    sweep_eps=(0.0, 0.05, 0.1, 0.2))
        base.update(kw)
        return cls(**base)


# Attacker's per-strategy effort cost (in units of evasion rate), used only in
# the general-sum Stackelberg game: white-box gradient access and many-query
# black-box attacks are more expensive / risky than replaying traffic.
ATTACK_COST = {"None": 0.0, "FGSM": 0.01, "PGD": 0.02, "Adaptive": 0.04, "BlackBox": 0.05}


def _cost(name: str) -> float:
    return next(v for k, v in ATTACK_COST.items() if name.startswith(k))


def _repair_aware(prep):
    """Attack wrappers that select iterates on realizable (repaired) records."""
    def pgd_r(*a, **k):
        return atk.pgd(*a, repair=prep.repair, **k)

    def rs_r(*a, **k):
        return atk.random_search(*a, repair=prep.repair, **k)
    return pgd_r, rs_r


def evasion(defender, X) -> float:
    return float(np.mean(defender.predict(X) == 0))


def run(cfg: Config) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("== 1. Data")
    ds = load_nsl_kdd(cfg.data_dir, seed=cfg.seed)
    C, prep = ds.constraints, ds.prep
    print(f"  train={len(ds.X_train)} val={len(ds.X_val)} test={len(ds.X_test)} "
          f"features={ds.X_train.shape[1]} mutable={int(C.mutable.sum())} "
          f"increase-only={int(C.increase_only.sum())}")

    print("== 2. Detectors")
    std = TorchMLP("MLP", epochs=cfg.epochs, seed=cfg.seed).fit(ds.X_train, ds.y_train)
    at = TorchMLP("AT-MLP", epochs=cfg.epochs, adv_eps=cfg.eps, constraints=C,
                  seed=cfg.seed).fit(ds.X_train, ds.y_train)
    rf = random_forest(cfg.seed).fit(ds.X_train, ds.y_train)
    gb = gradient_boosting(cfg.seed).fit(ds.X_train, ds.y_train)
    ae = Autoencoder(seed=cfg.seed).fit(ds.X_train[ds.y_train == 0])
    benign_val = ds.X_val[ds.y_val == 0]
    squeeze = FeatureSqueezing(std, prep.n_num).calibrate(benign_val, cfg.fpr_budget)
    aeguard = AEGuard(at, ae).calibrate(benign_val, cfg.fpr_budget)
    vote = Ensemble([at, rf, gb])
    defenders = [Single(std), Single(at), Single(rf), Single(gb), squeeze, aeguard, vote]
    dnames = [d.name for d in defenders]

    clean = {}
    X_ben_test = ds.X_test[ds.y_test == 0]
    for d in defenders:
        pred = d.predict(ds.X_test)
        clean[d.name] = {
            "accuracy": float(accuracy_score(ds.y_test, pred)),
            "f1": float(f1_score(ds.y_test, pred)),
            "detection_rate": float(pred[ds.y_test == 1].mean()),
            "fpr": float(d.predict(X_ben_test).mean()),
        }
        print(f"  {d.name:24s} acc={clean[d.name]['accuracy']:.3f} f1={clean[d.name]['f1']:.3f} "
              f"DR={clean[d.name]['detection_rate']:.3f} FPR={clean[d.name]['fpr']:.3f}")

    print("== 3. Constrained attacks")
    mal_idx = rng.choice(np.where(ds.y_test == 1)[0], size=min(cfg.n_attack, int(ds.y_test.sum())),
                         replace=False)
    X0 = ds.X_test[mal_idx]
    E, s = cfg.eps, cfg.pgd_steps
    pgd_r, rs_r = _repair_aware(prep)
    recipes = {
        "None": lambda: X0.copy(),
        "FGSM→MLP": lambda: atk.fgsm(lambda x: margin(std.logits(x)), X0, C, E),
        "PGD→MLP": lambda: pgd_r(lambda x: margin(std.logits(x)), X0, C, E, s),
        "PGD→AT-MLP": lambda: pgd_r(lambda x: margin(at.logits(x)), X0, C, E, s),
        "Adaptive→Squeeze": lambda: pgd_r(squeeze.adaptive_objective(), X0, C, E, s),
        "Adaptive→AE+AT": lambda: pgd_r(aeguard.adaptive_objective(), X0, C, E, s),
        "BlackBox→RF": lambda: rs_r(rf.predict_proba, X0, C, E, cfg.bb_iters, seed=cfg.seed),
        "BlackBox→GBDT": lambda: rs_r(gb.predict_proba, X0, C, E, cfg.bb_iters, seed=cfg.seed),
        "BlackBox→Vote": lambda: rs_r(vote.score, X0, C, E, cfg.bb_iters, seed=cfg.seed),
        "BlackBox→Squeeze": lambda: rs_r(squeeze.score, X0, C, E, cfg.bb_iters, seed=cfg.seed),
        "BlackBox→AE+AT": lambda: rs_r(aeguard.score, X0, C, E, cfg.bb_iters, seed=cfg.seed),
    }
    adv, validity = {}, {}
    for name, fn in recipes.items():
        t = time.time()
        Xa = prep.repair(fn(), X0)
        adv[name] = Xa
        validity[name] = C.violations(Xa, X0)
        validity[name]["mean_linf"] = float(np.abs(Xa - X0).max(1).mean())
        print(f"  {name:18s} {time.time() - t:6.1f}s  violations={validity[name]}")
    anames = list(adv)

    Ev = np.array([[evasion(d, adv[a]) for d in defenders] for a in anames])
    fpr = np.array([clean[d]["fpr"] for d in dnames])
    # attack success rate: among flows each defender caught un-attacked, share that now evade
    caught = [d.predict(X0) == 1 for d in defenders]
    ASR = np.array([[float(np.mean(d.predict(adv[a])[c] == 0)) if c.any() else 0.0
                     for d, c in zip(defenders, caught)] for a in anames])
    print("\n  Evasion rate (rows=attacks, cols=defenders):")
    print("  " + " " * 18 + "".join(f"{n[:11]:>12s}" for n in dnames))
    for a, row in zip(anames, Ev):
        print(f"  {a:18s}" + "".join(f"{v:12.3f}" for v in row))

    print("== 4. Game")
    L = Ev + cfg.fpr_weight * fpr[None, :]               # defender loss
    zs = game.solve_zero_sum(L)
    p_fp, q_fp, gaps = game.fictitious_play(L, iters=20000)
    worst_pure = L.max(0)
    best_pure = int(np.argmin(worst_pure))
    costs = np.array([_cost(a) for a in anames])
    sse = game.strong_stackelberg(Ud=-L, Ua=Ev - costs[:, None])
    print(f"  Nash value (defender loss) = {zs.value:.4f}  |  best pure defence "
          f"{dnames[best_pure]} worst-case = {worst_pure[best_pure]:.4f}")
    print("  Nash defender mix: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(dnames, zs.defender) if w > 1e-3))
    print("  Nash attacker mix: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(anames, zs.attacker) if w > 1e-3))
    print(f"  Fictitious play final gap = {gaps[-1]:.4f}")
    print(f"  Stackelberg: defender utility={sse.defender_utility:.4f}, attacker responds with "
          f"{anames[sse.attacker_response]}; mix: " +
          ", ".join(f"{n}={w:.2f}" for n, w in zip(dnames, sse.defender) if w > 1e-3))

    # How does the equilibrium change with the price of a false alarm?
    w_sweep = []
    for w in cfg.fpr_weights:
        Lw = Ev + w * fpr[None, :]
        zw = game.solve_zero_sum(Lw)
        wp = Lw.max(0)
        w_sweep.append({"w": w, "nash_value": zw.value, "best_pure_value": float(wp.min()),
                        "best_pure": dnames[int(np.argmin(wp))], "defender": zw.defender.tolist(),
                        "support": [dnames[i] for i in np.where(zw.defender > 1e-3)[0]]})
        print(f"  w={w:5.1f}: Nash={zw.value:.4f} best-pure={wp.min():.4f} ({dnames[int(np.argmin(wp))]}) "
              f"support={w_sweep[-1]['support']}")

    print("== 5. Epsilon sweep")
    sub = X0[: cfg.n_sweep]
    sweep = {k: [] for k in ["PGD→MLP on MLP", "PGD→MLP on AT-MLP (transfer)", "PGD→MLP on RF (transfer)",
                             "PGD→AT-MLP on AT-MLP", "BlackBox→RF on RF"]}
    for e in cfg.sweep_eps:
        a1 = prep.repair(pgd_r(lambda x: margin(std.logits(x)), sub, C, e, s), sub) if e > 0 else sub
        a2 = prep.repair(pgd_r(lambda x: margin(at.logits(x)), sub, C, e, s), sub) if e > 0 else sub
        a3 = prep.repair(rs_r(rf.predict_proba, sub, C, e, cfg.bb_iters), sub) if e > 0 else sub
        sweep["PGD→MLP on MLP"].append(evasion(Single(std), a1))
        sweep["PGD→MLP on AT-MLP (transfer)"].append(evasion(Single(at), a1))
        sweep["PGD→MLP on RF (transfer)"].append(evasion(Single(rf), a1))
        sweep["PGD→AT-MLP on AT-MLP"].append(evasion(Single(at), a2))
        sweep["BlackBox→RF on RF"].append(evasion(Single(rf), a3))
        print(f"  eps={e:.2f} " + " ".join(f"{v[-1]:.3f}" for v in sweep.values()))

    print("== 6. Double oracle (differentiable sub-game)")
    do_res = run_double_oracle(cfg, ds, std, at, rng)

    results = {
        "config": asdict(cfg),
        "clean": clean,
        "attacks": anames,
        "defenders": dnames,
        "evasion": Ev.tolist(),
        "attack_success_rate": ASR.tolist(),
        "fpr_weight_sweep": w_sweep,
        "fpr": fpr.tolist(),
        "loss_matrix": L.tolist(),
        "validity": validity,
        "nash": {"value": zs.value, "defender": zs.defender.tolist(), "attacker": zs.attacker.tolist(),
                 "worst_case_pure": worst_pure.tolist(), "best_pure": dnames[best_pure]},
        "fictitious_play": {"defender": q_fp.tolist(), "attacker": p_fp.tolist(), "final_gap": gaps[-1]},
        "stackelberg": {"defender": sse.defender.tolist(), "attacker_response": anames[sse.attacker_response],
                        "defender_utility": sse.defender_utility, "attacker_utility": sse.attacker_utility,
                        "attack_costs": costs.tolist()},
        "sweep": {"eps": list(cfg.sweep_eps), "curves": sweep},
        "double_oracle": do_res,
        "runtime_sec": time.time() - t0,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plots.make_all(results, out / "figures")
    write_summary(results, out / "summary.md")
    print(f"\nDone in {results['runtime_sec']:.0f}s. Results in {out.resolve()}")
    return results


def run_double_oracle(cfg: Config, ds, std, at, rng) -> dict:
    """Double oracle over *differentiable* detectors so both oracles are
    genuine best responses:

    * attacker oracle: EOT-PGD against the defender's current mixture q
      (minimise the q-weighted, CW-clipped margin of all deployed MLPs);
    * defender oracle: fine-tune (from AT-MLP) an MLP on clean data plus
      adversarial malicious flows drawn from the attacker's current mixture p,
      with online constrained PGD. Oracles are approximate, so the bounds
      are empirical, not certified.

    Payoff = evasion on held-out malicious *test* flows + fpr_weight * FPR.
    """
    C, prep = ds.constraints, ds.prep
    pgd_r, _ = _repair_aware(prep)
    tr_mal = ds.X_train[ds.y_train == 1]
    Xtr0 = tr_mal[rng.choice(len(tr_mal), size=min(cfg.n_do_train, len(tr_mal)), replace=False)]
    te_idx = rng.choice(np.where(ds.y_test == 1)[0], size=min(cfg.n_attack, int(ds.y_test.sum())), replace=False)
    Xte0 = ds.X_test[te_idx]
    X_ben_test = ds.X_test[ds.y_test == 0]

    defs = [std, at]
    att_names = []
    adv_tr, adv_te = [], []
    fpr_cache = {}

    def fpr_of(j):
        if j not in fpr_cache:
            fpr_cache[j] = float(defs[j].predict(X_ben_test).mean())
        return fpr_cache[j]

    def add_attack(weights, name):
        members = [(w, defs[j]) for j, w in enumerate(weights) if w > 1e-3]

        def obj(x):
            return sum(w * torch.clamp(margin(m.logits(x)), min=-2.0) for w, m in members)

        adv_tr.append(prep.repair(pgd_r(obj, Xtr0, C, cfg.eps, cfg.pgd_steps), Xtr0))
        adv_te.append(prep.repair(pgd_r(obj, Xte0, C, cfg.eps, cfg.pgd_steps), Xte0))
        att_names.append(name)
        return len(adv_te) - 1

    add_attack([1.0, 0.0], "PGD→MLP")
    add_attack([0.0, 1.0], "PGD→AT-MLP")

    def payoff(a, d):
        return float(np.mean(defs[d].predict(adv_te[a]) == 0)) + cfg.fpr_weight * fpr_of(d)

    def attacker_oracle(q):
        return add_attack(q, f"EOT-PGD#{len(att_names) - 1}")

    def defender_oracle(p):
        n = len(Xtr0)
        pool = np.concatenate([adv_tr[a][rng.choice(n, size=max(1, int(round(w * n))), replace=True)]
                               for a, w in enumerate(p) if w > 1e-3])
        # warm-start from the AT-MLP and keep online constrained PGD on, so the
        # oracle is at least as strong as the incumbent robust model
        m = TorchMLP(f"BR-MLP#{len(defs) - 1}", epochs=cfg.do_epochs, adv_eps=cfg.eps, constraints=C,
                     lr=3e-4, seed=cfg.seed + len(defs))
        m.fit(ds.X_train, ds.y_train, extra_adv=pool, init_from=at)
        defs.append(m)
        return len(defs) - 1

    sol, log, L = game.double_oracle(payoff, attacker_oracle, defender_oracle, n_att=2, n_def=2,
                                     max_iters=cfg.do_iters, min_iters=2)
    dnames = [d.name for d in defs]
    worst = L.max(0)
    print("  DO defender mix: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(dnames, sol.defender) if w > 1e-3))
    print(f"  DO value={sol.value:.4f}; AT-MLP worst-case in final game={worst[1]:.4f}; "
          f"best pure={dnames[int(np.argmin(worst))]} {worst.min():.4f}")
    return {
        "defenders": dnames, "attacks": att_names, "loss_matrix": L.tolist(),
        "value": sol.value, "defender": sol.defender.tolist(), "attacker": sol.attacker.tolist(),
        "worst_case_pure": worst.tolist(),
        "log": {"values": log.values, "attacker_br": log.attacker_br, "defender_br": log.defender_br},
    }


def write_summary(r: dict, path: Path):
    dn, an = r["defenders"], r["attacks"]
    lines = ["# Results summary", "",
             f"Threat model: L∞ ε = {r['config']['eps']} on mutable features only "
             f"(increase-only for bytes/duration/counts), outputs snapped to valid NSL-KDD records.", "",
             "## Clean performance (KDDTest+)", "",
             "| Defender | Accuracy | F1 | Detection rate | FPR |", "|---|---|---|---|---|"]
    for d in dn:
        c = r["clean"][d]
        lines.append(f"| {d} | {c['accuracy']:.3f} | {c['f1']:.3f} | {c['detection_rate']:.3f} | {c['fpr']:.3f} |")
    lines += ["", "## Evasion rate under attack (fraction of malicious flows classified benign)", "",
              "| Attack \\ Defender | " + " | ".join(dn) + " |", "|---" * (len(dn) + 1) + "|"]
    for a, row in zip(an, r["evasion"]):
        lines.append(f"| {a} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    lines += ["", "## Attack success rate (among flows the defender caught before the attack)", "",
              "| Attack \\ Defender | " + " | ".join(dn) + " |", "|---" * (len(dn) + 1) + "|"]
    for a, row in zip(an[1:], r["attack_success_rate"][1:]):
        lines.append(f"| {a} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    lines += ["", "## Constraint validity of adversarial records", "",
              "| Attack | immutable changed | monotone violated | out of range | mean L∞ |", "|---|---|---|---|---|"]
    for a in an:
        v = r["validity"][a]
        lines.append(f"| {a} | {v['immutable_changed']:.3f} | {v['monotone_violated']:.3f} | "
                     f"{v['out_of_range']:.3f} | {v['mean_linf']:.3f} |")
    n = r["nash"]
    lines += ["", "## Game-theoretic analysis", "",
              f"Defender loss = evasion rate + {r['config']['fpr_weight']} × FPR.", "",
              "| Defender | Worst-case loss (pure) | Nash weight | Stackelberg weight |", "|---|---|---|---|"]
    for i, d in enumerate(dn):
        lines.append(f"| {d} | {n['worst_case_pure'][i]:.3f} | {n['defender'][i]:.2f} | "
                     f"{r['stackelberg']['defender'][i]:.2f} |")
    lines += ["", f"- **Nash (minimax) value: {n['value']:.3f}** vs best single defence "
              f"({n['best_pure']}) {min(n['worst_case_pure']):.3f}.",
              "- Nash attacker mix: " + ", ".join(f"{a} {w:.2f}" for a, w in zip(an, n["attacker"]) if w > 1e-3),
              f"- Fictitious play duality gap after 20k iterations: {r['fictitious_play']['final_gap']:.4f}.",
              f"- Strong Stackelberg equilibrium (with attack costs): attacker best-responds with "
              f"**{r['stackelberg']['attacker_response']}**, defender utility {r['stackelberg']['defender_utility']:.3f}.",
              ""]
    lines += ["### Sensitivity to the cost of a false alarm (w)", "",
              "| w | Nash value | Best pure (worst-case) | Gain from randomising | Equilibrium support |",
              "|---|---|---|---|---|"]
    for e in r["fpr_weight_sweep"]:
        lines.append(f"| {e['w']} | {e['nash_value']:.3f} | {e['best_pure']} ({e['best_pure_value']:.3f}) | "
                     f"{e['best_pure_value'] - e['nash_value']:.3f} | {', '.join(e['support'])} |")
    lines.append("")
    do = r["double_oracle"]
    lines += ["## Double oracle (MLP-only sub-game)", "",
              f"- Final defender set: {', '.join(do['defenders'])}",
              f"- Final attacker set: {', '.join(do['attacks'])}",
              f"- Equilibrium value {do['value']:.3f}; best pure defender worst-case {min(do['worst_case_pure']):.3f}",
              "- Mix: " + ", ".join(f"{d} {w:.2f}" for d, w in zip(do["defenders"], do["defender"]) if w > 1e-3),
              "", "Figures: `figures/`."]
    path.write_text("\n".join(lines), encoding="utf-8")
