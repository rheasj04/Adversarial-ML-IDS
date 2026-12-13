"""Adversarial ML for network intrusion detection, with a game-theoretic defence layer.

    python main.py            # full run (~10-20 min on CPU)
    python main.py --quick    # smoke run (~2-4 min)
"""
import argparse

from advids.experiment import Config, run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="small, fast configuration")
    p.add_argument("--eps", type=float, help="L_inf budget in scaled feature units")
    p.add_argument("--fpr-weight", type=float, help="defender cost of a false alarm relative to a miss")
    p.add_argument("--out", default=None, help="output directory (default: results or results_quick)")
    p.add_argument("--data", default="data", help="where NSL-KDD is cached / downloaded")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    kw = {"data_dir": a.data, "seed": a.seed,
          "out_dir": a.out or ("results_quick" if a.quick else "results")}
    if a.eps is not None:
        kw["eps"] = a.eps
    if a.fpr_weight is not None:
        kw["fpr_weight"] = a.fpr_weight
    cfg = Config.quick(**kw) if a.quick else Config(**kw)
    run(cfg)


if __name__ == "__main__":
    main()
