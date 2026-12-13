"""NSL-KDD loading, preprocessing and domain (realizability) constraints.

The adversary in a network IDS controls only *malicious* flows and cannot
change arbitrary features: perturbing ``protocol_type`` or ``num_root`` would
break the attack itself. Following the constrained-attack line of work
(e.g. Sheatsley et al. 2021; Ennaji et al. 2024; the 2024 TNSM constraint
paper), each feature gets an explicit threat-model annotation:

* **immutable**  - intrinsic/content features that encode the attack's function
  (protocol, service, flag, login/root/shell/file-access counters, ...).
* **mutable**    - features the attacker can shape with padding, delays and
  decoy connections: ``duration``, byte counts, and the 2-second time-window
  and 100-connection host-window traffic statistics.
* **increase-only** - padding and delays can only *add* bytes / time, and decoy
  connections can only *add* to connection counts.

Values must also stay in the observed train range, counts must be integers and
rates must be multiples of 0.01 - :meth:`Preprocessor.repair` maps any feature
vector back onto that lattice so attacks are evaluated on realizable records.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NSL_KDD_URLS = {
    "train": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "test": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [c for c in COLUMNS[:41] if c not in CATEGORICAL]
RATES = [c for c in NUMERIC if c.endswith("rate")]

# Attacker-controllable features (traffic shaping / padding / decoy flows).
MUTABLE = {
    "duration", "src_bytes", "dst_bytes",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
}
INCREASE_ONLY = {
    "duration", "src_bytes", "dst_bytes",
    "count", "srv_count", "dst_host_count", "dst_host_srv_count",
}

ATTACK_CATEGORY = {
    **dict.fromkeys(["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
                     "udpstorm", "processtable", "worm", "mailbomb"], "DoS"),
    **dict.fromkeys(["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"], "Probe"),
    **dict.fromkeys(["guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
                     "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
                     "httptunnel", "sendmail", "named"], "R2L"),
    **dict.fromkeys(["buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack",
                     "xterm", "ps"], "U2R"),
}


def download_nsl_kdd(data_dir: str | Path = "data") -> dict[str, Path]:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, url in NSL_KDD_URLS.items():
        path = data_dir / f"KDD{split.capitalize()}+.txt"
        if not path.exists():
            print(f"[data] downloading NSL-KDD {split} -> {path}")
            urllib.request.urlretrieve(url, path)
        paths[split] = path
    return paths


def load_raw(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = download_nsl_kdd(data_dir)
    train = pd.read_csv(paths["train"], header=None, names=COLUMNS)
    test = pd.read_csv(paths["test"], header=None, names=COLUMNS)
    for df in (train, test):
        df["y"] = (df["label"] != "normal").astype(np.int64)
        df["category"] = df["label"].map(ATTACK_CATEGORY).fillna("Normal")
    return train, test


@dataclass
class Constraints:
    """Per-feature threat model in the *scaled* [0, 1] space."""

    mutable: np.ndarray        # bool (d,)
    increase_only: np.ndarray  # bool (d,)

    def project(self, x_adv, x0, eps: float):
        """Project onto {L_inf ball} ∩ {mutable mask} ∩ {monotone} ∩ [0,1].

        Works for numpy arrays and torch tensors alike.
        """
        import torch

        if isinstance(x_adv, torch.Tensor):
            mut = torch.as_tensor(self.mutable, device=x_adv.device)
            inc = torch.as_tensor(self.increase_only, device=x_adv.device)
            delta = torch.clamp(x_adv - x0, -eps, eps) * mut
            x = x0 + delta
            x = torch.where(inc, torch.maximum(x, x0), x)
            return torch.clamp(x, 0.0, 1.0)
        delta = np.clip(x_adv - x0, -eps, eps) * self.mutable
        x = x0 + delta
        x = np.where(self.increase_only, np.maximum(x, x0), x)
        return np.clip(x, 0.0, 1.0)

    def violations(self, x_adv: np.ndarray, x0: np.ndarray, tol: float = 1e-6) -> dict:
        changed = np.abs(x_adv - x0) > tol
        return {
            "immutable_changed": float(np.mean(np.any(changed[:, ~self.mutable], axis=1))),
            "monotone_violated": float(np.mean(np.any(
                (x_adv < x0 - tol)[:, self.increase_only], axis=1))),
            "out_of_range": float(np.mean(np.any((x_adv < -tol) | (x_adv > 1 + tol), axis=1))),
        }


class Preprocessor:
    """One-hot categoricals; log1p + min-max for counts; min-max for rates."""

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.categories = {c: sorted(df[c].unique()) for c in CATEGORICAL}
        num = self._log(df[NUMERIC].astype(float))
        self.lo = num.min().values
        self.hi = num.max().values
        self.span = np.where(self.hi - self.lo > 0, self.hi - self.lo, 1.0)
        self.feature_names = NUMERIC + [f"{c}={v}" for c in CATEGORICAL for v in self.categories[c]]
        self.n_num = len(NUMERIC)
        is_rate = np.array([c in RATES for c in NUMERIC])
        self._is_rate = is_rate
        mut = np.array([c in MUTABLE for c in NUMERIC] + [False] * (len(self.feature_names) - self.n_num))
        inc = np.array([c in INCREASE_ONLY for c in NUMERIC] + [False] * (len(self.feature_names) - self.n_num))
        self.constraints = Constraints(mutable=mut, increase_only=inc)
        return self

    @staticmethod
    def _log(num: pd.DataFrame) -> pd.DataFrame:
        num = num.copy()
        for c in NUMERIC:
            if c not in RATES:
                num[c] = np.log1p(num[c])
        return num

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        num = self._log(df[NUMERIC].astype(float)).values
        num = np.clip((num - self.lo) / self.span, 0.0, 1.0)
        onehots = []
        for c in CATEGORICAL:
            cats = self.categories[c]
            idx = {v: i for i, v in enumerate(cats)}
            m = np.zeros((len(df), len(cats)))
            cols = df[c].map(idx)
            ok = cols.notna().values
            m[np.where(ok)[0], cols[ok].astype(int).values] = 1.0
            onehots.append(m)
        return np.hstack([num] + onehots).astype(np.float32)

    def inverse_numeric(self, X: np.ndarray) -> np.ndarray:
        raw = X[:, : self.n_num] * self.span + self.lo
        raw[:, ~self._is_rate] = np.expm1(raw[:, ~self._is_rate])
        return raw

    def repair(self, X_adv: np.ndarray, X0: np.ndarray) -> np.ndarray:
        """Snap to the realizable lattice: integer counts, 0.01-step rates.

        Rounding can move a value by less than one lattice step, so after repair
        the L_inf budget holds up to that quantisation; immutable and monotone
        constraints hold exactly.
        """
        X = X_adv.copy()
        raw = self.inverse_numeric(X)
        raw[:, ~self._is_rate] = np.round(np.maximum(raw[:, ~self._is_rate], 0))
        raw[:, self._is_rate] = np.round(np.clip(raw[:, self._is_rate], 0, 1), 2)
        num = raw.copy()
        num[:, ~self._is_rate] = np.log1p(num[:, ~self._is_rate])
        X[:, : self.n_num] = np.clip((num - self.lo) / self.span, 0.0, 1.0)
        c = self.constraints
        X = np.where(c.mutable, X, X0)
        X = np.where(c.increase_only, np.maximum(X, X0), X)
        return X.astype(np.float32)


@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    cat_test: np.ndarray
    prep: Preprocessor

    @property
    def constraints(self) -> Constraints:
        return self.prep.constraints


def load_nsl_kdd(data_dir: str | Path = "data", val_frac: float = 0.2, seed: int = 0) -> Dataset:
    train, test = load_raw(data_dir)
    prep = Preprocessor().fit(train)
    X = prep.transform(train)
    y = train["y"].values
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = int(val_frac * len(X))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    return Dataset(
        X_train=X[tr_idx], y_train=y[tr_idx], X_val=X[val_idx], y_val=y[val_idx],
        X_test=prep.transform(test), y_test=test["y"].values,
        cat_test=test["category"].values, prep=prep,
    )
