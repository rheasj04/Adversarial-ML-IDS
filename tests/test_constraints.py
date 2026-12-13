import numpy as np
import pandas as pd
import torch

from advids.data import COLUMNS, Constraints, Preprocessor


def _toy_frame(n=50, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 100, n) for c in COLUMNS[:41]})
    for c in [c for c in COLUMNS[:41] if c.endswith("rate")]:
        df[c] = np.round(rng.random(n), 2)
    df["protocol_type"] = rng.choice(["tcp", "udp", "icmp"], n)
    df["service"] = rng.choice(["http", "ftp", "smtp"], n)
    df["flag"] = rng.choice(["SF", "S0", "REJ"], n)
    return df


def test_projection_respects_threat_model():
    c = Constraints(mutable=np.array([True, True, False]), increase_only=np.array([True, False, False]))
    x0 = np.array([[0.5, 0.5, 0.5]], np.float32)
    x = c.project(np.array([[0.0, 0.9, 0.0]], np.float32), x0, eps=0.1)
    np.testing.assert_allclose(x, [[0.5, 0.6, 0.5]], atol=1e-6)
    xt = c.project(torch.tensor([[0.0, 0.9, 0.0]]), torch.from_numpy(x0), eps=0.1)
    np.testing.assert_allclose(xt.numpy(), x, atol=1e-6)


def test_repair_yields_valid_records():
    df = _toy_frame()
    prep = Preprocessor().fit(df)
    X0 = prep.transform(df)
    rng = np.random.default_rng(1)
    X_adv = prep.constraints.project(X0 + rng.uniform(-0.1, 0.1, X0.shape).astype(np.float32), X0, 0.1)
    Xr = prep.repair(X_adv, X0)
    v = prep.constraints.violations(Xr, X0)
    assert v == {"immutable_changed": 0.0, "monotone_violated": 0.0, "out_of_range": 0.0}
    raw = prep.inverse_numeric(Xr)
    is_rate = prep._is_rate
    np.testing.assert_allclose(raw[:, ~is_rate], np.round(raw[:, ~is_rate]), atol=1e-3)
    np.testing.assert_allclose(raw[:, is_rate], np.round(raw[:, is_rate], 2), atol=1e-4)


def test_categoricals_and_content_features_are_immutable():
    prep = Preprocessor().fit(_toy_frame())
    names = np.array(prep.feature_names)
    mut = set(names[prep.constraints.mutable])
    assert not any("=" in n for n in mut)            # one-hot protocol/service/flag
    assert {"num_root", "root_shell", "logged_in", "wrong_fragment"}.isdisjoint(mut)
    assert {"src_bytes", "count", "dst_host_srv_count"} <= mut
