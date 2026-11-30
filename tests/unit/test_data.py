from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uplift_lab.data import UpliftDataset, fetch_hillstrom, make_synthetic, prepare_hillstrom
from uplift_lab.data.hillstrom import HILLSTROM_FILENAME, load_hillstrom, sha256_file

RAW_CSV = (
    "recency,history_segment,history,mens,womens,zip_code,newbie,channel,segment,"
    "visit,conversion,spend\n"
    "10,2) $100 - $200,142.44,1,0,Surburban,0,Phone,Womens E-Mail,0,0,0\n"
    "6,3) $200 - $350,329.08,1,1,Rural,1,Web,No E-Mail,0,0,0\n"
    "7,2) $100 - $200,180.65,0,1,Surburban,1,Web,Womens E-Mail,0,0,0\n"
    "9,5) $500 - $750,675.83,1,0,Rural,1,Web,Mens E-Mail,1,1,29.99\n"
    "2,1) $0 - $100,45.34,1,0,Urban,0,Multichannel,No E-Mail,1,0,0\n"
)


def _fake_downloader(payload: bytes):  # type: ignore[no-untyped-def]
    calls: list[str] = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        dest.write_bytes(payload)

    return download, calls


class TestHillstromLoader:
    def test_prepare_encodes_arms_features_and_outcomes(self) -> None:
        raw = pd.read_csv(io.StringIO(RAW_CSV))
        ds = prepare_hillstrom(raw)
        assert ds.treatment.tolist() == [2, 0, 2, 1, 0]
        assert ds.treatment_names == ("No E-Mail", "Mens E-Mail", "Womens E-Mail")
        assert ds.X["zip_suburban"].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]
        assert ds.X["channel_multichannel"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
        assert ds.outcome("spend")[3] == pytest.approx(29.99)
        assert set(ds.segments["zip_code"]) == {"Suburban", "Rural", "Urban"}
        assert ds.propensity is not None
        assert np.allclose(ds.propensity.sum(axis=1), 1.0)
        assert "history_segment" not in ds.feature_names

    def test_prepare_rejects_missing_columns_and_unknown_arms(self) -> None:
        raw = pd.read_csv(io.StringIO(RAW_CSV))
        with pytest.raises(ValueError, match="missing columns"):
            prepare_hillstrom(raw.drop(columns=["spend"]))
        bad = raw.copy()
        bad.loc[0, "segment"] = "SMS"
        with pytest.raises(ValueError, match="unexpected segment"):
            prepare_hillstrom(bad)

    def test_fetch_verifies_checksum_and_caches(self, tmp_path: Path) -> None:
        payload = RAW_CSV.encode()
        digest = hashlib.sha256(payload).hexdigest()
        download, calls = _fake_downloader(payload)
        path = fetch_hillstrom(tmp_path, expected_sha256=digest, downloader=download)
        assert path.name == HILLSTROM_FILENAME
        assert sha256_file(path) == digest
        # Second call is served from the cache.
        fetch_hillstrom(tmp_path, expected_sha256=digest, downloader=download)
        assert len(calls) == 1

    def test_fetch_rejects_bad_checksum_and_leaves_no_partial_file(self, tmp_path: Path) -> None:
        download, _ = _fake_downloader(b"tampered")
        with pytest.raises(ValueError, match="checksum mismatch"):
            fetch_hillstrom(tmp_path, expected_sha256="0" * 64, downloader=download)
        assert list(tmp_path.iterdir()) == []

    def test_corrupted_cache_is_redownloaded(self, tmp_path: Path) -> None:
        payload = RAW_CSV.encode()
        digest = hashlib.sha256(payload).hexdigest()
        (tmp_path / HILLSTROM_FILENAME).write_bytes(b"corrupt")
        download, calls = _fake_downloader(payload)
        fetch_hillstrom(tmp_path, expected_sha256=digest, downloader=download)
        assert len(calls) == 1

    def test_load_uses_env_cache_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = RAW_CSV.encode()
        digest = hashlib.sha256(payload).hexdigest()
        monkeypatch.setenv("UPLIFT_LAB_CACHE", str(tmp_path))
        download, _ = _fake_downloader(payload)
        ds = load_hillstrom(expected_sha256=digest, downloader=download)
        assert ds.n_samples == 5
        assert ds.checksum == digest
        assert (tmp_path / HILLSTROM_FILENAME).exists()

    def test_default_downloader_refuses_non_http(self, tmp_path: Path) -> None:
        from uplift_lab.data.hillstrom import _urllib_download

        with pytest.raises(ValueError, match="non-HTTP"):
            _urllib_download("file:///etc/passwd", tmp_path / "x")


class TestSynthetic:
    @pytest.mark.parametrize("outcome", ["continuous", "binary", "revenue"])
    @pytest.mark.parametrize("k", [1, 2, 3])
    def test_shapes_and_ground_truth(self, outcome: str, k: int) -> None:
        ds = make_synthetic(500, n_treatments=k, outcome=outcome, seed=3)  # type: ignore[arg-type]
        assert ds.n_treatments == k
        assert ds.true_effects is not None
        assert ds.true_mean_outcomes is not None
        for name, effect in ds.true_effects.items():
            mu = ds.true_mean_outcomes[name]
            assert effect.shape == (500, k)
            assert mu.shape == (500, k + 1)
            assert np.allclose(effect, mu[:, 1:] - mu[:, [0]])
        assert set(np.unique(ds.treatment)) == set(range(k + 1))

    def test_effects_are_heterogeneous_with_harmful_region(self) -> None:
        ds = make_synthetic(5000, outcome="continuous", seed=0)
        assert ds.true_effects is not None
        tau = ds.true_effects["y"]
        assert tau.std(axis=0).min() > 0.3
        assert (tau < 0).mean() > 0.05  # sleeping dogs exist

    def test_seed_is_reproducible(self) -> None:
        a = make_synthetic(200, seed=5)
        b = make_synthetic(200, seed=5)
        assert np.array_equal(a.treatment, b.treatment)
        assert np.allclose(a.outcome("spend"), b.outcome("spend"))

    def test_rct_assignment_is_balanced_and_confounded_is_not(self) -> None:
        rct = make_synthetic(9000, seed=1)
        shares = np.bincount(rct.treatment) / rct.n_samples
        assert np.allclose(shares, 1 / 3, atol=0.02)
        conf = make_synthetic(9000, assignment="confounded", seed=1)
        x0 = conf.X["x0"].to_numpy()
        assert conf.propensity is not None
        assert conf.propensity.min() >= 0.05 / 1.2
        assert x0[conf.treatment > 0].mean() > x0[conf.treatment == 0].mean() + 0.2

    def test_spend_mean_matches_truth(self) -> None:
        ds = make_synthetic(40000, seed=2)
        assert ds.true_mean_outcomes is not None
        mu = ds.true_mean_outcomes["spend"]
        observed = ds.outcome("spend").mean()
        expected = mu[np.arange(ds.n_samples), ds.treatment].mean()
        assert observed == pytest.approx(expected, rel=0.05)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"n_treatments": 4}, "n_treatments"),
            ({"n_samples": 5}, "n_samples"),
            ({"outcome": "count"}, "unknown outcome"),
        ],
    )
    def test_invalid_arguments(self, kwargs: dict[str, object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            make_synthetic(**kwargs)  # type: ignore[arg-type]


class TestDataset:
    def test_split_is_stratified_and_disjoint(self) -> None:
        ds = make_synthetic(3000, seed=4)
        train, test = ds.train_test_split(0.3, seed=1)
        assert train.n_samples + test.n_samples == 3000
        for arm in range(3):
            share = (test.treatment == arm).sum() / (ds.treatment == arm).sum()
            assert share == pytest.approx(0.3, abs=0.01)
        assert test.true_effects is not None
        assert test.true_effects["spend"].shape[0] == test.n_samples

    def test_summary_and_outcome_errors(self) -> None:
        ds = make_synthetic(300, seed=4)
        summary = ds.summary()
        assert summary["n_samples"] == 300
        with pytest.raises(KeyError, match="unknown outcome"):
            ds.outcome("profit")
        with pytest.raises(ValueError, match="test_size"):
            ds.train_test_split(1.5)

    def test_validation(self) -> None:
        X = pd.DataFrame({"a": [1.0, 2.0]})
        with pytest.raises(ValueError, match="treatment"):
            UpliftDataset(X, np.array([0]), {}, ("c", "t"))
        with pytest.raises(ValueError, match="outcome"):
            UpliftDataset(X, np.array([0, 1]), {"y": np.zeros(3)}, ("c", "t"))
        with pytest.raises(ValueError, match="treatment names"):
            UpliftDataset(X, np.array([0, 1]), {}, ("c",))
        with pytest.raises(ValueError, match="segments"):
            UpliftDataset(X, np.array([0, 1]), {}, ("c", "t"), segments=pd.DataFrame({"g": [1]}))
