"""Loader for the Kevin Hillstrom MineThatData e-mail analytics dataset.

The dataset (64,000 customers, March 2008) records a randomised e-mail test with two
treatments (a men's merchandise e-mail and a women's merchandise e-mail) and a
no-e-mail control, with visit, conversion and spend outcomes in the following two weeks.

Licensing: the file is published by Kevin Hillstrom on minethatdata.com for the 2008
"MineThatData E-Mail Analytics and Data Mining Challenge" without an explicit licence.
This package therefore never redistributes it: the loader downloads it from the original
source on first use, verifies its SHA-256 checksum and caches it locally.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_lab.data.dataset import UpliftDataset

HILLSTROM_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
HILLSTROM_SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
HILLSTROM_FILENAME = "hillstrom_2008.csv"
HILLSTROM_SOURCE = (
    "Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge (2008), "
    "https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html"
)
#: Arm names in treatment-index order (control first).
HILLSTROM_ARMS: tuple[str, ...] = ("No E-Mail", "Mens E-Mail", "Womens E-Mail")

Downloader = Callable[[str, Path], None]


def default_cache_dir() -> Path:
    """Return the cache directory (``$UPLIFT_LAB_CACHE`` or ``~/.cache/uplift-lab``)."""
    env = os.environ.get("UPLIFT_LAB_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "uplift-lab"


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _urllib_download(url: str, dest: Path) -> None:
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"refusing to download from non-HTTP URL {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": "uplift-decision-lab"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out)


def fetch_hillstrom(
    cache_dir: Path | None = None,
    *,
    url: str = HILLSTROM_URL,
    expected_sha256: str = HILLSTROM_SHA256,
    downloader: Downloader | None = None,
) -> Path:
    """Download (once) and checksum-verify the raw Hillstrom CSV; return its local path.

    Raises:
        ValueError: if the downloaded or cached file does not match ``expected_sha256``.
    """
    cache = cache_dir or default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / HILLSTROM_FILENAME
    if target.exists():
        actual = sha256_file(target)
        if actual == expected_sha256:
            return target
        target.unlink()  # corrupted or tampered cache entry: fetch again
    download = downloader or _urllib_download
    fd, tmp_name = tempfile.mkstemp(dir=cache, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        download(url, tmp)
        actual = sha256_file(tmp)
        if actual != expected_sha256:
            raise ValueError(
                f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def prepare_hillstrom(raw: pd.DataFrame, *, checksum: str | None = None) -> UpliftDataset:
    """Turn the raw Hillstrom frame into an :class:`UpliftDataset`.

    Features: ``recency`` (months since last purchase), ``history`` (dollars spent in the
    past year), ``mens``/``womens`` (bought that merchandise in the past year), ``newbie``
    (new customer in the past twelve months), and one-hot ``zip_code`` and ``channel``.
    The ordinal ``history_segment`` is a binned copy of ``history`` and is dropped.
    """
    expected = {
        "recency",
        "history",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel",
        "segment",
        "visit",
        "conversion",
        "spend",
    }
    missing = expected - set(raw.columns)
    if missing:
        raise ValueError(f"raw Hillstrom data is missing columns: {sorted(missing)}")
    arm_index = {name: i for i, name in enumerate(HILLSTROM_ARMS)}
    unknown = set(raw["segment"].unique()) - set(arm_index)
    if unknown:
        raise ValueError(f"unexpected segment labels: {sorted(unknown)}")
    zip_clean = raw["zip_code"].replace({"Surburban": "Suburban"})  # typo in the source file

    X = pd.DataFrame(
        {
            "recency": raw["recency"].astype(float),
            "history": raw["history"].astype(float),
            "mens": raw["mens"].astype(float),
            "womens": raw["womens"].astype(float),
            "newbie": raw["newbie"].astype(float),
        }
    )
    for value in ("Rural", "Suburban", "Urban"):
        X[f"zip_{value.lower()}"] = (zip_clean == value).astype(float)
    for value in ("Multichannel", "Phone", "Web"):
        X[f"channel_{value.lower()}"] = (raw["channel"] == value).astype(float)

    treatment = np.asarray(raw["segment"].map(arm_index), dtype=np.int64)
    outcomes = {
        "visit": raw["visit"].to_numpy(dtype=np.float64),
        "conversion": raw["conversion"].to_numpy(dtype=np.float64),
        "spend": raw["spend"].to_numpy(dtype=np.float64),
    }
    segments = pd.DataFrame(
        {
            "zip_code": zip_clean.astype(str).to_numpy(),
            "channel": raw["channel"].astype(str).to_numpy(),
            "history_segment": raw["history_segment"].astype(str).to_numpy()
            if "history_segment" in raw.columns
            else np.full(len(raw), "unknown"),
        }
    )
    # The experiment randomised each arm with probability 1/3.
    propensity = np.full((len(raw), 3), 1.0 / 3.0)
    return UpliftDataset(
        X=X.reset_index(drop=True),
        treatment=treatment,
        outcomes=outcomes,
        treatment_names=HILLSTROM_ARMS,
        segments=segments,
        propensity=propensity,
        name="hillstrom",
        source=HILLSTROM_SOURCE,
        checksum=checksum,
    )


def load_hillstrom(
    cache_dir: Path | None = None,
    *,
    expected_sha256: str = HILLSTROM_SHA256,
    downloader: Downloader | None = None,
) -> UpliftDataset:
    """Download (if needed), verify and load the Hillstrom dataset."""
    path = fetch_hillstrom(cache_dir, expected_sha256=expected_sha256, downloader=downloader)
    raw = pd.read_csv(path)
    return prepare_hillstrom(raw, checksum=sha256_file(path))
