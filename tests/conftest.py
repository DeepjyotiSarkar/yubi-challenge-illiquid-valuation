import numpy as np
import pytest

from illiquid.data import build_market
from illiquid.model import GBMParams
from illiquid.pipeline import RunConfig, run
from illiquid.simulate import SimConfig, simulate

SMALL_SIM = SimConfig(seed=3, n_bonds=400, n_days=180, stress_start=150)
FAST_GBM = GBMParams(max_iter=120, learning_rate=0.08)


def small_cfg(**kw) -> RunConfig:
    base = dict(sim=SMALL_SIM, gbm=FAST_GBM, write_artifacts=False, n_latency_samples=20)
    base.update(kw)
    return RunConfig(**base)


@pytest.fixture(scope="session")
def raw_tables():
    return simulate(SMALL_SIM)


@pytest.fixture(scope="session")
def market(raw_tables):
    return build_market(*raw_tables)


@pytest.fixture(scope="session")
def small_run():
    return run(small_cfg(), keep_objects=True)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
