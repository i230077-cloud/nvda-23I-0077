import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import pandas as pd
import pytest

from src import train
from src.agent import Agent
from src.config import Settings
from tests.mock_market import FakeMarket, synthetic_bars


@pytest.fixture(autouse=True)
def _mlflow(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MLFLOW_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")


def write_csv(path, bars):
    pd.DataFrame(bars).to_csv(path, index=False)
    return str(path)


@pytest.fixture
def make_env(tmp_path):
    """Returns build(bars_for_model, market_bars, warmup, **market_kw) -> (agent, market)."""
    def build(model_bars, market_bars, warmup, mdir="models", edir="evidence", sleep=lambda s: None, **kw):
        csv = write_csv(tmp_path / "train.csv", model_bars)
        mdir, edir = str(tmp_path / mdir), str(tmp_path / edir)
        if not os.path.exists(os.path.join(mdir, "manifest.json")):
            train.train_and_register(csv, "test", mdir, families=["logreg"])
        mk = FakeMarket(market_bars, warmup, **kw)
        st = Settings(roll_no="23I-0077", data_mode="replay", market_api_url="http://m", market_api_token="tok",
                      session_id="demo-01", evidence_path=edir, model_dir=mdir, dataset_path=csv, bars_limit=750)
        from src.client import MarketClient
        agent = Agent(st, client=MarketClient("http://m", "tok", session=mk), sleep=sleep, retrain_async=False)
        return agent, mk
    return build


@pytest.fixture
def walk():
    return synthetic_bars(1200, seed=1)
