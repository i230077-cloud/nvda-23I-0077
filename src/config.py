import os
from dataclasses import dataclass


@dataclass
class Settings:
    roll_no: str = "23I-0077"
    data_mode: str = "offline"
    dataset_path: str = "/data/nvda.csv"
    market_api_url: str = ""
    market_api_token: str = ""
    session_id: str = ""
    poll_seconds: float = 5.0
    bars_limit: int = 750
    evidence_path: str = "/evidence"
    model_dir: str = "/models"

    @classmethod
    def from_env(cls):
        e = os.environ.get
        d = cls()
        return cls(
            roll_no=e("ROLL_NO", d.roll_no), data_mode=e("DATA_MODE", d.data_mode).lower(),
            dataset_path=e("DATASET_PATH", d.dataset_path), market_api_url=e("MARKET_API_URL", "").rstrip("/"),
            market_api_token=e("MARKET_API_TOKEN", ""), session_id=e("SESSION_ID", ""),
            poll_seconds=float(e("POLL_SECONDS", d.poll_seconds)), bars_limit=int(e("BARS_LIMIT", d.bars_limit)),
            evidence_path=e("EVIDENCE_PATH", d.evidence_path), model_dir=e("MODEL_DIR", d.model_dir))

    def validate(self):
        if self.data_mode not in ("offline", "replay"):
            raise ValueError("DATA_MODE must be offline or replay")
        if not 1 <= self.bars_limit <= 1500:
            raise ValueError("BARS_LIMIT must be 1-1500")
        if self.data_mode == "replay":
            miss = [k for k in ("market_api_url", "market_api_token", "session_id") if not getattr(self, k)]
            if miss:
                raise ValueError(f"replay mode requires: {', '.join(m.upper() for m in miss)}")
