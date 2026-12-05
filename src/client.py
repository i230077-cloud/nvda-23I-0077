"""Thin authenticated client for the instructor market API (session is injectable for tests)."""
import requests


class MarketClient:
    def __init__(self, base_url, token, session=None, timeout=5):
        self.base, self.timeout = base_url.rstrip("/"), timeout
        self.http = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token}"}

    def get_session(self):
        return self.http.get(f"{self.base}/v1/session", headers=self.headers, timeout=self.timeout)

    def get_bars(self, limit):
        return self.http.get(f"{self.base}/v1/bars", headers=self.headers, params={"limit": limit},
                             timeout=self.timeout)

    def post(self, path, payload):
        return self.http.post(f"{self.base}{path}", json=payload, timeout=self.timeout,
                              headers={**self.headers, "Content-Type": "application/json"})
