"""Optional customer notifications: subscribers register a webhook URL and receive every prediction as a POST."""
import ipaddress
import json
import os
import socket
import threading
from urllib.parse import urlparse

import requests

from . import metrics

MAX_SUBSCRIBERS = 20


def check_url(url, allow_private=False):
    """Reject non-http(s) URLs and (unless allowed) hosts resolving to private/loopback/link-local addresses (SSRF)."""
    u = urlparse(url or "")
    if u.scheme not in ("http", "https") or not u.hostname or len(url) > 500:
        raise ValueError("webhook URL must be a http(s) URL")
    if allow_private:
        return
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    except OSError:
        raise ValueError("webhook host does not resolve")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ValueError("webhook host must be a public address")


class Notifier:
    def __init__(self, path, post=None, allow_private=None):
        self.path = os.path.join(path, "subscribers.json")
        self.post = post or (lambda url, **kw: requests.post(url, allow_redirects=False, **kw))
        self.allow_private = os.environ.get("NOTIFY_ALLOW_PRIVATE") == "1" if allow_private is None else allow_private
        self.lock = threading.Lock()
        self.urls = []
        try:
            with open(self.path) as f:
                self.urls = list(json.load(f))
        except (OSError, ValueError):
            pass

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.urls, f)

    def subscribe(self, url):
        check_url(url, self.allow_private)
        with self.lock:
            if url not in self.urls:
                if len(self.urls) >= MAX_SUBSCRIBERS:
                    raise ValueError("subscriber limit reached")
                self.urls.append(url)
                self._save()

    def unsubscribe(self, url):
        with self.lock:
            if url in self.urls:
                self.urls.remove(url)
                self._save()
                return True
        return False

    def _send(self, url, body):
        for attempt in (1, 2):
            try:
                check_url(url, self.allow_private)
                r = self.post(url, json=body, timeout=5)
                if 200 <= r.status_code < 300:
                    metrics.NOTIFICATIONS.labels("delivered").inc()
                    return True
            except Exception:
                pass
        metrics.NOTIFICATIONS.labels("failed").inc()
        return False

    def publish(self, envelope, event="prediction", urls=None, wait=False):
        """POST {"event", "data"} to every subscriber in a background thread; never blocks or breaks the agent."""
        body = {"event": event, "data": envelope}
        targets = list(urls if urls is not None else self.urls)

        def run():
            for u in targets:
                self._send(u, body)
        if wait:
            run()
        elif targets:
            threading.Thread(target=run, daemon=True).start()
