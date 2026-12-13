"""Multi-IP keep-alive connection pool for the NOIRLab Astro Data Archive."""

import socket
import threading
import time

import requests
import requests.adapters
import requests.utils
import urllib3.util

DEFAULT_HOST = "astroarchive.noirlab.edu"


def resolve_ips(host=DEFAULT_HOST, port=443):
    """Return unique IPv4 addresses for host, or [None] when proxied or unresolvable."""
    if requests.utils.select_proxy(f"https://{host}/", None):
        return [None]
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return [None]
    ips = list(dict.fromkeys(info[4][0] for info in infos))
    return ips or [None]


class PinnedIPAdapter(requests.adapters.HTTPAdapter):
    """Route a target hostname to a specific IP while preserving Host, SNI, and TLS verification."""

    def __init__(self, target_host, target_ip, **kwargs):
        self.target_host = target_host
        self.target_ip = target_ip
        super().__init__(**kwargs)

    def add_headers(self, request, **kwargs):
        parsed = urllib3.util.parse_url(request.url)
        if self.target_ip and parsed.host == self.target_host:
            default_port = 443 if parsed.scheme == "https" else 80
            host_header = (
                self.target_host
                if parsed.port in (None, default_port)
                else f"{self.target_host}:{parsed.port}"
            )
            request.headers["Host"] = host_header

    def get_connection_with_tls_context(self, request, verify, proxies=None, cert=None):
        if requests.utils.select_proxy(request.url, proxies):
            return super().get_connection_with_tls_context(
                request, verify, proxies=proxies, cert=cert
            )
        host_params, pool_kwargs = self.build_connection_pool_key_attributes(
            request, verify, cert
        )
        if self.target_ip and host_params.get("host") == self.target_host:
            host_params = dict(host_params, host=self.target_ip)
            if host_params.get("scheme") == "https":
                pool_kwargs = dict(
                    pool_kwargs,
                    assert_hostname=self.target_host,
                    server_hostname=self.target_host,
                )
        return self.poolmanager.connection_from_host(
            **host_params, pool_kwargs=pool_kwargs
        )


class ArchivePool:
    """Balance keep-alive sessions across resolved archive IPs with per-IP concurrency caps."""

    def __init__(self, host=DEFAULT_HOST, per_host=8, ips=None, port=443, cooldown=5.0):
        self.host = host
        self.per_host = max(1, int(per_host))
        self.floor = min(2, self.per_host)
        self.cooldown = float(cooldown)
        self.ips = list(ips) if ips is not None else resolve_ips(host, port)
        if not self.ips:
            self.ips = [None]
        self._sessions = {}
        self._in_flight = {}
        self._limit = {}
        self._cooldown_until = {}
        self._ewma = {}
        self._ok_streak = {}
        for ip in self.ips:
            session = requests.Session()
            adapter = PinnedIPAdapter(
                host,
                ip,
                pool_connections=2,
                pool_maxsize=self.per_host,
                pool_block=True,
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            self._sessions[ip] = session
            self._in_flight[ip] = 0
            self._limit[ip] = self.per_host
            self._cooldown_until[ip] = 0.0
            self._ewma[ip] = 15.0
            self._ok_streak[ip] = 0
        self._cond = threading.Condition()
        self._cursor = 0

    @property
    def capacity(self):
        with self._cond:
            return sum(self._limit.values())

    def _ordered_ips(self):
        n = len(self.ips)
        start = self._cursor % n
        return self.ips[start:] + self.ips[:start]

    def acquire(self, avoid=()):
        avoid_set = set(avoid)
        if len(avoid_set) >= len(self.ips):
            avoid_set = set()
        with self._cond:
            while True:
                now = time.monotonic()
                ordered = self._ordered_ips()
                # Prefer healthy (past cooldown) and not-avoided IPs with available capacity.
                candidates = [
                    ip
                    for ip in ordered
                    if self._in_flight[ip] < self._limit[ip]
                    and ip not in avoid_set
                    and self._cooldown_until[ip] <= now
                ]
                if not candidates and avoid_set:
                    candidates = [
                        ip
                        for ip in ordered
                        if self._in_flight[ip] < self._limit[ip]
                        and self._cooldown_until[ip] <= now
                    ]
                if candidates:
                    ip = min(
                        candidates,
                        key=lambda x: ((self._in_flight[x] + 1) * self._ewma[x], self._in_flight[x]),
                    )
                    self._in_flight[ip] += 1
                    self._cursor = (self.ips.index(ip) + 1) % len(self.ips)
                    return ip, self._sessions[ip]
                # Wait until a slot frees up or the earliest cooldown expires.
                future_cooldowns = [
                    self._cooldown_until[ip] - now
                    for ip in self.ips
                    if self._in_flight[ip] < self._limit[ip]
                    and self._cooldown_until[ip] > now
                ]
                timeout = min(future_cooldowns) if future_cooldowns else None
                self._cond.wait(timeout=timeout)

    def has_idle(self, avoid=()):
        avoid_set = set(avoid)
        with self._cond:
            now = time.monotonic()
            return any(
                ip not in avoid_set
                and self._in_flight[ip] < self._limit[ip]
                and self._cooldown_until[ip] <= now
                for ip in self.ips
            )

    def release(self, ip, ok=True, throttled=False, elapsed=None):
        with self._cond:
            self._in_flight[ip] = max(0, self._in_flight[ip] - 1)
            if ok and elapsed is not None:
                self._ewma[ip] = 0.7 * self._ewma[ip] + 0.3 * max(0.5, float(elapsed))
                self._ok_streak[ip] += 1
                if self._ok_streak[ip] >= 6 and self._limit[ip] < self.per_host:
                    self._limit[ip] += 1
                    self._ok_streak[ip] = 0
            elif throttled:
                self._ok_streak[ip] = 0
                self._ewma[ip] = min(120.0, self._ewma[ip] * 1.5)
                self._cooldown_until[ip] = time.monotonic() + self.cooldown
                if self._limit[ip] > self.floor:
                    self._limit[ip] -= 1
            self._cond.notify_all()

    def close(self):
        for session in self._sessions.values():
            session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
