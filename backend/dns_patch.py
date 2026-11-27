"""
dns_patch.py — Python equivalent of:  dns.setServers(['1.1.1.1', '1.0.0.1'])

Patches socket.getaddrinfo to resolve hostnames via Cloudflare DNS-over-HTTPS
(accessed by IP directly — no DNS lookup needed to reach 1.1.1.1 / 1.0.0.1).

Usage:
    import dns_patch  # at the very top of your backend file — that's it.
"""

import socket
import json
import urllib.request
import urllib.error
import threading

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Cloudflare DoH endpoints — accessed by IP, so no DNS needed to reach them
_DOH_URLS = [
    "https://1.1.1.1/dns-query",   # Cloudflare primary
    "https://1.0.0.1/dns-query",   # Cloudflare secondary
]

# Hosts we always want to resolve through Cloudflare
_TARGET_HOSTS = {
    "api.groq.com",
    "api-inference.huggingface.co",
    "huggingface.co",
    "r-6jissuruar.instance-xz4dqurui.hc-7up0crkyn.ap-south-1.aws.f2e0a955bb84.cloud",  # FalkorDB
}

# Cache resolved IPs so we only hit DoH once per hostname
_cache: dict = {}
_lock = threading.Lock()

# Keep the original getaddrinfo so we can fall back
_original_getaddrinfo = socket.getaddrinfo

# ---------------------------------------------------------------------------
# DNS-over-HTTPS resolver
# ---------------------------------------------------------------------------

def _doh_resolve(hostname: str) -> str | None:
    """
    Resolve hostname → IPv4 address via Cloudflare DoH.
    Returns IP string on success, None on failure.
    Cloudflare DoH is reachable at 1.1.1.1 by IP — no DNS required.
    """
    for doh_url in _DOH_URLS:
        url = f"{doh_url}?name={hostname}&type=A"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/dns-json",
                "User-Agent": "GraphRAG-Chatbot/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
                for answer in data.get("Answer", []):
                    if answer.get("type") == 1:  # Type 1 = A record (IPv4)
                        ip = answer["data"].strip()
                        print(f"[DNS] Resolved {hostname} → {ip} (via Cloudflare DoH)")
                        return ip
        except Exception as e:
            print(f"[DNS] DoH failed ({doh_url}): {e}")
            continue
    return None


# ---------------------------------------------------------------------------
# Patched getaddrinfo
# ---------------------------------------------------------------------------

def _patched_getaddrinfo(host, port, family=0, socktype=0, proto=0, flags=0):
    """
    Replacement for socket.getaddrinfo.
    For target hosts that may fail on the system DNS, resolve via Cloudflare DoH.
    For everything else, use the original resolver.
    """
    # Only intercept hosts known to have DNS issues
    if isinstance(host, str) and host in _TARGET_HOSTS:
        with _lock:
            if host not in _cache:
                ip = _doh_resolve(host)
                if ip:
                    _cache[host] = ip
            cached_ip = _cache.get(host)

        if cached_ip:
            # Return a synthetic addrinfo list using the resolved IP
            # We mimic what the original would return for a successful lookup
            try:
                return _original_getaddrinfo(cached_ip, port, family, socktype, proto, flags)
            except Exception:
                pass  # fall through to original

    # Default: use system DNS
    return _original_getaddrinfo(host, port, family, socktype, proto, flags)


# ---------------------------------------------------------------------------
# Apply patch (runs on import)
# ---------------------------------------------------------------------------

socket.getaddrinfo = _patched_getaddrinfo
print("[DNS] Patch active — using Cloudflare 1.1.1.1 / 1.0.0.1 for external hostnames")


# ---------------------------------------------------------------------------
# Optional: pre-warm cache for Groq (called manually if needed)
# ---------------------------------------------------------------------------

def prewarm():
    """Pre-resolve all target hosts at startup so first request is fast."""
    for hostname in _TARGET_HOSTS:
        with _lock:
            if hostname not in _cache:
                ip = _doh_resolve(hostname)
                if ip:
                    _cache[hostname] = ip
