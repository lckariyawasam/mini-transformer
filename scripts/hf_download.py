"""HTTP helpers for the corpus download scripts.

This exists because of one specific failure. `huggingface.co` publishes eight
AAAA records alongside its A records, and on a network with no working IPv6
route every one of those addresses is a black hole -- the TCP connect does not
get refused, it just hangs until it times out.

`urllib` tries the resolved addresses strictly in order, and `getaddrinfo`
returns IPv6 first, so a download that takes seconds in a browser sits there for
~40 seconds per dead address (over five minutes in total) before it ever reaches
an A record. It does eventually work, which is what makes it so confusing: it
looks like a hang, not a fallback. Passing `timeout=` to `urlopen` does not help
either, because that timeout is applied per address -- a shorter timeout just
means the same walk with smaller steps.

Browsers and curl avoid this with Happy Eyeballs (RFC 8305): race the families
in parallel and take whichever answers first. Rather than reimplement that, this
probes IPv6 once per run and, when it is unreachable, filters `getaddrinfo` down
to IPv4 for the duration of the download.
"""

import contextlib
import logging
import os
import socket
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

MB = 1024 * 1024

# Long enough to distinguish a slow route from an absent one, short enough that
# the check is invisible on a working IPv6 network.
IPV6_PROBE_TIMEOUT = 3.0

# Applies to reads once connected; the connect itself is bounded by the address
# filtering above.
READ_TIMEOUT = 60.0

_ORIGINAL_GETADDRINFO = socket.getaddrinfo

# Probed once and reused: the answer cannot change meaningfully mid-download.
_ipv6_reachable_cache = {}


def ipv6_reachable(host, port=443, timeout=IPV6_PROBE_TIMEOUT):
    """Whether a TCP connection to `host` over IPv6 completes quickly."""
    if host in _ipv6_reachable_cache:
        return _ipv6_reachable_cache[host]

    reachable = False
    try:
        addresses = _ORIGINAL_GETADDRINFO(host, port, socket.AF_INET6, socket.SOCK_STREAM)
    except socket.gaierror:
        # No AAAA records at all, so there is nothing to avoid.
        addresses = []

    for family, socket_type, proto, _, address in addresses[:1]:
        sock = socket.socket(family, socket_type, proto)
        sock.settimeout(timeout)
        try:
            sock.connect(address)
            reachable = True
        except OSError:
            reachable = False
        finally:
            sock.close()

    _ipv6_reachable_cache[host] = reachable
    return reachable


@contextlib.contextmanager
def ipv4_only_if_needed(host):
    """Restrict name resolution to IPv4 while IPv6 is unreachable.

    A no-op when IPv6 works, so this never degrades a dual-stack network -- and
    if a host somehow resolves to no IPv4 at all, the original list is kept so
    the failure is a real connection error rather than an empty-address crash.
    """
    if ipv6_reachable(host):
        yield
        return

    logger.info("IPv6 is unreachable; resolving %s over IPv4 only.", host)

    def ipv4_only_getaddrinfo(*args, **kwargs):
        results = _ORIGINAL_GETADDRINFO(*args, **kwargs)
        ipv4 = [result for result in results if result[0] == socket.AF_INET]
        return ipv4 or results

    socket.getaddrinfo = ipv4_only_getaddrinfo
    try:
        yield
    finally:
        socket.getaddrinfo = _ORIGINAL_GETADDRINFO


def open_url(url, headers=None, timeout=READ_TIMEOUT):
    """`urlopen` with the IPv6 black-hole workaround applied.

    The context manager only has to cover the connect, but it wraps the whole
    response so that redirects -- which reconnect, possibly to a CDN host -- get
    the same treatment.
    """
    request = urllib.request.Request(url, headers=headers or {})
    host = urllib.parse.urlparse(url).hostname
    with ipv4_only_if_needed(host):
        return urllib.request.urlopen(request, timeout=timeout)


def download_to_file(url, path, progress_every=16 * MB, resume=True):
    """Stream `url` to `path`, with resume and progress logging.

    Writes to `<path>.partial` and renames on success, so an interrupted run can
    never leave a truncated file that later gets mistaken for a complete one.
    """
    partial_path = path + ".partial"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    already_have = os.path.getsize(partial_path) if resume and os.path.exists(partial_path) else 0
    headers = {}
    if already_have:
        headers["Range"] = f"bytes={already_have}-"

    with ipv4_only_if_needed(urllib.parse.urlparse(url).hostname):
        response = urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=READ_TIMEOUT
        )

    with response:
        # A 206 means the range was honoured and we can append; anything else
        # means the server sent the whole file, so the partial has to go.
        resuming = already_have and response.status == 206
        if already_have and not resuming:
            logger.info("Server ignored the resume request; starting from the beginning.")
        if resuming:
            logger.info("Resuming from %.1f MB.", already_have / MB)

        downloaded = already_have if resuming else 0
        content_length = response.headers.get("Content-Length")
        total = int(content_length) + downloaded if content_length else None

        next_report = downloaded + progress_every
        with open(partial_path, "ab" if resuming else "wb") as file:
            while chunk := response.read(1 * MB):
                file.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    if total:
                        logger.info("  %.0f/%.0f MB (%.0f%%)",
                                    downloaded / MB, total / MB, 100 * downloaded / total)
                    else:
                        logger.info("  %.0f MB", downloaded / MB)
                    next_report = downloaded + progress_every

    if total and downloaded != total:
        # Better a loud failure than handing a truncated parquet to pyarrow.
        raise RuntimeError(f"Expected {total} bytes from {url}, got {downloaded}")

    os.replace(partial_path, path)
    logger.info("Downloaded %.1f MB to %s", downloaded / MB, path)
    return path
