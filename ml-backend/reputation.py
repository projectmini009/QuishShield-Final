
"""Live URL reputation lookup using the Google Web Risk Lookup API.

Design rules:
* The API key comes ONLY from GOOGLE_WEB_RISK_API_KEY.
* A URL is sent to Google ONLY when the caller passes consent=True.
* Any failure (no key, timeout, HTTP 429/4xx/5xx, bad JSON) yields
  status UNKNOWN, never CLEAN.
* CLEAN means only that Google reported no match at the time of the check.
* Uses the standard library (urllib); no extra dependency.
"""
from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass

PROVIDER = "Google Web Risk"
ENDPOINT = "https://webrisk.googleapis.com/v1/uris:search"
ENV_KEY = "GOOGLE_WEB_RISK_API_KEY"
DEFAULT_TIMEOUT = 5.0

THREAT_TYPES = [
    "MALWARE",
    "SOCIAL_ENGINEERING",
    "UNWANTED_SOFTWARE",
]

# State: why the status is what it is.
STATE_NOT_REQUESTED = "not_requested"
STATE_NOT_CONFIGURED = "not_configured"
STATE_OK = "ok"
STATE_TIMEOUT = "timeout"
STATE_RATE_LIMITED = "rate_limited"
STATE_ERROR = "error"


@dataclass
class ReputationResult:
    status: str
    state: str
    provider: str = PROVIDER
    verified: bool = False
    threat_types: tuple = ()
    detail: str = ""

    def to_dict(self):
        d = asdict(self)
        d["threat_types"] = list(self.threat_types)
        return d


def is_configured(env=None) -> bool:
    return bool((env if env is not None else os.environ).get(ENV_KEY, "").strip())


def _unknown(state, detail):
    return ReputationResult(
        status="unknown",
        state=state,
        verified=False,
        threat_types=(),
        detail=detail,
    )


def _default_transport(url, body, timeout):
    """Send a GET request to the fixed Google Web Risk endpoint."""
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.status, resp.read()


def check_url_reputation(
    url,
    consent,
    *,
    env=None,
    transport=None,
    timeout=DEFAULT_TIMEOUT,
):
    """Return a ReputationResult.

    transport(url, body, timeout) -> (HTTP status, response bytes)
    is injectable so tests never need to access the network.

    The body argument is None because Web Risk uses GET.
    """

    if consent is not True:
        return _unknown(
            STATE_NOT_REQUESTED,
            "Reputation lookup was not requested, so the URL was not sent to any external service.",
        )

    env = env if env is not None else os.environ
    key = env.get(ENV_KEY, "").strip()

    if not key:
        return _unknown(
            STATE_NOT_CONFIGURED,
            "No Google Web Risk API key is configured on the server; reputation remains unknown.",
        )

    # Web Risk expects repeated threatTypes query parameters.
    # urlencode also safely encodes the URL and API key.
    params = [
        ("threatTypes", threat_type)
        for threat_type in THREAT_TYPES
    ]
    params.extend([
        ("uri", url),
        ("key", key),
    ])

    request_url = f"{ENDPOINT}?{urllib.parse.urlencode(params)}"
    call = transport or _default_transport

    try:
        status, raw = call(request_url, None, timeout)

    except urllib.error.HTTPError as exc:
        return _from_http_status(exc.code)

    except (socket.timeout, TimeoutError):
        return _unknown(
            STATE_TIMEOUT,
            f"{PROVIDER} did not respond within {timeout:g} seconds; reputation remains unknown.",
        )

    except urllib.error.URLError as exc:
        if isinstance(
            getattr(exc, "reason", None),
            (socket.timeout, TimeoutError),
        ):
            return _unknown(
                STATE_TIMEOUT,
                f"{PROVIDER} did not respond within {timeout:g} seconds; reputation remains unknown.",
            )

        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} could not be reached; reputation remains unknown.",
        )

    except Exception:
        # Never leak details or crash the scan.
        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} lookup failed; reputation remains unknown.",
        )

    if status != 200:
        return _from_http_status(status)

    try:
        data = json.loads(
            raw.decode("utf-8")
            if isinstance(raw, (bytes, bytearray))
            else raw
        )
    except (ValueError, UnicodeDecodeError, TypeError):
        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} returned an unreadable response; reputation remains unknown.",
        )

    if not isinstance(data, dict):
        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} returned an unexpected response; reputation remains unknown.",
        )

    # Google documents an empty JSON object {} as "no threat match".
    if data == {}:
        return ReputationResult(
            status="clean",
            state=STATE_OK,
            provider=PROVIDER,
            verified=True,
            threat_types=(),
            detail=(
                f"{PROVIDER} reported no match for this URL at the time "
                "of the check. This is not a guarantee of safety."
            ),
        )

    # A threat match is returned inside the "threat" object.
    threat = data.get("threat")

    if not isinstance(threat, dict):
        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} returned an unexpected response; reputation remains unknown.",
        )

    reported_types = threat.get("threatTypes")

    if (
        not isinstance(reported_types, list)
        or not reported_types
        or not all(
            isinstance(item, str) and item.strip()
            for item in reported_types
        )
    ):
        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} returned an incomplete threat response; reputation remains unknown.",
        )

    types = tuple(sorted(set(reported_types)))

    return ReputationResult(
        status="malicious",
        state=STATE_OK,
        provider=PROVIDER,
        verified=True,
        threat_types=types,
        detail=f"{PROVIDER} lists this URL as: {', '.join(types)}.",
    )


def _from_http_status(code):
    if code == 429:
        return _unknown(
            STATE_RATE_LIMITED,
            f"{PROVIDER} rate limit reached; reputation remains unknown. Try again later.",
        )

    if code in (400, 401, 403):
        return _unknown(
            STATE_ERROR,
            f"{PROVIDER} rejected the request (check the API key and that the API is enabled); reputation remains unknown.",
        )

    return _unknown(
        STATE_ERROR,
        f"{PROVIDER} returned an error (HTTP {code}); reputation remains unknown.",
    )
