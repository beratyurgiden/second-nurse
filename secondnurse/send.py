"""Deliver recorded envelopes to Sentry. Span contents and timestamps are sent exactly as recorded;
only the envelope header is changed, to name the real project.

  SENTRY_DSN=... python -m secondnurse.send results/envelopes
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from sentry_sdk.utils import Dsn


def retarget(raw, dsn):
    head, body = raw.split(b"\n", 1)
    header, target = json.loads(head), Dsn(dsn)
    header.pop("dsn", None)
    header["sent_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if "trace" in header:
        header["trace"]["public_key"] = target.public_key
        header["trace"].pop("org_id", None)
    return json.dumps(header).encode() + b"\n" + body


def read_spans(folder):
    spans = []
    for path in sorted(Path(folder).glob("*.envelope")):
        lines = path.read_bytes().split(b"\n")
        for head, body in zip(lines[1:], lines[2:]):
            try:
                if json.loads(head).get("type") == "span":
                    spans += json.loads(body)["items"]
            except (ValueError, AttributeError, KeyError):
                continue
    return spans


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/envelopes")
    dsn = os.environ["SENTRY_DSN"]
    target = Dsn(dsn)
    url = f"{target.scheme}://{target.netloc}{target.path}api/{target.project_id}/envelope/"
    auth = f"Sentry sentry_version=7, sentry_client=second-nurse/1.0, sentry_key={target.public_key}"
    paths = sorted(folder.glob("*.envelope"))
    for n, path in enumerate(paths, 1):
        body = retarget(path.read_bytes(), dsn)
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, body, {"Content-Type": "application/x-sentry-envelope",
                                                         "X-Sentry-Auth": auth})
                urllib.request.urlopen(req, timeout=30).close()
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 4:
                    raise
                time.sleep(int(e.headers.get("Retry-After", 10)))
        print(f"\rsent {n}/{len(paths)}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
