"""Sentry set-up. With SENTRY_DSN, spans go straight to Sentry. Without it, the very same envelopes
are written to a folder, and `python -m secondnurse.send` delivers them later."""
import os
import uuid
from pathlib import Path

import sentry_sdk
from sentry_sdk.transport import Transport

PLACEHOLDER_DSN = "https://recorded@localhost/1"


class FileTransport(Transport):
    def __init__(self, options, folder):
        super().__init__(options)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def capture_envelope(self, envelope):
        (self.folder / f"{uuid.uuid4().hex}.envelope").write_bytes(envelope.serialize())


def init(folder="recorded"):
    dsn = os.environ.get("SENTRY_DSN")
    options = {"dsn": dsn or PLACEHOLDER_DSN, "traces_sample_rate": 1.0, "release": "second-nurse@1.0.0",
               "environment": os.environ.get("SENTRY_ENVIRONMENT", "benchmark"), "server_name": "second-nurse", "auto_enabling_integrations": False}
    if not dsn:
        class Recorder(FileTransport):
            def __init__(self, opts):
                super().__init__(opts, folder)
        options["transport"] = Recorder
    sentry_sdk.init(**options)
