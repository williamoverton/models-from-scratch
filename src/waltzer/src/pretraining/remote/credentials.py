"""Set up the controller's bucket-scoped S3 key. This file never ships to a GPU."""

from getpass import getpass
import json
import os
from pathlib import Path
import re
import subprocess


BUCKET = "waltzer-pretraining"
KEY_FILE = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "waltzer/r2.json"


def configure() -> None:
    """Read the two S3 fields without echoing them or putting secrets on a command line."""
    if KEY_FILE.exists():
        raise SystemExit(f"Refusing to overwrite {KEY_FILE}.")
    result = subprocess.run(["cf", "auth", "whoami", "--json"], check=True, capture_output=True, timeout=30)
    accounts = json.loads(result.stdout)["accounts"]
    if len(accounts) != 1:
        raise SystemExit("Select a single Cloudflare account before setting up R2.")
    print(f"Use Object Read & Write for {BUCKET} only. Paste the S3 keys, not the API token value.")
    key = getpass("Access Key ID: ").strip()
    secret = getpass("Secret Access Key: ").strip()
    if not re.fullmatch(r"[0-9a-f]{32}", key) or not re.fullmatch(r"[0-9a-f]{64}", secret):
        raise SystemExit("Expected R2's 32- and 64-character S3 fields. Nothing saved.")
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with os.fdopen(os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump({"account": accounts[0]["id"], "key": key, "secret": secret}, file)
    print(f"Saved locally: {KEY_FILE}")


def load() -> dict[str, str]:
    """Reject keys readable by other accounts, even when the enclosing directory is private."""
    if not KEY_FILE.is_file():
        raise RuntimeError("Missing private R2 credentials. Run waltzer-remote configure first.")
    if KEY_FILE.stat().st_mode & 0o077:
        raise PermissionError(f"Set permissions on {KEY_FILE} to 600.")
    data = json.loads(KEY_FILE.read_bytes())
    if not re.fullmatch(r"[0-9a-f]{32}", data["account"]):
        raise ValueError("Invalid R2 account ID.")
    return data


if __name__ == "__main__":
    configure()
