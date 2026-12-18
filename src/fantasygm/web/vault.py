"""Encryption for the league logins people save in the app (ESPN cookies, Sleeper names, Yahoo tokens).

AES-256-GCM with one server key. Each secret is sealed together with a label naming its owner and
purpose (for example "user:3|league:espn-football-123"), so a secret copied into another account's
row, or another league's, fails to open instead of being used there.

The key comes from FANTASYGM_SECRET_KEY (32 random bytes, URL-safe base64; `fantasygm secret-key`
prints a fresh one). Without it, the app makes one and keeps it in .fantasygm/secret.key, readable
only by you: fine on your own computer. A hosted copy should set the variable instead, and keep it
somewhere other than next to the database, since anyone with both can read the logins.
"""

from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path

KEY_FILE = Path(".fantasygm/secret.key")
VERSION = b"\x01"
NONCE_BYTES = 12


class VaultError(Exception):
    """A secret that can't be opened: the wrong key, or a sealed value that was changed or moved."""


def new_key() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()


def _decode(text: str) -> bytes:
    try:
        key = base64.urlsafe_b64decode(text.strip() + "=" * (-len(text.strip()) % 4))
    except ValueError:
        key = b""
    if len(key) != 32:
        raise VaultError("FANTASYGM_SECRET_KEY must be 32 bytes in URL-safe base64 (`fantasygm secret-key` makes one).")
    return key


def load_key(key_file: Path = KEY_FILE) -> bytes:
    """The server's key: FANTASYGM_SECRET_KEY, else the key file, made on first use."""
    if env := os.getenv("FANTASYGM_SECRET_KEY"):
        return _decode(env)
    if key_file.exists():
        return _decode(key_file.read_text())
    key_file.parent.mkdir(parents=True, exist_ok=True)
    text = new_key()
    # Created readable only by this user, never briefly world-readable.
    fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text + "\n")
    return _decode(text)


class Vault:
    def __init__(self, key: bytes):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if len(key) != 32:
            raise VaultError("The key must be 32 bytes.")
        self._aead = AESGCM(key)

    def seal(self, plaintext: bytes, label: str) -> bytes:
        nonce = secrets.token_bytes(NONCE_BYTES)
        return VERSION + nonce + self._aead.encrypt(nonce, plaintext, label.encode())

    def open(self, sealed: bytes, label: str) -> bytes:
        from cryptography.exceptions import InvalidTag

        if sealed[:1] != VERSION or len(sealed) < 1 + NONCE_BYTES + 16:
            raise VaultError("Not a sealed secret.")
        nonce, body = sealed[1:1 + NONCE_BYTES], sealed[1 + NONCE_BYTES:]
        try:
            return self._aead.decrypt(nonce, body, label.encode())
        except InvalidTag:
            raise VaultError("This secret can't be opened with this key (or it was changed or moved).") from None
