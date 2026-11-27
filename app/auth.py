"""Login helpers: password hashing and signed session tokens (standard library only).

Passwords are stored as salted scrypt hashes, never as plain text. A session
token holds the username and an expiry time, signed with HMAC-SHA256 using the
server's secret, so nobody can change it without knowing that secret.
"""

import base64
import hashlib
import hmac
import secrets
import time

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1


def hash_password(password: str) -> str:
    """Return a salted scrypt hash that stores everything needed to check it later."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Check a password against a stored hash in constant time."""
    try:
        _, n, r, p, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.scrypt(
            password.encode(), salt=bytes.fromhex(salt_hex), n=int(n), r=int(r), p=int(p), dklen=32
        )
        return hmac.compare_digest(digest, bytes.fromhex(digest_hex))
    except ValueError:
        return False


# A hash that is checked when the username does not exist, so the response time
# does not reveal which usernames are registered.
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def authenticate(users, username: str, password: str) -> bool:
    """True when the username exists and the password matches. ``users`` is a UserRegistry."""
    stored = users.password_hash(username)
    if stored is None:
        verify_password(password, DUMMY_HASH)
        return False
    return verify_password(password, stored)


def _sign(payload: str, secret: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_session_token(username: str, secret: str, hours: int, now: float | None = None) -> str:
    """Create a signed token for ``username`` that expires after ``hours``."""
    issued = time.time() if now is None else now
    payload = base64.urlsafe_b64encode(f"{username}|{int(issued + hours * 3600)}".encode()).decode()
    return f"{payload}.{_sign(payload, secret)}"


def read_session_token(token: str | None, secret: str, now: float | None = None) -> str | None:
    """Return the username if the token is genuine and not expired, otherwise None."""
    if not token or "." not in token:
        return None
    payload, signature = token.rsplit(".", 1)
    if not hmac.compare_digest(signature, _sign(payload, secret)):
        return None
    try:
        username, expires = base64.urlsafe_b64decode(payload.encode()).decode().rsplit("|", 1)
        expires_at = int(expires)
    except (ValueError, UnicodeDecodeError):
        return None
    current = time.time() if now is None else now
    return username if expires_at > current else None
