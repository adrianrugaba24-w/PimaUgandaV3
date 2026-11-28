"""
backend/auth.py - Role-Based Authentication for PimaUdongo
===========================================================
Zero-dependency auth using Python stdlib: hashlib HMAC-SHA256 tokens.
Two roles supported:
  - 'farmer'     → access to qualitative Farmer View only
  - 'researcher' → access to full quantitative Researcher View + raw metrics

Credentials are defined via environment variables (with safe defaults for
local/prototype use). Do NOT deploy to production with default passwords.

Token format: <role>.<timestamp>.<hmac_hex>
"""

import hashlib
import hmac
import os
import secrets
import time
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

# ── Credential store (env-var overridable) ─────────────────────────────────
USERS: dict[str, dict] = {
    "farmer": {
        "password": os.environ.get("PIMAUDONGO_FARMER_PASSWORD", "shamba2026"),
        "role": "farmer",
        "display_name": "Mukono Farmer",
        "description": "Qualitative soil status and agronomic action directives",
    },
    "researcher": {
        "password": os.environ.get("PIMAUDONGO_RESEARCHER_PASSWORD", "sayansi2026"),
        "role": "researcher",
        "display_name": "Soil Researcher",
        "description": "Raw telemetry, conformal bounds, spatial CV metrics, ML details",
    },
}

# ── HMAC signing secret (regenerated per server restart in prototype) ──────
_TOKEN_SECRET: str = os.environ.get(
    "PIMAUDONGO_TOKEN_SECRET",
    secrets.token_hex(32)   # fresh secret every restart — sessions expire on restart
)

TOKEN_TTL_SECONDS = 8 * 3600  # 8 hours

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


# ── Token helpers ──────────────────────────────────────────────────────────

def _sign(payload: str) -> str:
    return hmac.new(
        _TOKEN_SECRET.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()


def create_token(username: str) -> str:
    """Create a signed role token for the given user."""
    user = USERS.get(username)
    if not user:
        raise ValueError(f"Unknown user: {username}")
    role = user["role"]
    ts = str(int(time.time()))
    payload = f"{role}.{ts}"
    sig = _sign(payload)
    return f"{payload}.{sig}"


def decode_token(token: str) -> Optional[dict]:
    """
    Decode and validate a PimaUdongo role token.
    Returns dict with 'role' and 'issued_at', or None if invalid/expired.
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        role, ts_str, sig = parts
        payload = f"{role}.{ts_str}"

        # Verify HMAC
        expected_sig = _sign(payload)
        if not hmac.compare_digest(sig, expected_sig):
            return None

        # Verify expiry
        issued_at = int(ts_str)
        if time.time() - issued_at > TOKEN_TTL_SECONDS:
            return None

        # Verify role is a known role
        if role not in ("farmer", "researcher"):
            return None

        return {"role": role, "issued_at": issued_at}
    except Exception:
        return None


def authenticate_user(username: str, password: str) -> Optional[dict]:
    """
    Validate username + password.
    Returns user dict on success, None on failure.
    Uses constant-time comparison to prevent timing attacks.
    """
    user = USERS.get(username.lower())
    if not user:
        return None
    expected = user["password"].encode()
    provided = password.encode()
    if not hmac.compare_digest(expected, provided):
        return None
    return user


# ── FastAPI dependency: require any valid login ────────────────────────────

async def require_auth(token: Optional[str] = Depends(oauth2_scheme)) -> dict:
    """
    FastAPI dependency: require a valid session token (any role).
    Returns the decoded token payload dict.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated. Please log in at /api/auth/login.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    decoded = decode_token(token)
    if not decoded:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired or invalid token. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decoded


async def require_researcher(token_data: dict = Depends(require_auth)) -> dict:
    """
    FastAPI dependency: require researcher role.
    Farmers receive HTTP 403 when accessing researcher-only endpoints.
    """
    if token_data["role"] != "researcher":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Access denied. This endpoint requires Researcher access. "
                "Log in with researcher credentials."
            ),
        )
    return token_data


async def require_farmer_or_researcher(token_data: dict = Depends(require_auth)) -> dict:
    """Allow both roles — just validates login exists."""
    return token_data
