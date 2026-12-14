"""Unified authentication supporting Bearer Token and HTTP Basic Auth."""

# 1. Standard Library
import base64
import binascii
import secrets
from typing import Mapping

# 2. Third-Party Libraries
from fastapi import HTTPException, Request, WebSocket, status


WWW_AUTHENTICATE_HEADER = 'Basic realm="Colab AI Node", charset="UTF-8"'


class AuthManager:
    """Validates HTTP and WebSocket requests with Bearer Token or Basic Auth."""

    def __init__(self, username: str, api_key: str) -> None:
        if not api_key:
            raise ValueError("api_key must not be empty")
        self.username = username
        self.api_key = api_key

    def verify_authorization_header(self, auth_header: str | None) -> bool:
        """Return True if the Authorization header matches Bearer or Basic credentials."""
        if not auth_header:
            return False

        parts = auth_header.strip().split(" ", 1)
        if len(parts) != 2:
            return False

        scheme, credential = parts[0].lower(), parts[1].strip()
        if not credential:
            return False

        if scheme == "bearer":
            return secrets.compare_digest(credential, self.api_key)

        if scheme == "basic":
            return self._verify_basic(credential)

        return False

    def _verify_basic(self, encoded_credentials: str) -> bool:
        try:
            decoded = base64.b64decode(
                encoded_credentials, validate=True
            ).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return False

        if ":" not in decoded:
            return False

        username, password = decoded.split(":", 1)
        user_ok = secrets.compare_digest(username, self.username)
        pass_ok = secrets.compare_digest(password, self.api_key)
        return user_ok and pass_ok

    def verify_headers(self, headers: Mapping[str, str]) -> bool:
        """Check Authorization header case-insensitively."""
        auth_header = headers.get("authorization") or headers.get(
            "Authorization"
        )
        return self.verify_authorization_header(auth_header)

    def require_http_auth(self, request: Request) -> None:
        """FastAPI dependency enforcing auth on HTTP routes."""
        if not self.verify_headers(request.headers):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="未授權：請提供有效的 Bearer Token 或 Basic Auth 帳號密碼。",
                headers={"WWW-Authenticate": WWW_AUTHENTICATE_HEADER},
            )

    async def require_websocket_auth(self, websocket: WebSocket) -> bool:
        """Verify auth on WebSocket handshakes; close with 1008 if unauthorized."""
        if self.verify_headers(websocket.headers):
            return True
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Unauthorized",
        )
        return False
