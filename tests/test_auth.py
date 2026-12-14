"""Tests for unified Bearer Token & HTTP Basic Auth protection."""

# 1. Standard Library
import base64

# 2. Third-Party Libraries
from fastapi.testclient import TestClient

# 3. Local Application / Library
from colab_node.config import load_config
from colab_node.gateway import create_app
from colab_node.modules.base import BaseModule
from colab_node.vram_manager import VRAMManager


TEST_USER = "admin"
TEST_KEY = "unit-test-secret-key-12345"


class DummyModule(BaseModule):
    """Minimal mock module for auth testing."""

    def __init__(self, name: str, port: int, enabled: bool = True) -> None:
        self.name = name
        self.port = port
        self.enabled = enabled
        self.running = False

    async def install(self) -> None:
        return None

    async def start(self) -> None:
        self.running = True

    async def stop(self) -> None:
        self.running = False

    async def is_healthy(self) -> bool:
        return self.running


def _make_basic_header(user: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _create_test_client() -> TestClient:
    cfg = load_config(
        "default",
        env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY},
    )
    manager = VRAMManager(
        modules={
            "llm": DummyModule("llm", 8081),
            "comfyui": DummyModule("comfyui", 8188),
        }
    )
    app = create_app(config=cfg, vram_manager=manager, auto_start=False)
    return TestClient(app)


def test_health_allows_unauthenticated_access() -> None:
    with _create_test_client() as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_missing_credentials_returns_401() -> None:
    with _create_test_client() as client:
        for method, path in [
            ("GET", "/admin"),
            ("GET", "/admin/status"),
            ("POST", "/admin/switch/none"),
            ("GET", "/v1/models"),
            ("POST", "/v1/images/generations"),
            ("GET", "/"),
        ]:
            resp = client.request(method, path, follow_redirects=False)
            assert resp.status_code == 401, f"{method} {path} expected 401"
            assert "Basic" in resp.headers.get("www-authenticate", "")


def test_invalid_credentials_return_401() -> None:
    with _create_test_client() as client:
        # Wrong bearer token
        resp = client.get(
            "/admin/status", headers={"Authorization": "Bearer wrong-key"}
        )
        assert resp.status_code == 401

        # Wrong basic password
        resp = client.get(
            "/admin/status", headers=_make_basic_header(TEST_USER, "wrong-pass")
        )
        assert resp.status_code == 401

        # Wrong basic username
        resp = client.get(
            "/admin/status", headers=_make_basic_header("other", TEST_KEY)
        )
        assert resp.status_code == 401

        # Malformed basic header
        resp = client.get(
            "/admin/status", headers={"Authorization": "Basic !!!not-base64!!!"}
        )
        assert resp.status_code == 401

        # Unsupported scheme
        resp = client.get(
            "/admin/status", headers={"Authorization": "Digest something"}
        )
        assert resp.status_code == 401


def test_valid_bearer_token_is_accepted() -> None:
    with _create_test_client() as client:
        resp = client.get(
            "/admin/status",
            headers={"Authorization": f"Bearer {TEST_KEY}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["profile"] == "default"
        assert data["auth_user"] == TEST_USER


def test_valid_basic_auth_is_accepted() -> None:
    with _create_test_client() as client:
        resp = client.get(
            "/admin",
            headers=_make_basic_header(TEST_USER, TEST_KEY),
        )
        assert resp.status_code == 200
        assert "Colab AI Node 控制面板" in resp.text
