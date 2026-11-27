"""Tests for login: passwords, sessions, the login pages and the protection of every route."""

import base64
from fastapi.testclient import TestClient

from app.api.deps import SESSION_COOKIE
from app.auth import hash_password, make_session_token, read_session_token, verify_password
from app.main import create_app
from tests.conftest import TEST_PASSWORD, TEST_SESSION_SECRET, TEST_USER
from tests.factories import make_pdf
from tests.test_api_ask import RMF_PAGES


# ---------- passwords and tokens ----------

def test_password_is_hashed_with_a_random_salt():
    stored = hash_password("correct-horse")
    assert stored.startswith("scrypt$") and "correct-horse" not in stored
    assert verify_password("correct-horse", stored)
    assert not verify_password("wrong", stored)
    assert hash_password("correct-horse") != stored


def test_malformed_stored_hash_is_rejected():
    assert not verify_password("anything", "not-a-hash")


def test_session_token_works_until_it_expires():
    token = make_session_token("alice", TEST_SESSION_SECRET, hours=1, now=1000.0)
    assert read_session_token(token, TEST_SESSION_SECRET, now=1010.0) == "alice"
    assert read_session_token(token, TEST_SESSION_SECRET, now=1000.0 + 3601) is None


def test_forged_or_foreign_session_tokens_are_rejected():
    token = make_session_token("alice", TEST_SESSION_SECRET, hours=1, now=1000.0)
    _, signature = token.rsplit(".", 1)
    forged_payload = base64.urlsafe_b64encode(b"admin|9999999999").decode()
    assert read_session_token(f"{forged_payload}.{signature}", TEST_SESSION_SECRET, now=1000.0) is None
    assert read_session_token(token, "a-different-secret", now=1000.0) is None
    assert read_session_token(None, TEST_SESSION_SECRET) is None
    assert read_session_token("no-dot-here", TEST_SESSION_SECRET) is None


# ---------- logged-out visitors ----------

def test_home_page_sends_logged_out_visitors_to_login(anon_client):
    response = anon_client.get("/", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/login"


def test_upload_and_question_forms_need_login(anon_client):
    upload = anon_client.post(
        "/ui/documents", files={"file": ("rmf.pdf", make_pdf(RMF_PAGES), "application/pdf")}, follow_redirects=False
    )
    ask = anon_client.post("/ui/ask", data={"question": "What are the four functions?"}, follow_redirects=False)
    assert upload.status_code == 303 and upload.headers["location"] == "/login"
    assert ask.status_code == 303 and ask.headers["location"] == "/login"


def test_json_api_returns_401_when_logged_out(anon_client):
    response = anon_client.get("/api/v1/documents")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "authentication_required"
    assert anon_client.post("/api/v1/ask", json={"question": "What are the four functions?"}).status_code == 401


def test_health_login_page_and_stylesheet_stay_public(anon_client):
    assert anon_client.get("/health").status_code == 200
    assert anon_client.get("/login").status_code == 200
    assert anon_client.get("/static/styles.css").status_code == 200


def test_login_page_has_the_form(anon_client):
    page = anon_client.get("/login").text
    assert 'name="username"' in page and 'name="password"' in page and "WELCOME BACK" in page


# ---------- logging in and out ----------

def test_wrong_password_is_refused(anon_client, app):
    app.state.users.add(TEST_USER, hash_password(TEST_PASSWORD))
    response = anon_client.post("/login", data={"username": TEST_USER, "password": "wrong"}, follow_redirects=False)
    assert response.status_code == 401
    assert "Wrong username or password." in response.text
    assert SESSION_COOKIE not in response.cookies


def test_unknown_user_gets_the_same_message(anon_client):
    response = anon_client.post("/login", data={"username": "nobody", "password": "x"}, follow_redirects=False)
    assert response.status_code == 401 and "Wrong username or password." in response.text


def test_correct_login_sets_a_protected_cookie_and_opens_the_site(anon_client, app):
    app.state.users.add(TEST_USER, hash_password(TEST_PASSWORD))
    response = anon_client.post(
        "/login", data={"username": TEST_USER, "password": TEST_PASSWORD}, follow_redirects=False
    )
    assert response.status_code == 303 and response.headers["location"] == "/"
    cookie_header = response.headers["set-cookie"].lower()
    assert "httponly" in cookie_header and "samesite=lax" in cookie_header
    assert anon_client.get("/api/v1/documents").status_code == 200
    assert "Signed in as" in anon_client.get("/").text


def test_logged_in_user_visiting_login_goes_home(client):
    response = client.get("/login", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/"


def test_logout_ends_the_session(client):
    assert client.post("/logout", follow_redirects=False).status_code == 303
    assert client.get("/api/v1/documents").status_code == 401


def test_too_many_login_attempts_are_limited(settings, fake_embedder, fake_llm):
    app = create_app(
        settings.model_copy(update={"login_attempts_per_minute": 2}), embedder=fake_embedder, llm=fake_llm
    )
    http = TestClient(app)
    codes = [
        http.post("/login", data={"username": "x", "password": "y"}, follow_redirects=False).status_code
        for _ in range(3)
    ]
    assert codes == [401, 401, 429]


# ---------- the account command ----------

def test_create_user_command_stores_only_a_hash(settings, monkeypatch):
    from app import create_user
    from app.storage.users import UserRegistry

    monkeypatch.setattr(create_user, "get_settings", lambda: settings)
    answers = ["correct-horse-battery"] * 4
    monkeypatch.setattr(create_user.getpass, "getpass", lambda prompt="": answers.pop(0))
    assert create_user.main(["alice"]) == 0
    stored = UserRegistry(settings.data_dir / "users.sqlite3").password_hash("alice")
    assert stored and "correct-horse-battery" not in stored
    assert create_user.main(["alice"]) == 1  # the name is already taken


def test_create_user_command_rejects_bad_input(settings, monkeypatch):
    from app import create_user

    monkeypatch.setattr(create_user, "get_settings", lambda: settings)
    assert create_user.main(["a b"]) == 2
    monkeypatch.setattr(create_user.getpass, "getpass", lambda prompt="": "short")
    assert create_user.main(["alice"]) == 1
