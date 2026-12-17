def test_login_sets_cookie(client):
    response = client.post(
        "/auth/login",
        json={"email": "user@example.com", "password": "secret"},
    )
    assert response.status_code == 201
    assert "set-cookie" in response.headers
    assert response.json()["email"] == "user@example.com"


def test_google_login_sets_cookie(client):
    response = client.post(
        "/auth/google-login",
        json={"tokenId": "fake-token"},
    )
    assert response.status_code == 200
    assert "set-cookie" in response.headers


def test_logout_clears_cookie(client):
    response = client.post("/auth/logout")
    assert response.status_code == 200
    assert "set-cookie" in response.headers


def test_me_returns_current_user(client):
    response = client.get("/auth/me")
    assert response.status_code == 200
    assert response.json()["email"] == "user@example.com"


def test_login_cookie_max_age_matches_the_token_expiry(client):
    """Regression guard: the cookie used to outlive its own token by 23 hours."""
    from datetime import datetime, timezone

    import jwt

    from violens_auth.cookies import ACCESS_TOKEN_COOKIE
    from violens_auth.jwt import get_access_token_ttl_seconds

    response = client.post(
        "/auth/login",
        json={"email": "user@example.com", "password": "secret"},
    )

    header = response.headers["set-cookie"]
    max_age = next(
        int(part.strip().split("=", 1)[1])
        for part in header.split(";")
        if part.strip().lower().startswith("max-age=")
    )
    token = client.cookies[ACCESS_TOKEN_COOKIE]
    exp = jwt.decode(token, options={"verify_signature": False})["exp"]

    assert max_age == get_access_token_ttl_seconds()
    assert abs((exp - datetime.now(timezone.utc).timestamp()) - max_age) <= 2
