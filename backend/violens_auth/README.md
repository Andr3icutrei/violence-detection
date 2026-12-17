# violens_auth

Authentication primitives shared by every Violens backend service
(`gateway_service`, `identity_service`, `violens_service`).

Install from a service directory with:

```bash
pip install -e ../violens_auth
```

The Docker build context for every service is `backend/`, so a service `Dockerfile`
copies and installs it alongside its own `requirements.txt`:

```dockerfile
COPY ./violens_auth ./violens_auth
RUN pip install --no-cache-dir -e ./violens_auth
```

Modules:

| Module | Contents |
|---|---|
| `env.py` | Small `.env`-aware environment reader, deliberately uncached per read. |
| `jwt.py` | Session / email / password-reset token creation and verification. |
| `passwords.py` | bcrypt hashing and verification. |
| `cookies.py` | The `access_token` cookie: name, attributes, set/clear, and extraction. |
| `claims.py` | `SessionClaims` and `InternalIdentity` payload models. |
