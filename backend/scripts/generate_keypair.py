"""Print a fresh Ed25519 keypair as ready-to-paste `.env` lines.

Every asymmetric key in the platform is generated with this: the session key that signs
the login cookie, the gateway key that asserts a user's identity to violens_service, and
the violens key that asserts it onward to the two GPU services.

Usage, from `backend/`:

    python scripts/generate_keypair.py session
    python scripts/generate_keypair.py internal

`session` prints `SESSION_JWT_*`, `internal` prints `INTERNAL_JWT_*`. The private line
goes only in the signing service's `.env`; the public line goes in every service that
has to verify. Which service gets which is spelled out in the `.env.example` files.

The base64 form is used rather than a raw PEM because Docker Compose's `env_file:`
parser is line-oriented and cannot carry a multi-line value.
"""

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "violens_auth"))

from violens_auth.keys import generate_keypair  # noqa: E402

_PREFIXES = {"session": "SESSION_JWT", "internal": "INTERNAL_JWT"}


def main(argv: list[str]) -> int:
    kind = argv[1] if len(argv) > 1 else "internal"
    prefix = _PREFIXES.get(kind)
    if prefix is None:
        print(f"Unknown key kind {kind!r}. Expected one of: {', '.join(sorted(_PREFIXES))}.")
        return 2

    private_pem, public_pem = generate_keypair()
    print(f"# --- {kind} keypair — private goes to the signer, public to every verifier ---")
    print(f"{prefix}_PRIVATE_KEY_B64={base64.b64encode(private_pem).decode()}")
    print(f"{prefix}_PUBLIC_KEY_B64={base64.b64encode(public_pem).decode()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
