"""Throwaway Ed25519 key material for the test suite.

Generated at import so that no key material is committed and every run gets a fresh
pair. Installed into the environment rather than handed out through a fixture because
`core.database` and the token helpers read their configuration at import time.

Three separate pairs, mirroring the three trust edges in the deployed system:

* ``SESSION_*``  — signs the login cookie (violens_service holds the private half).
* ``GATEWAY_*``  — signs the gateway → violens_service hop.
* ``VIOLENS_*``  — signs the violens_service → GPU hop.

From violens_service's point of view the private key it *signs* with is the violens
pair, while the public key it *verifies* inbound tokens with is the gateway's. Keeping
those two distinct in the suite is what makes a wrong-issuer test meaningful.
"""

import base64
import os

from violens_auth.keys import generate_keypair

SESSION_PRIVATE_PEM, SESSION_PUBLIC_PEM = generate_keypair()
GATEWAY_PRIVATE_PEM, GATEWAY_PUBLIC_PEM = generate_keypair()
VIOLENS_PRIVATE_PEM, VIOLENS_PUBLIC_PEM = generate_keypair()

#: A pair that is never trusted by anything — used to prove a valid-looking token signed
#: by the wrong key is rejected.
FOREIGN_PRIVATE_PEM, FOREIGN_PUBLIC_PEM = generate_keypair()

AUDIENCE = "violens"
ISSUER = "violens-gateway"


def b64(pem: bytes) -> str:
    return base64.b64encode(pem).decode()


def install() -> None:
    """Point the environment at the generated keys, without clobbering a real value."""
    os.environ.setdefault("SESSION_JWT_PRIVATE_KEY_B64", b64(SESSION_PRIVATE_PEM))
    os.environ.setdefault("SESSION_JWT_PUBLIC_KEY_B64", b64(SESSION_PUBLIC_PEM))
    os.environ.setdefault("INTERNAL_JWT_PRIVATE_KEY_B64", b64(VIOLENS_PRIVATE_PEM))
    os.environ.setdefault("INTERNAL_JWT_PUBLIC_KEY_B64", b64(GATEWAY_PUBLIC_PEM))
    os.environ.setdefault("INTERNAL_JWT_AUDIENCE", AUDIENCE)
    os.environ.setdefault("INTERNAL_JWT_ISSUERS", ISSUER)
