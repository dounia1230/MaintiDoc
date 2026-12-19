"""Jetons signés en HMAC-SHA256, partagés par l'API et le serveur de maintenance.

Deux usages :
- l'assertion d'identité, signée à chaque appel MCP : le serveur sait qui appelle
  sans faire confiance à l'agent ;
- le jeton d'approbation, signé par l'API au clic du technicien : il lie la création
  du ticket à l'utilisateur, à l'équipement et au contenu exact du brouillon.

Format : base64url(charge JSON).base64url(signature), sans remplissage.
"""

import base64
import binascii
import hashlib
import hmac
import json
import os
import time

import maintidoc.config  # noqa: F401  (charge .env avant la lecture du secret)

DUREE_IDENTITE = 300
DUREE_APPROBATION = 120
LONGUEUR_MIN_SECRET = 32


class JetonInvalide(ValueError):
    """Jeton mal formé, falsifié, d'un autre type ou expiré."""


class SecretAbsent(RuntimeError):
    """MAINTIDOC_SECRET manque ou est trop court."""


def secret() -> bytes:
    valeur = os.environ.get("MAINTIDOC_SECRET", "")
    if len(valeur) < LONGUEUR_MIN_SECRET:
        raise SecretAbsent(
            "MAINTIDOC_SECRET manquant ou trop court (32 caractères minimum) dans .env. "
            'Générez-le avec : uv run python -c "import secrets; '
            'print(secrets.token_urlsafe(32))"'
        )
    return valeur.encode()


def _b64(octets: bytes) -> str:
    return base64.urlsafe_b64encode(octets).rstrip(b"=").decode()


def _de_b64(texte: str) -> bytes:
    return base64.urlsafe_b64decode(texte + "=" * (-len(texte) % 4))


def _signature(charge: str, cle: bytes) -> str:
    return _b64(hmac.new(cle, charge.encode(), hashlib.sha256).digest())


def signer(charge: dict, duree: int, maintenant: float | None = None) -> str:
    """Signe une charge qui porte déjà son type ; exp = maintenant + duree."""
    instant = time.time() if maintenant is None else maintenant
    contenu = _b64(
        json.dumps(
            {**charge, "exp": int(instant) + duree},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )
    return f"{contenu}.{_signature(contenu, secret())}"


def expire(charge: dict, maintenant: float | None = None) -> bool:
    instant = time.time() if maintenant is None else maintenant
    return instant > charge["exp"]


def verifier(
    jeton: str,
    type_attendu: str,
    maintenant: float | None = None,
    verifier_expiration: bool = True,
) -> dict:
    """Charge d'un jeton authentique du type attendu ; JetonInvalide sinon."""
    cle = secret()
    morceaux = jeton.split(".") if isinstance(jeton, str) else []
    if len(morceaux) != 2 or not all(morceaux):
        raise JetonInvalide("Jeton mal formé.")
    contenu, signature = morceaux
    if not hmac.compare_digest(signature, _signature(contenu, cle)):
        raise JetonInvalide("Signature invalide.")
    try:
        charge = json.loads(_de_b64(contenu))
    except (binascii.Error, ValueError) as erreur:
        raise JetonInvalide("Jeton mal formé.") from erreur
    if not isinstance(charge, dict) or not isinstance(charge.get("exp"), int):
        raise JetonInvalide("Jeton mal formé.")
    if charge.get("type") != type_attendu:
        raise JetonInvalide("Type de jeton inattendu.")
    if verifier_expiration and expire(charge, maintenant):
        raise JetonInvalide("Jeton expiré.")
    return charge


def empreinte_brouillon(equipement: str, titre: str, description: str) -> str:
    """Empreinte du contenu exact d'un brouillon, sans ambiguïté de séparateur."""
    canonique = json.dumps(
        [equipement, titre, description], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonique.encode()).hexdigest()


def jeton_identite(identifiant: str) -> str:
    return signer({"type": "identite", "utilisateur": identifiant}, DUREE_IDENTITE)


def jeton_approbation(
    brouillon: str, utilisateur: str, equipement: str, empreinte: str
) -> str:
    return signer(
        {
            "type": "approbation",
            "brouillon": brouillon,
            "utilisateur": utilisateur,
            "equipement": equipement,
            "empreinte": empreinte,
        },
        DUREE_APPROBATION,
    )
