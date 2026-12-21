"""Liaison d'un compte à un canal de messagerie (Telegram ou Discord) par code à usage unique.

Un utilisateur connecté obtient un code de 8 caractères, valable 10 minutes. Le bot le
présente à l'API, qui le consomme et émet une clé propre à ce canal, rattachée au même
compte : rôle, sites et droits restent ceux du compte, vérifiés par l'API à chaque appel.
La base ne garde que les empreintes du code et de la clé.
"""

import secrets
from contextlib import closing
from datetime import datetime, timedelta, timezone

from maintidoc.security import comptes

# Sans 0, O, 1 ni I : un code se recopie sans ambiguïté.
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
LONGUEUR_CODE = 8
DUREE_CODE = timedelta(minutes=10)
CANAUX = ("telegram", "discord")
CODE_INVALIDE = "Code de liaison invalide ou expiré."


def normaliser(code: str) -> str:
    """Majuscules, sans espaces ni tirets : le code se saisit librement."""
    return "".join(caractere for caractere in code.upper() if caractere in ALPHABET)


def creer_code(
    identifiant: str, maintenant: datetime | None = None
) -> tuple[str, datetime]:
    """Nouveau code du compte ; le code précédent, s'il en reste un, est annulé."""
    maintenant = maintenant or datetime.now(timezone.utc)
    code = "".join(secrets.choice(ALPHABET) for _ in range(LONGUEUR_CODE))
    expire_le = maintenant + DUREE_CODE
    with closing(comptes.ouvrir()) as conn, conn:
        conn.execute("DELETE FROM codes_liaison WHERE identifiant = ?", (identifiant,))
        conn.execute(
            "INSERT INTO codes_liaison VALUES (?, ?, ?)",
            (comptes.hacher(code), identifiant, expire_le.isoformat()),
        )
    return code, expire_le


def utiliser_code(
    code: str, canal: str, maintenant: datetime | None = None
) -> tuple[str, dict] | None:
    """Consomme le code et renvoie (clé du canal, compte), ou None s'il est refusé."""
    if canal not in CANAUX:
        raise ValueError(f"Canal inconnu : {canal}")
    code = normaliser(code)
    if len(code) != LONGUEUR_CODE:
        return None
    maintenant = maintenant or datetime.now(timezone.utc)
    with closing(comptes.ouvrir()) as conn, conn:
        # DELETE … RETURNING : deux essais simultanés ne consomment le code qu'une fois.
        ligne = conn.execute(
            "DELETE FROM codes_liaison WHERE code_sha256 = ? "
            "RETURNING identifiant, expire_le",
            (comptes.hacher(code),),
        ).fetchone()
        if ligne is None or datetime.fromisoformat(ligne[1]) < maintenant:
            return None
        identifiant = ligne[0]
        cle = secrets.token_urlsafe(24)
        conn.execute(
            "INSERT INTO cles_liaison VALUES (?, ?, ?, ?)",
            (comptes.hacher(cle), identifiant, canal, maintenant.isoformat()),
        )
    return cle, comptes.compte(identifiant)
