"""Client HTTP de l'API MAINTiDOC, partagé par Streamlit et les futurs bots.

Chaque appel porte la clé d'accès du compte connecté (Authorization: Bearer)."""

import base64
import mimetypes
from urllib.parse import quote

import httpx

from maintidoc.config import API_URL


class ErreurAPI(Exception):
    """Erreur lisible par l'utilisateur, quelle que soit sa cause technique."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=timeout)


def _detail(reponse: httpx.Response) -> str:
    try:
        detail = reponse.json().get("detail")
    except ValueError:
        detail = None
    # Les erreurs de validation de FastAPI arrivent sous forme de liste.
    if isinstance(detail, list) and detail:
        detail = detail[0].get("msg")
    return str(detail or f"Erreur HTTP {reponse.status_code}")


def _entetes(cle: str) -> dict[str, str]:
    # Une clé émise par maintidoc-comptes est en ASCII imprimable : un autre
    # caractère vient d'une faute de saisie et ferait échouer l'en-tête HTTP.
    if not cle or not (cle.isascii() and cle.isprintable()):
        raise ErreurAPI("Clé d'accès invalide.")
    return {"Authorization": f"Bearer {cle}"}


def _appeler(
    methode: str, route: str, timeout: float, cle: str | None, **options
) -> dict:
    # cle=None : route publique (liaison d'un canal par code).
    entetes = _entetes(cle) if cle is not None else {}
    try:
        with _client(timeout) as client:
            reponse = client.request(methode, route, headers=entetes, **options)
    except httpx.ConnectError as erreur:
        raise ErreurAPI(
            f"API injoignable à {API_URL}. Démarrez-la avec : uv run maintidoc-api"
        ) from erreur
    except httpx.TimeoutException as erreur:
        raise ErreurAPI("Délai d'attente de l'API dépassé.") from erreur
    except httpx.HTTPError as erreur:
        raise ErreurAPI(f"Échange avec l'API interrompu : {erreur}") from erreur
    if reponse.status_code >= 400:
        raise ErreurAPI(_detail(reponse))
    return reponse.json()


def _decoder_figures(corps: dict) -> dict:
    corps["figures"] = [
        {
            "legende": figure["legende"],
            "contenu": base64.b64decode(figure["contenu_base64"]),
            "citee": figure.get("citee", False),
        }
        for figure in corps.get("figures", [])
    ]
    return corps


def moi(*, cle: str) -> dict:
    """Compte associé à la clé : identifiant, rôle et sites."""
    return _appeler("GET", "/moi", 30, cle)


def poser_question(question: str, photo_reference: str = "", *, cle: str) -> dict:
    corps = _appeler(
        "POST",
        "/questions",
        600,
        cle,
        json={"question": question, "photo_reference": photo_reference},
    )
    return _decoder_figures(corps)


def approuver(conversation_id: str, decision: str, empreinte: str, *, cle: str) -> dict:
    """Approuver ou annuler le brouillon affiché, désigné par son empreinte."""
    corps = _appeler(
        "POST",
        f"/conversations/{quote(conversation_id, safe='')}/approbation",
        120,
        cle,
        json={"decision": decision, "empreinte": empreinte},
    )
    return _decoder_figures(corps)


def historique_equipement(equipement: str, *, cle: str) -> dict:
    route = f"/equipements/{quote(equipement, safe='')}/historique"
    return _appeler("GET", route, 60, cle)


def tickets_ouverts(equipement: str, *, cle: str) -> dict:
    return _appeler(
        "GET", f"/equipements/{quote(equipement, safe='')}/tickets", 60, cle
    )


def importer_document(nom: str, contenu: bytes, *, cle: str) -> str:
    fichier = {"fichier": (nom, contenu, "application/pdf")}
    return _appeler("POST", "/documents", 30, cle, files=fichier)["nom"]


def importer_photo(nom: str, contenu: bytes, *, cle: str) -> str:
    """Déposer une photo de l'appareil ; la référence rendue accompagne la question."""
    type_mime = mimetypes.guess_type(nom)[0] or "application/octet-stream"
    fichier = {"fichier": (nom, contenu, type_mime)}
    return _appeler("POST", "/photos", 30, cle, files=fichier)["reference"]


def code_liaison(*, cle: str) -> dict:
    """Code à usage unique pour lier un canal (Telegram ou Discord) au compte connecté."""
    return _appeler("POST", "/liaisons/code", 30, cle)


def lier_compte(code: str, canal: str = "telegram") -> dict:
    """Échange un code de liaison contre une clé du canal : {"cle", "compte"}."""
    return _appeler("POST", "/liaisons", 30, None, json={"code": code, "canal": canal})


def indexer(*, cle: str) -> str:
    # L'indexation peut durer 30 minutes côté MCP ; l'API attend son résultat.
    return _appeler("POST", "/index", 1860, cle)["message"]


def documents_indexes(*, cle: str) -> list[str]:
    return _appeler("GET", "/documents", 30, cle)["documents"]
