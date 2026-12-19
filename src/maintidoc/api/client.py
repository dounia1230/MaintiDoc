"""Client HTTP de l'API MAINTiDOC, partagé par Streamlit et les futurs bots."""

import base64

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


def _appeler(methode: str, route: str, timeout: float, **options) -> dict:
    try:
        with _client(timeout) as client:
            reponse = client.request(methode, route, **options)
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


def poser_question(question: str, photo_reference: str = "") -> dict:
    corps = _appeler(
        "POST",
        "/questions",
        600,
        json={"question": question, "photo_reference": photo_reference},
    )
    corps["figures"] = [
        {
            "legende": figure["legende"],
            "contenu": base64.b64decode(figure["contenu_base64"]),
        }
        for figure in corps["figures"]
    ]
    return corps


def importer_document(nom: str, contenu: bytes) -> str:
    fichier = {"fichier": (nom, contenu, "application/pdf")}
    return _appeler("POST", "/documents", 30, files=fichier)["nom"]


def indexer() -> str:
    # L'indexation peut durer 30 minutes côté MCP ; l'API attend son résultat.
    return _appeler("POST", "/index", 1860)["message"]


def documents_indexes() -> list[str]:
    return _appeler("GET", "/documents", 30)["documents"]
