"""Éléments et modèles simulés partagés par les tests du jeu d'adaptation."""

from langchain_core.documents import Document

from maintidoc.training import dataset

BONNES = [
    {
        "langue": "fr",
        "question": "Comment remplir le réservoir noir ?",
        "reponse": "Ouvrez le capot.",
    },
    {
        "langue": "fr",
        "question": "Où se trouve le capot des réservoirs ?",
        "reponse": "À droite.",
    },
    {
        "langue": "en",
        "question": "How do I refill the black ink tank?",
        "reponse": "Open the cover.",
    },
]


def element(texte=None, page=1, type="texte", source="epson_guide.pdf", **meta):
    texte = texte or " ".join(f"mot{i}" for i in range(40))
    return Document(
        page_content=texte,
        metadata={
            "source": source,
            "page": page,
            "type": type,
            "version": "v1",
            **meta,
        },
    )


def figure(page, image="processed\\figures\\m\\page_4_figure_1.png"):
    return element(
        f"Description de la figure {page} " * 8,
        page=page,
        type="figure",
        image=image,
        bbox=[0, 0, 200, 150],
    )


class FauxModele:
    def __init__(self, sorties):
        self.sorties, self.messages = list(sorties), []

    def with_structured_output(self, schema, **options):
        return self

    def invoke(self, messages):
        self.messages.append(messages)
        sortie = self.sorties.pop(0)
        if isinstance(sortie, Exception):
            raise sortie
        return dataset.QuestionsGenerees(
            questions=[dataset.QuestionGeneree(**q) for q in sortie]
        )


def simuler_modele(monkeypatch, sorties):
    """Un seul faux modèle pour tout le test, quel que soit le nombre d'appels à modele()."""
    faux = FauxModele(sorties)
    monkeypatch.setattr(dataset, "modele", lambda: faux)
    return faux


def vecteurs_distincts(nombre):
    """Vecteurs orthogonaux : aucun quasi-doublon."""
    return [[1.0 if i == j else 0.0 for j in range(nombre)] for i in range(nombre)]


def pages_de_parties_differentes(source="m.pdf"):
    return next(
        (p, q)
        for p in range(1, 60)
        for q in range(p + 1, 60)
        if dataset.partie(source, p) != dataset.partie(source, q)
    )


class FauxEmbeddings:
    def get_query_embedding(self, question):
        return [0.0]


class FausseBase:
    def __init__(self, proches):
        self.resultats, self.appels = proches, []

    def proches(self, vecteur, nombre=6, sources=None, droits=None):
        self.appels.append(nombre)
        self.droits = droits
        return [
            r
            for r in self.resultats
            if droits is None or r.metadata.get("droits_acces", "technicien") in droits
        ]
