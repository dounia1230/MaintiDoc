"""Commande maintidoc-dataset : enchaînement, reprise et messages d'erreur."""

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException

from aides_dataset import (
    BONNES,
    FausseBase,
    FauxEmbeddings,
    element,
    simuler_modele,
    vecteurs_distincts,
)
from maintidoc import config
from maintidoc.training import cli, dataset, negatifs, verification


@pytest.fixture
def commande(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    elements = [element("Remplissez le réservoir noir " * 8, page=3)] + [
        element(f"autre sujet {i} " * 20, page=20 + i) for i in range(8)
    ]
    base = FausseBase(elements[1:])
    base.documents_et_vecteurs = lambda: list(
        zip(elements, vecteurs_distincts(len(elements)))
    )
    monkeypatch.setattr(cli, "base_documentaire", lambda: base)
    monkeypatch.setattr(cli, "etat_index", lambda: {"version": "v1"})
    monkeypatch.setattr(negatifs, "embeddings", lambda: FauxEmbeddings())
    monkeypatch.setattr(
        negatifs, "noter", lambda q, t: [0.9] + [0.88] + [0.1] * (len(t) - 2)
    )
    return monkeypatch


def test_cli_generer_enchaine_questions_negatifs_et_journal(commande):
    simuler_modele(commande, [BONNES])
    cli.main(
        ["generer", "--famille", "imprimante", "--source", "epson*", "--elements", "1"]
    )
    exemples = dataset.lire_exemples(dataset.chemin_exemples())
    assert len(exemples) == 3 and all(e["negatifs"] is not None for e in exemples)
    ecartes = dataset.lire_exemples(dataset.chemin_ecartes())
    assert ecartes and {e["raison"] for e in ecartes} == {"score"}


def test_cli_jeu_limite_aux_documents_lisibles_par_tous(commande):
    """Un document réservé ne doit pas finir dans un jeu d'entraînement."""
    reserve = element(
        "Remplissez le réservoir noir : procédure interne " * 8,
        page=7,
        source="epson_fiche_interne.pdf",
        droits_acces="chef_equipe",
    )
    publics = [element("Remplissez le réservoir noir " * 8, page=3)] + [
        element(f"autre sujet {i} " * 20, page=20 + i) for i in range(8)
    ]
    base = FausseBase(publics[1:] + [reserve])
    tous = publics + [reserve]
    base.documents_et_vecteurs = lambda: list(zip(tous, vecteurs_distincts(len(tous))))
    commande.setattr(cli, "base_documentaire", lambda: base)
    simuler_modele(commande, [BONNES] * 2)
    cli.main(
        ["generer", "--famille", "imprimante", "--source", "epson*", "--elements", "2"]
    )
    exemples = dataset.lire_exemples(dataset.chemin_exemples())
    assert exemples and base.droits == ["technicien"]
    textes = [e["positif"]["texte"] for e in exemples] + [
        n["texte"] for e in exemples for n in e["negatifs"]
    ]
    assert not any("procédure interne" in texte for texte in textes)


def test_cli_sans_index_actif_message_clair(commande):
    commande.setattr(cli, "etat_index", lambda: None)
    with pytest.raises(SystemExit, match="maintidoc-index"):
        cli.main(["generer", "--famille", "imprimante", "--source", "epson*"])


def test_cli_ollama_injoignable_message_de_reprise(commande):
    simuler_modele(commande, [httpx.ConnectError("refus")])
    with pytest.raises(SystemExit, match="relancez la même commande"):
        cli.main(
            [
                "generer",
                "--famille",
                "imprimante",
                "--source",
                "epson*",
                "--elements",
                "1",
            ]
        )


def test_cli_exporter_refuse_si_negatifs_manquants(commande):
    dataset.ecrire_exemples(
        dataset.chemin_exemples(), [{"statut": "valide", "negatifs": None}]
    )
    with pytest.raises(SystemExit, match="maintidoc-dataset negatifs"):
        cli.main(["exporter"])


def test_cli_exporter_essai_technique_dans_un_dossier_a_part(commande):
    exemple = {
        "id": "e1",
        "element": "e1",
        "split": "train",
        "statut": "a_verifier",
        "langue": "fr",
        "famille": "imprimante",
        "type": "texte",
        "question": "Q ?",
        "reponse": "R.",
        "citation": {"fichier": "epson_guide.pdf", "page": 3},
        "image": None,
        "positif": {"texte": "P"},
        "negatifs": [
            {"texte": f"N{i}", "fichier": "epson_guide.pdf", "page": 9, "rang": 4 + i}
            for i in range(7)
        ],
    }
    dataset.ecrire_exemples(dataset.chemin_exemples(), [exemple])
    cli.main(["exporter", "--essai-technique"])
    essai = config.dossier("datasets") / "essai-technique"
    assert (essai / "reranker" / "train.jsonl").read_text(encoding="utf-8")
    assert (essai / "llamafactory" / "export.json").is_file()
    # L'export officiel, réservé aux exemples vérifiés, n'est pas touché.
    assert not (config.dossier("datasets") / "llamafactory").exists()


def lever(erreur):
    def appel():
        raise erreur

    return appel


@pytest.mark.parametrize(
    "erreur",
    [
        httpx.ReadTimeout("lent"),
        httpx.RemoteProtocolError("coupé"),
        ConnectionError("refus de l'embedding Ollama"),
        ResponseHandlingException(ConnectionError("refus")),
        KeyboardInterrupt(),
    ],
)
def test_cli_service_qui_tombe_message_de_reprise(commande, erreur):
    commande.setattr(cli, "etat_index", lever(erreur))
    with pytest.raises(SystemExit, match="relancez la même commande"):
        cli.main(["generer", "--famille", "imprimante", "--source", "epson*"])


def test_cli_refuse_un_second_lancement_simultane(commande):
    verrou = cli.chemin_verrou()
    verrou.parent.mkdir(parents=True, exist_ok=True)
    verrou.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="déjà en cours"):
        cli.main(["verifier", "--par", "Dounia"])
    assert verrou.exists()


def test_cli_libere_le_verrou_meme_apres_une_erreur(commande):
    commande.setattr(cli, "etat_index", lambda: None)
    with pytest.raises(SystemExit):
        cli.main(["negatifs"])
    assert not cli.chemin_verrou().exists()
    cli.main(["exporter"])


def test_cli_reranker_entrainer_un_essai_technique(commande, monkeypatch):
    from maintidoc.training import train

    # La question de validation porte sur un passage de l'index simulé.
    cle = dataset.cle_element(element("Remplissez le réservoir noir " * 8, page=3))
    exemples = [
        {
            "id": f"e{i}",
            "split": split,
            "statut": "a_verifier",
            "question": f"Q{i} ?",
            "element": cle if split == "val" else f"el{i}",
            "groupe": cle if split == "val" else f"el{i}",
            "positif": {"texte": "P"},
            "negatifs": [{"texte": f"N{j}", "rang": 4 + j} for j in range(7)],
        }
        for i, split in enumerate(["train", "train", "val", "test"])
    ]
    dataset.ecrire_exemples(dataset.chemin_exemples(), exemples)

    def faux_lancement(colonnes, validation, args, reglages, sortie, colonnes_val):
        assert reglages.epochs == 1 and reglages.taux == 1e-5
        assert reglages.pas_max == 20
        assert len(validation) == 1 and validation[0]["documents"]
        return {"score_val_initial": 0.4, "meilleur_score": 0.5}

    monkeypatch.setattr(train, "_lancer", faux_lancement)
    cli.main_reranker(
        [
            "entrainer",
            "--essai-technique",
            "--epochs",
            "1",
            "--taux",
            "1e-5",
            "--max-steps",
            "20",
        ]
    )
    assert (
        train.dossier_versions() / "essai-technique-001" / "entrainement.json"
    ).exists()


def test_cli_reranker_evaluer_version_inconnue(commande):
    with pytest.raises(SystemExit, match="Version introuvable"):
        cli.main_reranker(["evaluer", "--version", "essai-technique-009"])


def test_cli_rejeter_hors_perimetre(commande, capsys):
    exemples = [
        {
            "id": f"w{i}",
            "famille": "imprimante",
            "statut": "a_verifier",
            "question": "Comment activer le Wi-Fi Direct ?",
            "positif": {"texte": "Wi-Fi Direct"},
        }
        for i in range(10)
    ]
    dataset.ecrire_exemples(dataset.chemin_exemples(), exemples)
    cli.main(["rejeter-hors-perimetre", "--famille", "imprimante"])
    assert "Hors périmètre : 10 · gardés : 1 · rejetés : 9" in capsys.readouterr().out
    statuts = [e["statut"] for e in dataset.lire_exemples(dataset.chemin_exemples())]
    assert statuts.count("rejete") == 9
    assert not cli.chemin_verrou().exists()


def test_cli_generer_maintenance_seulement(commande):
    simuler_modele(commande, [BONNES, BONNES])
    cli.main(
        [
            "generer",
            "--famille",
            "imprimante",
            "--source",
            "epson*",
            "--elements",
            "2",
            "--maintenance",
        ]
    )
    exemples = dataset.lire_exemples(dataset.chemin_exemples())
    # Seul le passage sur le réservoir relève de l'entretien.
    assert len(exemples) == 3
    assert {e["citation"]["page"] for e in exemples} == {3}


def test_cli_lots_verification_d_un_lot_et_fusion(commande, capsys):
    exemples = [
        {
            "id": f"e{i}",
            "element": f"e{i}",
            "split": "train",
            "statut": "a_verifier",
            "langue": "fr",
            "type": "texte",
            "question": "Q ?",
            "reponse": "R.",
            "citation": {"fichier": "epson_guide.pdf", "page": 3},
            "image": None,
            "positif": {"texte": "P"},
            "negatifs": [],
            "verifie_par": None,
            "origine": "generee",
        }
        for i in range(12)
    ]
    dataset.ecrire_exemples(dataset.chemin_exemples(), exemples)
    cli.main(["lots", "--nombre", "3"])
    lot = dataset.chemin_exemples().parent / "lots" / "lot-2-sur-3.jsonl"
    assert f"{lot}" in capsys.readouterr().out
    reel = verification.verifier
    commande.setattr(
        verification,
        "verifier",
        lambda chemin, par, **options: reel(
            chemin, par, lire=lambda invite: "v", ecrire=lambda m: None, **options
        ),
    )
    # Pendant qu'un membre vérifie son lot, le jeu principal reste libre.
    dataset.chemin_exemples().with_name("exemples.verrou").touch()
    cli.main(["verifier", "--par", "Amine", "--fichier", str(lot)])
    dataset.chemin_exemples().with_name("exemples.verrou").unlink()
    cli.main(["fusionner", str(lot)])
    assert "Fusionnés :" in capsys.readouterr().out
    resultat = dataset.lire_exemples(dataset.chemin_exemples())
    valides = [e for e in resultat if e["statut"] == "valide"]
    assert valides and all(e["verifie_par"] == "Amine" for e in valides)
    assert len(valides) == len(dataset.lire_exemples(lot))


@pytest.mark.parametrize("lot", ["0/4", "5/4", "2", "a/b"])
def test_cli_lot_invalide_refuse(commande, capsys, lot):
    with pytest.raises(SystemExit):
        cli.main(["verifier", "--par", "Amine", "--lot", lot])
    assert "K/N" in capsys.readouterr().err
