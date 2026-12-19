"""Jetons signés : assertion d'identité, jeton d'approbation et empreinte de brouillon."""

import time

import pytest

from maintidoc.security import jetons


def test_aller_retour_et_type(secret):
    jeton = jetons.signer({"type": "identite", "utilisateur": "tech.casa"}, 300)
    assert jetons.verifier(jeton, "identite")["utilisateur"] == "tech.casa"
    with pytest.raises(jetons.JetonInvalide):
        jetons.verifier(jeton, "approbation")


def test_alteration_et_autre_secret_refusees(secret, monkeypatch):
    jeton = jetons.signer({"type": "identite", "utilisateur": "tech.casa"}, 300)
    charge, signature = jeton.split(".")
    # La signature dépend de l'heure : la fin remplacée doit toujours différer.
    fin = "AA" if signature[-2:] != "AA" else "BA"
    for faux in (
        charge + "x." + signature,
        charge + "." + signature[:-2] + fin,
        "abc",
        "",
        "a.b.c",
    ):
        with pytest.raises(jetons.JetonInvalide):
            jetons.verifier(faux, "identite")
    monkeypatch.setenv("MAINTIDOC_SECRET", "t" * 32)
    with pytest.raises(jetons.JetonInvalide):
        jetons.verifier(jeton, "identite")


def test_charge_falsifiee_avec_signature_d_origine_refusee(secret):
    jeton = jetons.signer({"type": "identite", "utilisateur": "lecteur.casa"}, 300)
    autre = jetons.signer({"type": "identite", "utilisateur": "tech.casa"}, 300)
    charge_autre = autre.split(".")[0]
    signature = jeton.split(".")[1]
    with pytest.raises(jetons.JetonInvalide):
        jetons.verifier(f"{charge_autre}.{signature}", "identite")


def test_expiration(secret):
    jeton = jetons.signer(
        {"type": "identite", "utilisateur": "u"}, 300, maintenant=1000
    )
    assert jetons.verifier(jeton, "identite", maintenant=1300)["exp"] == 1300
    with pytest.raises(jetons.JetonInvalide):
        jetons.verifier(jeton, "identite", maintenant=1301)
    charge = jetons.verifier(
        jeton, "identite", maintenant=5000, verifier_expiration=False
    )
    assert jetons.expire(charge, maintenant=5000)
    assert not jetons.expire(charge, maintenant=1300)


@pytest.mark.parametrize("valeur", [None, "court"])
def test_secret_absent_ou_court(monkeypatch, valeur):
    if valeur is None:
        monkeypatch.delenv("MAINTIDOC_SECRET", raising=False)
    else:
        monkeypatch.setenv("MAINTIDOC_SECRET", valeur)
    with pytest.raises(jetons.SecretAbsent, match="MAINTIDOC_SECRET"):
        jetons.signer({"type": "identite"}, 300)
    with pytest.raises(jetons.SecretAbsent, match="secrets.token_urlsafe"):
        jetons.verifier("a.b", "identite")


def test_empreinte_stable_et_sans_ambiguite():
    e = jetons.empreinte_brouillon("IMP-CASA-01", "Titre", "Desc")
    assert e == jetons.empreinte_brouillon("IMP-CASA-01", "Titre", "Desc")
    assert len(e) == 64
    assert jetons.empreinte_brouillon("A", "b|c", "d") != jetons.empreinte_brouillon(
        "A", "b", "c|d"
    )
    assert e != jetons.empreinte_brouillon("IMP-CASA-01", "Titre", "Desc ")


def test_jeton_approbation_porte_le_contenu(secret):
    jeton = jetons.jeton_approbation("b1", "tech.casa", "IMP-CASA-01", "e" * 64)
    charge = jetons.verifier(jeton, "approbation")
    assert {
        cle: charge[cle]
        for cle in ("brouillon", "utilisateur", "equipement", "empreinte")
    } == {
        "brouillon": "b1",
        "utilisateur": "tech.casa",
        "equipement": "IMP-CASA-01",
        "empreinte": "e" * 64,
    }
    assert 110 < charge["exp"] - time.time() <= jetons.DUREE_APPROBATION == 120


def test_jeton_identite(secret):
    charge = jetons.verifier(jetons.jeton_identite("tech.casa"), "identite")
    assert charge["utilisateur"] == "tech.casa"
