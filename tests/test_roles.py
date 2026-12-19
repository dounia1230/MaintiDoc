"""Hiérarchie des rôles : droits de lecture, tickets et gestion du corpus."""

import pytest

from maintidoc.security import roles


def test_hierarchie_des_roles():
    assert roles.ROLES == ("technicien", "chef_equipe", "admin")
    assert roles.droits_lisibles("technicien") == ["technicien"]
    assert roles.droits_lisibles("chef_equipe") == ["technicien", "chef_equipe"]
    assert roles.droits_lisibles("admin") == ["technicien", "chef_equipe", "admin"]
    assert roles.droits_lisibles("inconnu") == []


@pytest.mark.parametrize(
    "role, ticket, corpus",
    [
        ("technicien", True, False),
        ("chef_equipe", True, True),
        ("admin", True, True),
        ("inconnu", False, False),
    ],
)
def test_permissions_par_role(role, ticket, corpus):
    assert roles.peut_creer_ticket(role) is ticket
    assert roles.peut_modifier_corpus(role) is corpus


@pytest.mark.parametrize(
    "role, droits, lisible",
    [
        ("technicien", "technicien", True),
        ("technicien", "chef_equipe", False),
        ("chef_equipe", "chef_equipe", True),
        ("chef_equipe", "admin", False),
        ("admin", "admin", True),
        ("technicien", "inconnu", False),
    ],
)
def test_document_lisible(role, droits, lisible):
    assert roles.peut_lire(role, droits) is lisible
