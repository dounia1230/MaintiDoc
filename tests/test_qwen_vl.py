"""Chargement partagé de Qwen2.5-VL en 4 bits : configuration, merger et adaptateur."""

import types

import pytest
import torch

from maintidoc.models import qwen_vl


def test_modele_deja_quantifie_garde_sa_configuration():
    # quantization_config=None effacerait celle du modèle : ses poids 4 bits
    # empaquetés seraient chargés dans un modèle bf16.
    deja = types.SimpleNamespace(quantization_config={"load_in_4bit": True})
    assert "quantization_config" not in qwen_vl.options_chargement(deja)
    brut = types.SimpleNamespace()
    assert qwen_vl.options_chargement(brut)["quantization_config"].load_in_4bit is True


def merger_non_empaquete():
    from bitsandbytes.nn import Linear4bit, Params4bit

    # transformers 5.27 convertit le merger de la vision, pourtant exclu par la
    # configuration : un Linear4bit dont le poids bf16 n'est pas empaqueté.
    modele = torch.nn.Sequential(Linear4bit(4, 3), Linear4bit(4, 6))
    modele[0].weight = Params4bit(torch.randn(3, 4), requires_grad=False)
    modele[1].weight = Params4bit(
        torch.zeros(6, 1, dtype=torch.uint8), requires_grad=False
    )
    return modele


def test_couches_exclues_de_la_quantification_redeviennent_lineaires():
    from bitsandbytes.nn import Linear4bit

    modele = merger_non_empaquete()
    poids = modele[0].weight.data.clone()
    assert qwen_vl.reparer_couches_non_quantifiees(modele) == ["0"]
    assert type(modele[0]) is torch.nn.Linear
    assert torch.equal(modele[0].weight, poids)
    assert modele[0].bias is not None
    assert isinstance(modele[1], Linear4bit)


@pytest.fixture
def chargement(monkeypatch):
    """Simule transformers et peft ; renvoie les options reçues par from_pretrained."""
    import peft
    import transformers

    recu = {"reseau": merger_non_empaquete()}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda nom: types.SimpleNamespace(quantization_config={"load_in_4bit": True}),
    )

    def modele(nom, **options):
        recu.update(nom=nom, options=options)
        return recu["reseau"]

    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText, "from_pretrained", modele
    )
    monkeypatch.setattr(
        peft.PeftModel,
        "from_pretrained",
        lambda base, chemin: ("adapté", base, chemin),
    )
    return recu


def test_charger_repare_le_merger_et_ajoute_l_adaptateur(chargement):
    messages = []
    resultat = qwen_vl.charger_qwen_vl("m", adaptateur="lora", suivi=messages.append)
    assert resultat == ("adapté", chargement["reseau"], "lora")
    assert type(chargement["reseau"][0]) is torch.nn.Linear
    assert "quantization_config" not in chargement["options"]
    assert chargement["options"]["device_map"] == {"": 0}
    assert any("merger" in m or "0" in m for m in messages)


def test_charger_sans_adaptateur_renvoie_le_modele_de_base(chargement):
    assert qwen_vl.charger_qwen_vl("m", suivi=lambda m: None) is chargement["reseau"]


def test_charger_sans_gpu_message_clair(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU"):
        qwen_vl.charger_qwen_vl("m", suivi=lambda m: None)
