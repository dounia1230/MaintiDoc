"""Adaptation LoRA de Qwen2.5-VL : lecture de l'export, masquage et traçabilité."""

import json
import re
import types

import pytest
import torch
from PIL import Image

from maintidoc.training import vlm

SYSTEME = "Tu es MAINTiDOC."
REPONSE = '{"reponse":"À droite."}'


def entree(images=("images/a.png",), utilisateur=None):
    debut = "<image>\n" * len(images)
    return {
        "messages": [
            {"role": "system", "content": SYSTEME},
            {
                "role": "user",
                "content": utilisateur or debut + "Extraits :\n\n[1] (x.pdf, p. 2)\nT",
            },
            {"role": "assistant", "content": REPONSE},
        ],
        "images": list(images),
    }


def ecrire_export(dossier, train=(), val=None):
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "maintidoc_train.json").write_text(json.dumps(list(train)), "utf-8")
    if val is not None:
        (dossier / "maintidoc_val.json").write_text(json.dumps(list(val)), "utf-8")


def test_fichiers_export_dossier_ou_fichier(tmp_path):
    ecrire_export(tmp_path, val=[])
    attendu = (tmp_path / "maintidoc_train.json", tmp_path / "maintidoc_val.json")
    assert vlm.fichiers_export(tmp_path) == attendu
    assert vlm.fichiers_export(tmp_path / "maintidoc_train.json") == attendu
    (tmp_path / "maintidoc_val.json").unlink()
    assert vlm.fichiers_export(tmp_path) == (attendu[0], None)
    with pytest.raises(ValueError, match="introuvable"):
        vlm.fichiers_export(tmp_path / "absent")


def test_conversation_au_format_qwen(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"png")
    messages, images = vlm.conversation(entree(), tmp_path)
    assert messages == [
        {"role": "system", "content": [{"type": "text", "text": SYSTEME}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Extraits :\n\n[1] (x.pdf, p. 2)\nT"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": REPONSE}]},
    ]
    assert images == [tmp_path / "images" / "a.png"]
    messages, images = vlm.conversation(entree(images=()), tmp_path)
    assert messages[1]["content"] == [
        {"type": "text", "text": "Extraits :\n\n[1] (x.pdf, p. 2)\nT"}
    ]
    assert images == []


def test_conversation_incoherente_refusee(tmp_path):
    with pytest.raises(ValueError, match="introuvable"):
        vlm.conversation(entree(), tmp_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"png")
    with pytest.raises(ValueError, match="image"):
        vlm.conversation(entree(utilisateur="Pas de balise"), tmp_path)


class FauxProcesseur:
    """Un caractère par jeton ; garde les images reçues."""

    def __init__(self):
        self.images = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False
    ):
        texte = "".join(
            f"<{m['role']}>" + "".join(p.get("text", "#") for p in m["content"])
            for m in messages
        )
        return texte + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, images=None, return_tensors="pt"):
        self.images.append(images)
        ids = [ord(c) for c in text[0]]
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        }


def test_seule_la_reponse_compte_dans_la_perte(tmp_path):
    image = tmp_path / "a.png"
    Image.new("L", (8, 8)).save(image)
    processeur = FauxProcesseur()
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "R1"}]},
    ]
    encode = vlm.encoder(processeur, messages, [image])
    longueur = len("<user>#Q<assistant>R1")
    assert encode["input_ids"].shape == (1, longueur)
    # Logits gardés : la réponse et la position qui prédit son premier jeton.
    assert encode["logits_to_keep"] == 3
    assert encode["labels"].tolist() == [[-100, ord("R"), ord("1")]]
    assert all(i[0].mode == "RGB" for i in processeur.images)


def test_conversations_trop_longues_ecartees_pas_tronquees():
    def message(texte):
        return [
            {"role": "user", "content": [{"type": "text", "text": "Q"}]},
            {"role": "assistant", "content": [{"type": "text", "text": texte}]},
        ]

    # Une réponse tronquée apprendrait un JSON incomplet : on écarte la conversation.
    gardees, ecartees = vlm.encoder_tout(
        FauxProcesseur(), [(message("R"), []), (message("R" * 50), [])], 30
    )
    assert len(gardees) == 1 and ecartees == 1


def test_cibles_lora_seulement_le_modele_de_langue():
    def cible(nom):
        return re.fullmatch(vlm.CIBLES_LORA, nom) is not None

    assert cible("model.language_model.layers.3.self_attn.q_proj")
    assert cible("model.language_model.layers.35.mlp.down_proj")
    assert not cible("model.visual.blocks.0.mlp.down_proj")
    assert not cible("model.visual.blocks.0.attn.qkv")
    assert not cible("lm_head")


def test_arguments_du_test_rapide_et_par_defaut(tmp_path):
    options = vlm.analyseur().parse_args(
        ["--model", "m", "--out", str(tmp_path), "--train", "t", "--max_steps", "20"]
    )
    assert options.max_steps == 20 and options.epochs == 2
    assert options.taux == 2e-4 and options.accumulation == 8
    args = vlm.arguments_entrainement(options, tmp_path, exemples=477, validation=True)
    assert args["max_steps"] == 20 and args["eval_steps"] == 5
    assert args["per_device_train_batch_size"] == 1
    assert args["gradient_accumulation_steps"] == 8
    assert args["bf16"] is True and args["gradient_checkpointing"] is True
    assert args["remove_unused_columns"] is False
    assert args["label_names"] == ["labels"]
    # Sans cela, l'évaluation garde les logits de chaque exemple sur le GPU.
    assert args["prediction_loss_only"] is True
    assert args["metric_for_best_model"] == "eval_loss"
    assert args["greater_is_better"] is False
    complet = vlm.analyseur().parse_args(
        ["--model", "m", "--out", str(tmp_path), "--train", "t"]
    )
    args = vlm.arguments_entrainement(complet, tmp_path, exemples=477, validation=True)
    # 2 epochs de 60 pas (477 conversations, 8 par pas) : 4 évaluations.
    assert args["max_steps"] == -1 and args["eval_steps"] == 30
    sans_val = vlm.arguments_entrainement(complet, tmp_path, 477, validation=False)
    assert sans_val["eval_strategy"] == "no"
    assert sans_val["load_best_model_at_end"] is False


def test_entrainer_trace_le_jeu_et_les_reglages(tmp_path, monkeypatch):
    export = tmp_path / "export"
    ecrire_export(export, train=[entree(images=())] * 3, val=[entree(images=())])
    (export / "export.json").write_text('{"essai_technique": true}', "utf-8")
    recu = {}

    def faux_lancement(options, train, val, sortie, suivi):
        recu.update(train=train, val=val)
        return {"perte_val_initiale": 2.0, "meilleure_perte_val": 1.5}

    monkeypatch.setattr(vlm, "_lancer", faux_lancement)
    sortie = tmp_path / "sortie"
    options = vlm.analyseur().parse_args(
        ["--model", "m", "--out", str(sortie), "--train", str(export)]
    )
    assert vlm.entrainer(options, suivi=lambda m: None) == sortie
    fiche = json.loads((sortie / "entrainement.json").read_text(encoding="utf-8"))
    assert fiche["modele_de_base"] == "m" and fiche["essai_technique"] is True
    assert fiche["export"] == {"essai_technique": True}
    assert fiche["conversations"] == {"train": 3, "val": 1}
    assert len(fiche["empreintes"]["train"]) == 64
    assert fiche["reglages"]["taux"] == 2e-4
    assert fiche["meilleure_perte_val"] == 1.5
    assert len(recu["train"]) == 3 and len(recu["val"]) == 1


def test_modele_deja_quantifie_garde_sa_configuration():
    # quantization_config=None effacerait celle du modèle : ses poids 4 bits
    # empaquetés seraient chargés dans un modèle bf16.
    deja = types.SimpleNamespace(quantization_config={"load_in_4bit": True})
    assert "quantization_config" not in vlm.options_chargement(deja)
    brut = types.SimpleNamespace()
    assert vlm.options_chargement(brut)["quantization_config"].load_in_4bit is True


def test_couches_exclues_de_la_quantification_redeviennent_lineaires():
    from bitsandbytes.nn import Linear4bit, Params4bit

    # transformers 5.27 convertit le merger de la vision, pourtant exclu par la
    # configuration : un Linear4bit dont le poids bf16 n'est pas empaqueté.
    modele = torch.nn.Sequential(Linear4bit(4, 3), Linear4bit(4, 6))
    poids = torch.randn(3, 4)
    modele[0].weight = Params4bit(poids.clone(), requires_grad=False)
    modele[1].weight = Params4bit(
        torch.zeros(6, 1, dtype=torch.uint8), requires_grad=False
    )
    assert vlm.reparer_couches_non_quantifiees(modele) == ["0"]
    assert type(modele[0]) is torch.nn.Linear
    assert torch.equal(modele[0].weight, poids)
    assert modele[0].bias is not None
    assert isinstance(modele[1], Linear4bit)
