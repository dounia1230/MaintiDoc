"""Vérifier les pixels envoyés au modèle de vision et le cache des descriptions."""

import base64
from io import BytesIO
from types import SimpleNamespace

from PIL import Image

from maintidoc import config
from maintidoc.models import vlm


def test_description_utilise_les_pixels_et_le_cache(monkeypatch, tmp_path):
    chemin = tmp_path / "figure.png"
    Image.new("RGB", (12, 12), "red").save(chemin)
    monkeypatch.setattr(config, "DATA", tmp_path)
    appels = []

    class ModeleSimule:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages):
            contenu = messages[1].content[1]["image_url"]["url"].split(",", 1)[1]
            with Image.open(BytesIO(base64.b64decode(contenu))) as image:
                appels.append(image.getpixel((0, 0)))
            return SimpleNamespace(text="Un carré rouge.")

    monkeypatch.setattr(vlm, "ChatOllama", ModeleSimule)
    assert vlm.decrire_image(chemin) == "Un carré rouge."
    assert vlm.decrire_image(chemin) == "Un carré rouge."
    assert appels == [(255, 0, 0)]
    Image.new("RGB", (12, 12), "blue").save(chemin)
    vlm.decrire_image(chemin)
    assert appels[-1] == (0, 0, 255) and len(appels) == 2


class Lot(dict):
    """Entrées du processeur : .to() garde le lot sur le CPU des tests."""

    def to(self, appareil):
        self["appareil"] = appareil
        return self


class ProcesseurSimule:
    def __init__(self):
        self.messages = None
        self.images = None
        self.tokenizer = SimpleNamespace(padding_side="right")

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        self.messages = messages
        return "invite"

    def __call__(self, text, images, return_tensors):
        import torch

        self.images = images
        return Lot(input_ids=torch.tensor([[1, 2, 3]]))

    def batch_decode(self, sorties, skip_special_tokens):
        assert sorties.tolist() == [[7, 8]]  # seuls les jetons générés
        return ["  Une pompe bleue.  "]


class ReseauSimule:
    def __init__(self):
        self.options = None

    def generate(self, **options):
        import torch

        self.options = options
        return torch.tensor([[1, 2, 3, 7, 8]])


def image_rouge(tmp_path):
    chemin = tmp_path / "figure.png"
    Image.new("RGB", (12, 12), "red").save(chemin)
    return chemin


def interdire_ollama(monkeypatch):
    def refuser(**kwargs):
        raise AssertionError("Ollama ne doit pas être appelé avec VLM_BACKEND=qwen_vl")

    monkeypatch.setattr(vlm, "ChatOllama", refuser)


def test_ollama_par_defaut_et_signature_inchangee(monkeypatch):
    exemple = (config.ROOT / ".env.example").read_text(encoding="utf-8")
    assert "VLM_BACKEND=ollama" in exemple.splitlines()
    monkeypatch.setattr(config, "VLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "VISION_MODEL", "qwen3.5:4b")
    # Avec Ollama, la signature reste le nom du modèle : cache et index inchangés.
    assert config.signature_vision() == "qwen3.5:4b"


def test_backend_qwen_vl_decrit_l_image_sans_ollama(monkeypatch, tmp_path):
    chemin = image_rouge(tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "VLM_BACKEND", "qwen_vl")
    interdire_ollama(monkeypatch)
    processeur, reseau = ProcesseurSimule(), ReseauSimule()
    monkeypatch.setattr(vlm, "service_qwen_vl", lambda: (reseau, processeur))
    assert vlm.decrire_image(chemin) == "Une pompe bleue."
    systeme, utilisateur = processeur.messages
    assert systeme["content"][0]["text"] == vlm.CONSIGNE_DESCRIPTION
    assert utilisateur["content"][0] == {"type": "image"}
    assert processeur.images[0].getpixel((0, 0)) == (255, 0, 0)
    assert reseau.options["do_sample"] is False
    assert reseau.options["max_new_tokens"] == vlm.JETONS_DESCRIPTION
    assert reseau.options["appareil"] == "cuda"


def test_descriptions_en_cache_separees_par_backend(monkeypatch, tmp_path):
    chemin = image_rouge(tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path)

    class OllamaSimule:
        def __init__(self, **kwargs):
            pass

        def invoke(self, messages):
            return SimpleNamespace(text="Description Ollama.")

    monkeypatch.setattr(vlm, "ChatOllama", OllamaSimule)
    monkeypatch.setattr(config, "VLM_BACKEND", "ollama")
    assert vlm.decrire_image(chemin) == "Description Ollama."
    monkeypatch.setattr(config, "VLM_BACKEND", "qwen_vl")
    monkeypatch.setattr(
        vlm, "service_qwen_vl", lambda: (ReseauSimule(), ProcesseurSimule())
    )
    assert vlm.decrire_image(chemin) == "Une pompe bleue."
    monkeypatch.setattr(config, "QWEN_VL_ADAPTATEUR", "outputs/essai")
    assert config.signature_vision().endswith(":outputs/essai")


def test_backend_inconnu_refuse(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "VLM_BACKEND", "autre")
    try:
        vlm.decrire_image(image_rouge(tmp_path))
    except ValueError as erreur:
        assert "ollama ou qwen_vl" in str(erreur)
    else:
        raise AssertionError("VLM_BACKEND inconnu accepté")


def test_service_qwen_vl_charge_modele_et_adaptateur_une_fois(monkeypatch):
    chargements = []

    def charger(modele, adaptateur=None, suivi=print):
        chargements.append((modele, adaptateur))
        return SimpleNamespace(eval=lambda: None)

    monkeypatch.setattr(vlm, "charger_qwen_vl", charger)
    monkeypatch.setattr(vlm, "charger_processeur", lambda modele: ProcesseurSimule())
    monkeypatch.setattr(config, "QWEN_VL_MODEL", "unsloth/Qwen2.5-VL-3B")
    monkeypatch.setattr(config, "QWEN_VL_ADAPTATEUR", "outputs/essai")
    vlm.service_qwen_vl.cache_clear()
    try:
        reseau, processeur = vlm.service_qwen_vl()
        assert vlm.service_qwen_vl() == (reseau, processeur)
    finally:
        vlm.service_qwen_vl.cache_clear()
    assert chargements == [("unsloth/Qwen2.5-VL-3B", "outputs/essai")]


def test_cle_index_suit_le_backend_de_vision(monkeypatch):
    from maintidoc.retrieval import vector_store

    monkeypatch.setattr(config, "VLM_BACKEND", "ollama")
    ollama = vector_store.cle_index()
    monkeypatch.setattr(config, "VLM_BACKEND", "qwen_vl")
    assert vector_store.cle_index() != ollama
