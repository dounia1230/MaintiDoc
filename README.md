# MAINTiDOC

MAINTiDOC est un assistant local pour les techniciens de maintenance. Il répond aux questions sur les manuels d'équipement, retrouve les pages et figures utiles à partir d'une photo et prépare des tickets soumis à l'approbation du technicien. Le parc et les tickets fournis servent à la démonstration.

## Démarrage rapide

**Prérequis** · Python 3.11+, uv, Docker avec Compose et Ollama. Exécutez les commandes suivantes dans PowerShell depuis la racine du dépôt.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d qdrant
ollama pull bge-m3
ollama pull qwen3.5:4b
```

Au premier démarrage, générez le secret ci-dessous et copiez sa valeur dans `MAINTIDOC_SECRET` dans `.env`. Initialisez ensuite les comptes et préparez le corpus. Conservez les clés de compte affichées à l'initialisation.

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
uv run maintidoc-comptes init
uv run python scripts/telecharger_corpus.py
uv run maintidoc-index
```

Le script récupère les PDF dont l'URL figure dans le [manifeste](data/documents/manifest.csv) et génère les fiches fictives. Vous pouvez aussi déposer vos PDF dans `data/documents/`. Qdrant et Ollama doivent tourner pendant l'indexation. Pour reconstruire l'index en ligne de commande, arrêtez le MCP documentaire qui utilise le même préfixe Qdrant.

Lancez les services suivants dans des terminaux distincts.

| Service | Commande | Adresse locale |
| --- | --- | --- |
| MCP documentaire | `uv run maintidoc-mcp` | `127.0.0.1:24001/mcp` |
| MCP de maintenance | `uv run maintidoc-maintenance` | `127.0.0.1:24002/mcp` |
| API FastAPI | `uv run maintidoc-api` | `127.0.0.1:8010/docs` |
| Streamlit | `uv run streamlit run clients/streamlit_app.py` | `127.0.0.1:8503` |

Ouvrez [Streamlit](http://127.0.0.1:8503) et collez une clé de compte dans la barre latérale. Le [guide d'installation](docs/guide_installation.md) couvre Docker Compose, les paramètres réseau et les bots.

## Utilisation

- **Manuels et photos.** Précisez le modèle, par exemple « Comment retirer un bourrage sur une Epson ET-2850 ? ». Vous pouvez joindre une photo. Les réponses suivent la langue de la question, en français ou en anglais. Le volet **Sources consultées** donne les fichiers et pages à vérifier.
- **Maintenance.** Utilisez l'identifiant complet du parc, par exemple `IMP-CASA-01`. Dans Streamlit, **Maintenance → Consulter** affiche l'historique et les tickets ouverts. Une demande de réparation peut donner lieu à un brouillon. Relisez le titre et la description puis approuvez ou annulez. Le brouillon expire après 15 minutes.
- **Discord et Telegram.** Configurez le jeton du bot, puis lancez `uv run maintidoc-discord` ou `uv run maintidoc-bot`. Dans Streamlit, **Lier une messagerie** génère la commande `/start` à envoyer au bot. Discord s'utilise en message privé. `/ask` interroge les manuels, `/history IMP-CASA-01` consulte l'historique et `/tickets IMP-CASA-01` liste les tickets ouverts.

Les droits documentaires dépendent du rôle, et les historiques et tickets sont limités aux sites du compte. L'ajout et l'indexation des PDF dans Streamlit sont réservés aux chefs d'équipe et aux administrateurs. Voir le [guide utilisateur](docs/guide_utilisateur.md) pour les commandes et un exemple de ticket.

## Architecture

Streamlit et les bots appellent FastAPI. LangGraph oriente les demandes documentaires vers le MCP documentaire et les consultations d'équipement vers le MCP de maintenance. La maintenance utilise SQLite. Qdrant stocke les passages et les figures extraits des PDF.

| Composant | Rôle |
| --- | --- |
| BM25 et BGE-M3 | Rechercher les passages par mots-clés et similarité sémantique |
| CLIP multilingue | Retrouver les figures visuellement proches d'une photo ou liées à une question |
| Modèle de vision | Décrire les figures des manuels et les photos jointes |
| Reranker facultatif | Reclasser les passages retrouvés avant la génération |
| Ollama avec `qwen3.5:4b` | Interpréter la demande et rédiger la réponse avec les références |

<details>
<summary>Graphe LangGraph</summary>

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	orchestrateur(orchestrateur)
	agent_documentaire(agent_documentaire)
	agent_garantie(agent_garantie)
	identifier_equipement(identifier_equipement)
	consulter_maintenance(consulter_maintenance)
	analyser_demande(analyser_demande)
	attendre_approbation(attendre_approbation)
	enregistrer_ticket(enregistrer_ticket)
	__end__([<p>__end__</p>]):::last
	__start__ --> orchestrateur;
	agent_documentaire --> orchestrateur;
	agent_garantie --> orchestrateur;
	analyser_demande -.-> attendre_approbation;
	analyser_demande -.-> orchestrateur;
	attendre_approbation -.-> enregistrer_ticket;
	attendre_approbation -.-> orchestrateur;
	consulter_maintenance -.-> analyser_demande;
	consulter_maintenance -.-> orchestrateur;
	enregistrer_ticket -.-> attendre_approbation;
	enregistrer_ticket -.-> orchestrateur;
	identifier_equipement -.-> consulter_maintenance;
	identifier_equipement -.-> orchestrateur;
	orchestrateur -. &nbsp;fin&nbsp; .-> __end__;
	orchestrateur -. &nbsp;documentation&nbsp; .-> agent_documentaire;
	orchestrateur -. &nbsp;garantie&nbsp; .-> agent_garantie;
	orchestrateur -. &nbsp;maintenance&nbsp; .-> identifier_equipement;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

</details>

La [documentation technique](docs/documentation_technique.md) détaille les services et le stockage. Le [workflow LangGraph](docs/workflow_langgraph.md) décrit le routage, la validation humaine et l'enregistrement des tickets.

## Corpus et modèles

Réindexez quand le corpus, l'extraction, les embeddings ou la configuration des descriptions visuelles changent. Les réglages du reranker, les invites de réponse et les changements d'interface s'appliquent via le code et la configuration des services.

### OCR des PDF scannés

PyMuPDF utilise Tesseract sur les pages dont la couche texte est insuffisante. Placez les fichiers de langue `fra.traineddata` et `eng.traineddata` dans `data/modeles/tessdata/`, ou réglez `OCR_TESSDATA` dans `.env`.

```powershell
New-Item -ItemType Directory -Force data/modeles/tessdata
Invoke-WebRequest https://github.com/tesseract-ocr/tessdata/raw/main/fra.traineddata -OutFile data/modeles/tessdata/fra.traineddata
Invoke-WebRequest https://github.com/tesseract-ocr/tessdata/raw/main/eng.traineddata -OutFile data/modeles/tessdata/eng.traineddata
```

### Adaptation et évaluation

```powershell
uv run maintidoc-dataset generer --famille imprimante --source "epson*" --maintenance
uv run maintidoc-dataset verifier --par "Votre nom"
uv run maintidoc-dataset exporter
uv run maintidoc-reranker entrainer
uv run maintidoc-reranker evaluer --version reranker-001
```

Pour une revue en équipe, utilisez `maintidoc-dataset lots`, `verifier --fichier` puis `fusionner`. Le mode `--essai-technique` permet de tester la chaîne avec des exemples en attente de vérification. Pour activer un reranker entraîné, donnez à `RERANKER_MODEL` le chemin de son dossier `modele`, puis activez `RECHERCHE_RERANKER`.

Les commandes suivantes entraînent un adaptateur Qwen2.5-VL sur l'export validé et évaluent ses réponses.

```powershell
uv run python train_qwen_vl_local.py --model unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit --train data/datasets/llamafactory --out outputs/maintidoc-qwen25vl-3b-lora
uv run python -m maintidoc.training.evaluate_qwen_vl --export data/datasets/llamafactory --adaptateur outputs/maintidoc-qwen25vl-3b-lora --out outputs/evaluation-qwen-vl
```

Le backend de vision par défaut est Ollama. Pour déployer l'adaptateur sur un GPU CUDA, réglez `VLM_BACKEND=qwen_vl` et `QWEN_VL_ADAPTATEUR=outputs/maintidoc-qwen25vl-3b-lora` dans `.env`. Construisez l'index correspondant avec les mêmes réglages avant de redémarrer les services. Le jeu d'entraînement, les modèles et les sorties restent locaux.

## Vérification

```powershell
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
docker compose config --quiet
```

Les tests courants simulent les modèles. `RUN_QDRANT_TESTS=1` ajoute le stockage en HTTP et `RUN_MODEL_TESTS=1` active les tests avec modèles réels. Sur une installation déjà indexée, `uv run maintidoc-banc --limite 10` lance un échantillon du banc de bout en bout.

| Document | Contenu |
| --- | --- |
| [Note de cadrage](docs/L1.1_note_de_cadrage.md) | Périmètre du prototype et objectifs |
| [Guide d'installation](docs/guide_installation.md) | Installation locale, Compose, comptes et bots |
| [Guide utilisateur](docs/guide_utilisateur.md) | Questions, photos, historiques, tickets et messagerie |
| [Documentation technique](docs/documentation_technique.md) | Architecture, données, API et intégrations |
| [Rapport de tests](docs/L1.6_rapport_tests.md) | Couverture, résultats et limites de l'évaluation |
| [Livrables](docs/livrables.md) | État des travaux par étape |
