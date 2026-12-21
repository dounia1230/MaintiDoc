# Guide d'installation de MAINTiDOC (livrable L4.3)

Ce guide installe le prototype sur un poste, soit directement avec uv, soit avec Docker Compose. Il s'adresse à la personne qui installe ou évalue le projet : aucune connaissance du code n'est nécessaire.

## Versions figées

| Composant | Version | Où elle est fixée |
| --- | --- | --- |
| Python | 3.11 (image : 3.11.14-slim-bookworm) | `pyproject.toml`, `Dockerfile` |
| uv | 0.11.14 | `Dockerfile` (testé localement avec la même version) |
| Dépendances Python | versions exactes du fichier de verrouillage | `uv.lock` (installation `--frozen`) |
| PyTorch | roues CUDA 13.2 (Windows et Linux) | `pyproject.toml`, index `pytorch-cu132` |
| Qdrant | v1.20.2 | `docker-compose.yml` |
| Ollama | 0.40.22 | `docker-compose.yml` (profil `ollama`) |
| Modèles Ollama | `qwen3.5:4b` (réponses et descriptions), `bge-m3` (embeddings, dimension 1024) | `.env` |
| CLIP | `xlm-roberta-base-ViT-B-32`, poids `laion5b_s13b_b90k` (licence MIT) | `.env` |
| Reranker | `BAAI/bge-reranker-v2-m3` | `.env` (`RERANKER_MODEL`) |
| Bot Discord | discord.py 2.7.1 | `uv.lock` |
| Bot Telegram | aiogram 3.34.0 | `uv.lock` |

Les modèles Hugging Face (CLIP, reranker, Qwen2.5-VL facultatif) se téléchargent au premier usage, dans le cache de l'utilisateur ou dans le volume `modeles_hf` de Compose.

## Matériel

- Un GPU NVIDIA est recommandé. Le prototype a été développé sur un GPU de 8 Go : Ollama (`qwen3.5:4b`), l'adaptation du reranker et l'essai LoRA de Qwen2.5-VL 3B 4 bits y tiennent l'un après l'autre, pas en même temps.
- Sans GPU, tout fonctionne sur CPU, beaucoup plus lentement (la description des figures à l'indexation surtout).
- Disque : environ 15 Go pour l'environnement Python et les modèles, plus le corpus (environ 110 Mo de PDF) et l'index.

## Secrets

Les secrets vont dans `.env`, à la racine, jamais dans le dépôt (le fichier est ignoré par git et par l'image Docker).

```powershell
Copy-Item .env.example .env
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"   # à coller dans MAINTIDOC_SECRET
```

- `MAINTIDOC_SECRET` (32 caractères au moins) signe l'identité transmise aux serveurs MCP et les jetons d'approbation des tickets. L'API et les deux serveurs MCP doivent avoir la même valeur.
- `DISCORD_BOT_TOKEN` : seulement pour le bot Discord (voir [Bot Discord](#bot-discord)).
- `TELEGRAM_BOT_TOKEN` : seulement pour le bot Telegram, jeton donné par @BotFather.

## Option A : installation locale avec uv

Prérequis : [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/) et Docker (pour Qdrant seul).

```powershell
uv sync                                         # environnement Python exact (uv.lock)
docker compose up -d qdrant                     # Qdrant sur 127.0.0.1:6333
ollama pull qwen3.5:4b; ollama pull bge-m3
uv run maintidoc-comptes init                   # affiche les clés des comptes de démonstration, une seule fois
uv run python scripts/telecharger_corpus.py     # PDF publics du manifeste et fiches internes fictives
uv run maintidoc-index                          # indexation (longue : description de chaque figure)
```

Pour l'OCR des pages scannées, placez `fra.traineddata` et `eng.traineddata` dans `data/modeles/tessdata/` (voir le README, section « OCR des PDF scannés »).

Démarrage, chaque service dans son terminal :

```powershell
uv run maintidoc-mcp            # serveur MCP documentaire, 127.0.0.1:24001
uv run maintidoc-maintenance    # serveur MCP de maintenance simulé, 127.0.0.1:24002
uv run maintidoc-api            # API, http://127.0.0.1:8010/docs
uv run streamlit run clients/streamlit_app.py   # interface, http://127.0.0.1:8503
uv run maintidoc-discord        # facultatif : bot Discord
uv run maintidoc-bot            # facultatif : bot Telegram
```

Ne lancez pas `maintidoc-index` pendant que le serveur MCP documentaire tourne sur le même `QDRANT_PREFIX`. Une fois les services démarrés, un chef d'équipe réindexe depuis Streamlit (« Indexer les PDF »).

## Option B : Docker Compose

Une seule image (`maintidoc:0.1.0`) sert l'API, les deux serveurs MCP, Streamlit et le bot ; seule la commande change.

```powershell
Copy-Item .env.example .env                     # puis renseignez MAINTIDOC_SECRET
docker compose build                            # image Python 3.11.14 + dépendances de uv.lock
docker compose run --rm api maintidoc-comptes init
docker compose up -d                            # qdrant, mcp, maintenance, api, streamlit
```

- Interfaces : API sur http://127.0.0.1:8010/docs, Streamlit sur http://127.0.0.1:8503. Seuls ces deux ports sont publiés, et seulement sur l'hôte local. Les serveurs MCP ne sont joignables que depuis le réseau Compose.
- `./data` est monté dans les conteneurs : comptes, corpus, base de maintenance et index de figures sont partagés avec une installation locale.
- **Ollama sur l'hôte** (par défaut) : les conteneurs l'appellent sur `http://host.docker.internal:11434`.
- **Ollama en conteneur** : ajoutez `OLLAMA_URL_CONTENEURS=http://ollama:11434` à `.env`, puis :

  ```powershell
  docker compose --profile ollama up -d
  docker compose exec ollama ollama pull qwen3.5:4b
  docker compose exec ollama ollama pull bge-m3
  ```

  Le service réserve le GPU NVIDIA (pilote et NVIDIA Container Toolkit requis).
- **Bots** : `docker compose --profile bot up -d discord` (ou `bot` pour Telegram, ou les deux sans nom de service), avec le jeton correspondant dans `.env`.
- **Indexation** : depuis Streamlit avec un compte chef d'équipe, ou `docker compose stop mcp`, puis `docker compose run --rm mcp maintidoc-index`, puis `docker compose start mcp`.
- Sous Linux, le dossier `data/` doit être accessible en écriture à l'utilisateur 1000, celui des conteneurs.

## Bot Discord

La feuille de route demande un bot Telegram ou Discord (L4.1) ; les deux partagent la même logique et les mêmes contrôles.

1. Sur https://discord.com/developers/applications : **New Application**, puis onglet **Bot** : **Reset Token**, et copiez le jeton dans `.env` (`DISCORD_BOT_TOKEN=…`), jamais dans le dépôt. Aucune intention privilégiée n'est nécessaire (« Message Content » peut rester désactivé).
2. Onglet **Installation** : dans « Installation Contexts », cochez **User Install** et décochez **Guild Install** ; dans « Default Install Settings », portée `applications.commands` pour User Install. Enregistrez. Le bot ne sera installé sur aucun serveur : chacun l'ajoute à son propre compte.
3. Ouvrez le lien d'installation (« Discord Provided Link » de la même page, ou `https://discord.com/oauth2/authorize?client_id=<ID de l'application>&integration_type=1&scope=applications.commands`) et choisissez **Ajouter à mes applications**.
4. Lancez l'API et les deux serveurs MCP, puis `uv run maintidoc-discord`. Le bot apparaît en ligne ; ouvrez un message privé avec lui (depuis **Applications** ou son profil). Les commandes slash ne fonctionnent que dans ce message privé ; le bot comprend aussi les commandes tapées en texte (`/approve`, `/history IMP-CASA-01`).

## Vérification

```powershell
$cle = "<clé d'un compte>"
Invoke-RestMethod http://127.0.0.1:8010/health -Headers @{ Authorization = "Bearer $cle" }
uv run pytest -q                                # tests sans Ollama ni serveur Qdrant
```

`/health` renvoie `ok` quand Ollama, Qdrant et le serveur MCP documentaire répondent, `degrade` sinon, avec le détail par service.

## Dépannage

| Symptôme | Cause probable et correction |
| --- | --- |
| « Aucun compte configuré » | Lancez `maintidoc-comptes init` (ou `docker compose run --rm api maintidoc-comptes init`). |
| « Base documentaire vide » | L'indexation n'a pas été faite pour la configuration de modèles actuelle : relancez-la. |
| `/health` signale Ollama absent depuis Compose | Sous Linux, Ollama de l'hôte n'écoute par défaut que sur 127.0.0.1 : définissez `OLLAMA_HOST=0.0.0.0` sur l'hôte, ou utilisez le profil `ollama`. |
| 421 « Invalid Host header » d'un serveur MCP | L'URL appelée ne correspond pas à `MCP_URL` ou `MAINTENANCE_MCP_URL` : gardez les valeurs de `docker-compose.yml`. |
| 429 « Trop de requêtes » | Limites par compte : `LIMITE_QUESTIONS_MINUTE`, `LIMITE_REQUETES_MINUTE`, `LIMITE_BOT_MINUTE` dans `.env`. |
| Le bot ne démarre pas | `DISCORD_BOT_TOKEN` ou `TELEGRAM_BOT_TOKEN` absent de `.env`. |
| Les commandes slash n'apparaissent pas dans Discord | Application non ajoutée à votre compte (User Install), ou publication encore en cours : relancez Discord. Les commandes tapées en texte fonctionnent en attendant. |
