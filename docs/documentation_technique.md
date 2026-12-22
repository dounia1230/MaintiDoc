# MAINTiDOC — Documentation technique

Ce document décrit le fonctionnement interne du prototype : composants, parcours d'une question, indexation, sécurité, configuration et tests. Il s'adresse aux développeurs qui reprennent le projet et aux évaluateurs techniques. Pour l'installation, voir [guide_installation.md](guide_installation.md) ; pour le graphe de l'étape 3 en détail, [workflow_langgraph.md](workflow_langgraph.md).

## 1. Vue d'ensemble

```mermaid
flowchart TB
    subgraph Clients
        S[Streamlit<br/>clients/streamlit_app.py]
        B[Bots Discord et Telegram<br/>bot/service.py, discord_bot.py, telegram.py]
        C[Client terminal<br/>clients/cli.py]
    end
    subgraph API[API FastAPI — api/main.py]
        ID[Identité : clé Bearer<br/>security/identite.py]
        LIM[Limites d'appels<br/>security/limites.py]
        APP[Approbation : jeton HMAC<br/>security/jetons.py]
    end
    subgraph Graphe[LangGraph — agents/]
        O{Orchestrateur}
        DOC[Agent documentaire]
        MAINT[Branche maintenance]
        GAR[Agent garantie]
    end
    subgraph MCPD[Serveur MCP documentaire — mcp/server.py]
        RAG[RAG multimodal<br/>retrieval/rag.py]
    end
    subgraph MCPM[Serveur MCP maintenance — mcp/maintenance_serveur.py]
        OUT[get_equipment_history<br/>get_open_tickets<br/>create_ticket]
    end
    S --> API
    B --> API
    C --> Graphe
    API --> Graphe
    O --> DOC & MAINT & GAR
    DOC -->|identité signée| MCPD
    MAINT -->|identité signée + jeton d'approbation| MCPM
    RAG --> QD[(Qdrant<br/>texte + figures)]
    RAG --> OL[Ollama<br/>qwen3.5:4b, bge-m3]
    RAG --> CL[CLIP multilingue]
    OUT --> SQL[(SQLite<br/>parc simulé)]
    ID --> CPT[(SQLite comptes<br/>clés hachées)]
```

- Les clients n'appellent que l'API, par `api/client.py` ; le client terminal fait exception et appelle directement le graphe, pour les démonstrations.
- L'API identifie le compte et transmet l'utilisateur au graphe.
- Les serveurs MCP ne font confiance ni au client ni à l'agent. Ils vérifient l'assertion d'identité signée par l'API, relisent le rôle et les sites dans la base des comptes, et décident eux-mêmes des droits.

## 2. Parcours d'une question documentaire

```mermaid
sequenceDiagram
    participant U as Technicien
    participant A as API
    participant G as Graphe
    participant M as MCP documentaire
    participant R as RAG
    U->>A: POST /questions (clé, question, photo)
    A->>A: compte, limites d'appels
    A->>G: interroger(question, photo, utilisateur)
    G->>G: orchestrateur → agent documentaire
    G->>M: rag_multimodal (en-tête d'identité HMAC)
    M->>M: rôle relu → droits lisibles
    M->>R: repondre_documentation(droits)
    R->>R: description VLM de la photo (si photo)
    R->>R: BM25 + BGE-M3 (filtre droits_acces), RRF et reranker en option
    R->>R: figures : CLIP (photo ou texte)
    R->>R: génération à partir des extraits
    R-->>M: réponse, sources, incertitude, clarification
    M-->>G: texte + « Sources consultées »
    G-->>A: réponse et parcours
    A-->>U: réponse, sources, figures, réserves
```

Points clés :
- **Recherche** (`retrieval/retriever.py`). BM25 français et similarité BGE-M3 choisissent des pages d'ancrage, complétées par les pages voisines. Quand la question cite un modèle qui figure dans le nom d'un fichier (par exemple `l3250`), la recherche reste dans ce manuel. RRF et reranker se règlent avec `RECHERCHE_RRF` et `RECHERCHE_RERANKER`.
- **Figures**. Avec une photo, CLIP la compare aux figures indexées. Sans photo, ce sont les figures des pages retenues ; à défaut, la question encodée par CLIP cherche des figures dans les mêmes manuels.
- **Réserves**. Sans passage retrouvé, la réponse est fixe, sans appel au modèle pour rédiger, et accompagnée d'une question de clarification. Une photo ambiguë déclenche aussi une clarification. Les lignes « Incertitude : » et « Clarification : » du modèle sont extraites dans des champs séparés.
- **Schéma** : `api/schemas.py`, `ReponseDocumentaire` (réponse, sources, incertitude, clarification). Le même schéma sert à l'export d'entraînement de Qwen2.5-VL.

## 3. Indexation

```mermaid
flowchart LR
    P[PDF de data/documents] --> X[pdf_parser.extraire_pdf<br/>texte, tableaux, figures, OCR fra+eng]
    MF[manifest.csv] --> MD[manifeste.metadonnees_document]
    X --> CH[chunking]
    X --> VLM[models/vlm.decrire_image<br/>Ollama ou Qwen2.5-VL]
    MD --> CH
    CH --> E[BGE-M3]
    VLM --> E
    X --> CLIP[CLIP : pixels des figures]
    E --> QT[(Qdrant : collection texte)]
    CLIP --> QF[(Qdrant : collection figures)]
    QT --> V[Point d'état : version active]
    QF --> V
```

- `uv run maintidoc-index` reconstruit l'index dans une nouvelle version, puis publie cette version. Une recherche en cours voit toujours une version complète.
- Les descriptions d'images sont mises en cache selon l'empreinte de l'image et le modèle de vision (`data/descriptions/`).
- `vector_store.cle_index()` sépare les collections selon la configuration des modèles. Tout changement de modèle, de dimension, de découpage ou de format des métadonnées impose une réindexation.
- Ne lancez pas l'indexation en ligne de commande pendant que le serveur MCP documentaire tourne sur le même `QDRANT_PREFIX` ; depuis Streamlit, l'indexation passe par le serveur MCP, qui la sérialise avec les recherches.

## 4. Tickets et approbation

Le graphe s'interrompt (`interrupt`) sur un brouillon ; l'état est gardé dans `graph.MEMOIRE`. L'API (`POST /conversations/{id}/approbation`) vérifie, sous un verrou par conversation :
- que le compte est l'auteur de la demande ;
- que l'empreinte du contenu affiché correspond au brouillon ;
- que le rôle permet de créer un ticket ;
- que le brouillon n'a pas expiré (15 minutes).

Elle signe ensuite un jeton d'approbation (HMAC, 2 minutes) lié au contenu exact et au compte, puis reprend le graphe. Le serveur de maintenance revérifie le jeton, les sites et l'idempotence avant d'écrire. Détails et diagramme : [workflow_langgraph.md](workflow_langgraph.md).

## 5. Sécurité

| Mesure | Où |
| --- | --- |
| Clés d'accès hachées (SHA-256), comparées à temps constant | `security/comptes.py` |
| Rôles `technicien` < `chef_equipe` < `admin`, droits documentaires cumulatifs ; import de PDF et indexation réservés au chef d'équipe et à l'admin (403) | `security/roles.py`, `security/identite.py` |
| Assertion d'identité HMAC (5 minutes) vers les serveurs MCP | `security/jetons.py`, `mcp/identite.py` |
| Filtre Qdrant `metadata.droits_acces` appliqué par le serveur MCP | `retrieval/vector_store.py`, `mcp/server.py` |
| Jeton d'approbation lié au contenu et au compte ; idempotence | `security/jetons.py`, `mcp/maintenance_outils.py` |
| Liaison Discord ou Telegram par code à usage unique, clé propre au canal ; bot Discord installé sur le compte de l'utilisateur, en message privé seulement ; il envoie après le texte les figures marquées `citee` par l'API (page citée dans la réponse) | `security/liaisons.py`, `bot/discord_bot.py` |
| Limites d'appels par compte (429), par adresse pour la liaison | `security/limites.py`, `api/main.py` |
| Données non fiables délimitées (extraits, descriptions, historique), agent documentaire sans outil d'action | `retrieval/rag.py`, `agents/maintenance.py` |
| Hôtes et origines autorisés (rebond DNS) sur l'API et les serveurs MCP | `api/main.py`, `mcp/ecoute.py` |
| Secrets uniquement dans `.env` ; image Docker sans secret ni données | `.gitignore`, `.dockerignore` |

## 6. Configuration

Toutes les variables sont dans `.env` (modèle : `.env.example`).

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `OLLAMA_URL`, `CHAT_MODEL`, `VISION_MODEL` | `http://localhost:11434`, `qwen3.5:4b` | Modèle de génération et de description d'images |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `bge-m3`, `1024` | Embeddings texte |
| `CLIP_MODEL`, `CLIP_CHECKPOINT` | `xlm-roberta-base-ViT-B-32`, `laion5b_s13b_b90k` | CLIP multilingue |
| `VLM_BACKEND`, `QWEN_VL_MODEL`, `QWEN_VL_ADAPTATEUR` | `ollama`, Qwen2.5-VL-3B 4 bits, vide | Description d'images par Qwen2.5-VL (option) |
| `RERANKER_MODEL`, `RECHERCHE_RRF`, `RECHERCHE_RERANKER` | `BAAI/bge-reranker-v2-m3`, `0`, `0` | Fusion et reranking |
| `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_PREFIX` | `http://127.0.0.1:6333`, vide, `maintidoc` | Qdrant |
| `MCP_URL`, `MAINTENANCE_MCP_URL`, `MCP_ECOUTE`, `API_URL` | ports 24001, 24002, `127.0.0.1`, 8010 | Adresses des services |
| `OCR_TESSDATA`, `OCR_LANGUES`, `OCR_DPI` | `data/modeles/tessdata`, `fra+eng`, `300` | OCR |
| `LIMITE_QUESTIONS_MINUTE`, `LIMITE_REQUETES_MINUTE`, `LIMITE_BOT_MINUTE` | `10`, `120`, `20` | Limites d'appels |
| `MAINTIDOC_SECRET` | aucun (obligatoire) | Secret HMAC partagé par l'API et les serveurs MCP |
| `DISCORD_BOT_TOKEN` | vide | Jeton du bot Discord |
| `TELEGRAM_BOT_TOKEN` | vide | Jeton du bot Telegram |

Les chemins de données passent par `config.dossier(...)` et `config.DATA`, lus au moment de l'appel.

## 7. Adaptation du reranker et de Qwen2.5-VL

```mermaid
flowchart LR
    IX[(Index Qdrant)] --> GEN[maintidoc-dataset generer<br/>2 questions FR + 1 EN par passage]
    GEN --> NEG[négatifs : BM25 + BGE-M3, RRF,<br/>filtrés par bge-reranker-v2-m3]
    NEG --> EX[(exemples.jsonl<br/>statut a_verifier)]
    EX --> VER[maintidoc-dataset verifier<br/>vérification humaine]
    VER --> EXP[exports reranker et LLaMA-Factory]
    EXP --> TR[maintidoc-reranker entrainer]
    TR --> EV[maintidoc-reranker evaluer<br/>nDCG@5, MRR@10]
    EXP --> QV[train_qwen_vl_local.py<br/>LoRA Qwen2.5-VL]
    QV --> EQV[evaluate_qwen_vl<br/>3B, 3B + LoRA, 7B]
```

Les partitions sont stables (empreinte du passage) ; les quasi-doublons restent dans la même partition, et les exemples existants ne sont jamais modifiés par une nouvelle génération. Un entraînement réel exige des exemples vérifiés et un arbre git propre ; `--essai-technique` permet de tester la chaîne sur des exemples non vérifiés, et le résultat est signalé comme tel.

## 8. Tests et évaluation

- `uv run pytest -q` : environ 495 tests, sans Ollama ni serveur Qdrant (modèles simulés, Qdrant en mémoire).
- `RUN_QDRANT_TESTS=1` : tests sur un serveur Qdrant ; `RUN_MODEL_TESTS=1` : parcours réel avec les modèles.
- `python -m maintidoc.evaluation.banc` : 158 scénarios de bout en bout ; rapport de latence, de citations vérifiables, de sécurité et de ressources.
- Conventions de test : remplacer un collaborateur sur le module qui l'importe, rediriger les fichiers avec `monkeypatch.setattr(config, "DATA", tmp_path)` ; voir `CLAUDE.md`.

## 9. Étendre le prototype

- **Ajouter des documents** : déposer le PDF dans `data/documents/`, ajouter sa ligne au manifeste (famille, équipement, version, droits), puis réindexer.
- **Changer de modèle** : modifier `.env`, puis réindexer ; la clé d'index change d'elle-même.
- **Ajouter une commande au bot** : une méthode dans `ServiceBot`, qui renvoie le texte à envoyer, et un gestionnaire dans `creer_routeur`.
- **Brancher une vraie GMAO** : remplacer `mcp/maintenance_outils.py` et `database/maintenance.py` en gardant les contrôles d'identité, de sites et de jeton.

## 10. Limites connues

- Les réponses viennent d'un modèle de 4 milliards de paramètres. Elles peuvent être incomplètes ou mal formulées : la citation de la page permet de vérifier.
- Les seuils de similarité photo (0,75 et marge 0,02) ne sont pas calibrés sur de vraies photos. Observé sur quelques essais : une figure de manuel recadrée et recompressée retrouve sa figure vers 0,83-0,85, une page de texte sans figure correspondante reste vers 0,60-0,64. Sous le seuil, les figures retrouvées par CLIP ne sont pas transmises au modèle.
- Pas de mémoire de conversation : chaque question est indépendante.
- Le jeu d'adaptation n'est pas encore vérifié : le reranker adapté et la comparaison des métriques (L2.4, L2.5) restent à produire.
- Les limites d'appels et l'état des brouillons sont en mémoire : un redémarrage de l'API les efface.
