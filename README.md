# MAINTiDOC — Assistant documentaire multimodal et agentique

Assistant documentaire local pour la maintenance : questions sur des manuels PDF, réponses avec références aux pages, recherche de figures à partir d'une photo, consultation d'un registre de garanties fictif et tickets de maintenance créés seulement après approbation humaine, sur un parc simulé.

L'architecture cible fournie pour MAINTiDOC s'adresse aux **techniciens et responsables de maintenance**. Elle prévoit une interface Web et des bots de messagerie, une API sécurisée, un RAG multimodal, un superviseur LangGraph et des outils MCP permettant de préparer des tickets soumis à validation humaine. Le dépôt contient actuellement le socle documentaire, le routage agentique et le workflow de maintenance avec approbation humaine ; les composants restant à construire sont identifiés ci-dessous.

Cette version reprend les fonctionnalités déjà réalisées dans [Agentic-AI-MCP](https://github.com/dounia1230/Agentic-AI-MCP/tree/48781917a48a68ad1b34dc72036e5178f2e63b8b), avec **BGE-M3 à la place de Nomic** et **Qdrant à la place de PGVector**. Elle conserve LangChain, LangGraph, MCP, LlamaIndex/PyMuPDF, le VLM local et Streamlit.

## Fonctionnalités actuelles

- Importer des manuels PDF et extraire leur texte, leurs tableaux et leurs figures.
- Poser une question technique et recevoir une réponse accompagnée des fichiers et pages consultés.
- Décrire les figures des manuels avec un VLM local et les retrouver à partir d'une photo avec CLIP.
- Orienter les demandes vers un agent documentaire ou un agent de garantie avec LangGraph.
- Consulter un registre de garanties fictif, en lecture seule.
- Piloter l'indexation et les questions documentaires via un serveur MCP Streamable HTTP.
- Se connecter avec une clé de compte : rôles technicien, chef d'équipe et administrateur, droits par site.
- Consulter l'historique et les tickets ouverts d'un équipement du parc simulé, puis créer un ticket seulement après l'approbation explicite du brouillon affiché.

## Architecture cible

Le diagramme reprend les couches du schéma MAINTiDOC fourni. **Vert : composant présent ; bleu : composant partiel ou différent de la cible ; orange pointillé : composant prévu.** Un composant présent ne signifie pas que tous les critères de validation du projet sont acquis. Le tableau après le diagramme précise les écarts avec le code actuel.

[![Architecture cible MAINTiDOC](assets/architecture.svg)](assets/architecture.svg)

<details>
<summary>Voir le diagramme Mermaid</summary>

```mermaid
%%{init: {"theme": "base", "fontFamily": "Inter, Segoe UI, Arial, sans-serif", "themeVariables": {"fontSize": "15px", "primaryColor": "#FFFFFF", "primaryTextColor": "#0F172A", "primaryBorderColor": "#CBD5E1", "lineColor": "#64748B", "secondaryColor": "#F8FAFC", "tertiaryColor": "#F1F5F9", "clusterBkg": "#F8FAFC", "clusterBorder": "#CBD5E1", "edgeLabelBackground": "#FFFFFF"}, "flowchart": {"curve": "linear", "nodeSpacing": 40, "rankSpacing": 72, "padding": 22, "diagramPadding": 28, "htmlLabels": true, "useMaxWidth": true}, "themeCSS": ".cluster-label text, .cluster-label span { font-weight: 650; font-size: 17px; } .edgeLabel { font-size: 13px; } .nodeLabel { line-height: 1.5; }"}}%%
flowchart TD
    Utilisateurs["Techniciens et responsables de<br/>maintenance"]

    subgraph Clients["Clients utilisateurs"]
        direction LR
        Web["Interface Web Streamlit"]
        Telegram["Bot Telegram"]
        Discord["Bot Discord"]
    end

    subgraph Securite["Couche API et sécurité"]
        direction LR
        Auth["Authentification et autorisation<br/>JWT / OAuth, rôles et<br/>permissions"]
        API["API REST FastAPI<br/>Questions, uploads et validation<br/>humaine"]
        Sessions["Utilisateurs et sessions<br/>Comptes liés, historique, tokens<br/>d'approbation"]
        Traces["Observabilité et traçabilité<br/>Requêtes, outils et tickets"]
    end

    subgraph Ingestion["Ingestion et gestion du corpus"]
        direction TB
        Sources["PDF, images et manuels"]
        Extraction["PyMuPDF et OCR<br/>Texte, figures et tableaux"]
        Decoupage["Découpage et enrichissement<br/>Page, équipement, version et<br/>droits"]
        Embeddings["Embeddings textuels BGE-M3<br/>et visuels CLIP"]
        Sources --> Extraction --> Decoupage --> Embeddings
    end

    subgraph Orchestration["Orchestration agentique<br/>LangGraph"]
        direction TB
        Conversation["Gestion de la conversation"]
        Superviseur["Superviseur et planificateur<br/>Analyse, étapes, appels d'outils<br/>et clarifications"]
        Verification["Vérification et structuration<br/>Références, Pydantic et<br/>incertitudes"]
        Sortie["Réponse sourcée, clarification<br/>ou brouillon de ticket"]
        Approbation["Approbation humaine explicite<br/>Liée au contenu exact et à<br/>l'utilisateur"]
        Conversation --> Superviseur
        Superviseur --> Verification --> Sortie
        Sortie -->|Brouillon de ticket| Approbation
    end

    subgraph RAG["RAG multimodal"]
        direction LR
        RechercheTexte["Recherche textuelle<br/>BGE-M3, BM25 et filtres de<br/>permissions"]
        RechercheVisuelle["Recherche texte-image<br/>CLIP multilingue, figures et<br/>schémas"]
        Fusion["Fusion Reciprocal Rank Fusion<br/>et reranker multilingue adapté"]
        RechercheTexte --> Fusion
        RechercheVisuelle --> Fusion
    end

    subgraph Vision["Modèle vision-langage à poids<br/>ouverts"]
        VLM["Cible : Qwen2.5-VL-7B-Instruct<br/>Analyse d'images et génération<br/>multimodale"]
    end

    subgraph Maintenance["Outils MCP de maintenance"]
        direction LR
        ClientMCP["Client MCP dans LangGraph"]
        ServeurMCP["Serveur MCP<br/>Historique et tickets ouverts<br/>Création de ticket après<br/>approbation"]
        ClientMCP <--> ServeurMCP
    end

    subgraph Stockage["Stockage et bases de données"]
        direction LR
        Qdrant[("Qdrant<br/>Vecteurs textuels et visuels")]
        PostgreSQL[("PostgreSQL<br/>Métadonnées, utilisateurs,<br/>permissions, conversations et tickets")]
        MinIO[("MinIO<br/>Documents, images et figures")]
        Modeles["Stockage et cache des modèles<br/>Poids VLM et reranker, Hugging<br/>Face"]
    end

    subgraph Exploitation["Suivi, évaluation et déploiement"]
        direction LR
        MLflow["MLflow<br/>Expériences, versions, nDCG et<br/>MRR"]
        Docker["Docker Compose<br/>Services et environnements<br/>reproductibles"]
        Monitoring["Monitoring et logs<br/>Prometheus / Grafana, latence et<br/>GPU"]
    end

    Utilisateurs --> Web & Telegram & Discord
    Web & Telegram & Discord --> Auth
    Auth --> API
    API <--> Sessions
    API --> Traces
    API -->|Documents| Sources
    API --> Conversation
    Approbation -->|Reprise approuvée| API
    Sortie -->|Réponse au client| API
    Superviseur <--> Fusion
    Superviseur <--> VLM
    Superviseur <--> ClientMCP
    Embeddings --> Qdrant
    RechercheTexte <--> Qdrant
    RechercheVisuelle <--> Qdrant
    Sources --> MinIO
    Decoupage --> PostgreSQL
    Sessions <--> PostgreSQL
    ServeurMCP <--> PostgreSQL
    ServeurMCP -.-> Traces
    Modeles --> VLM & Fusion
    Fusion -.-> MLflow
    Traces --> Monitoring
    Docker -.-> API & Qdrant & ServeurMCP

    classDef present fill:#F0FDF4,stroke:#15803D,stroke-width:1.5px,color:#14532D,rx:10,ry:10
    classDef partiel fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A5F,rx:10,ry:10
    classDef prevu fill:#FFFBF5,stroke:#B7791F,stroke-width:1.2px,stroke-dasharray:6 4,color:#713F12,rx:10,ry:10
    class Sources,Embeddings,Qdrant present
    class Web,Telegram,Discord,Extraction,Decoupage,Superviseur,Sortie,RechercheTexte,RechercheVisuelle,VLM,ClientMCP,ServeurMCP,Docker,API partiel
    class Auth,Sessions,Traces,Conversation,Verification,Approbation,Fusion,PostgreSQL,MinIO,Modeles,MLflow,Monitoring prevu

    style Utilisateurs fill:#0F2747,stroke:#0F2747,stroke-width:2px,color:#FFFFFF,rx:14,ry:14
    style Superviseur fill:#DBEAFE,stroke:#1D4ED8,stroke-width:2.5px,color:#172554,rx:12,ry:12
    style Clients fill:#F8FAFC,stroke:#CBD5E1,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Securite fill:#FBFAF8,stroke:#D9D3C8,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Ingestion fill:#F7FAFC,stroke:#B8CBD9,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Orchestration fill:#F2F6FC,stroke:#93AFCF,stroke-width:1.5px,color:#0F2747,rx:14,ry:14
    style RAG fill:#F7FAFC,stroke:#B8CBD9,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Vision fill:#F7FAF8,stroke:#B8CFC1,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Maintenance fill:#F8F9FC,stroke:#BFC8DB,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Stockage fill:#F8FAFC,stroke:#CBD5E1,stroke-width:1px,color:#0F2747,rx:14,ry:14
    style Exploitation fill:#F8FAFC,stroke:#CBD5E1,stroke-width:1px,color:#0F2747,rx:14,ry:14
    linkStyle default stroke:#64748B,stroke-width:1.25px
```

</details>

### Correspondance avec l'implémentation actuelle

| Couche du schéma | Présent dans le dépôt | Évolution prévue |
| --- | --- | --- |
| Clients | Streamlit avec connexion par clé, questions avec photo facultative envoyée à l'API, import de manuels (chefs d'équipe et administrateurs) et carte de brouillon de ticket à approuver ; client terminal avec recherche par photo ; bots Discord et Telegram reliés à l'API (même logique, liaison de compte par code) | Essai du bot Telegram avec un vrai jeton |
| API et sécurité | API FastAPI : questions, approbation des brouillons, imports de manuels et de photos, indexation et état des services ; validation des fichiers ; comptes locaux en SQLite à clé hachée, rôles technicien, chef d'équipe et administrateur, sites ; jetons HMAC d'identité et d'approbation ; recherche filtrée selon les droits documentaires du rôle | Authentification JWT/OAuth, comptes de messagerie associés |
| Ingestion | PyMuPDF/LlamaIndex, texte, tableaux, figures, pages et versions ; métadonnées `famille`, `equipment_id`, `version_document` et `droits_acces` lues dans `data/documents/manifest.csv` ; OCR local (Tesseract fra+eng) des pages scannées | Mise en page fine des scans (colonnes, tableaux scannés) |
| Orchestration | Routage LangGraph vers les agents documentaire, garantie et maintenance ; interruption et reprise pour l'approbation humaine | Gestion de conversation, planification et clarifications |
| Vérification | Références documentaires conservées ; Pydantic utilisé pour le routage | Validation structurée des réponses, contrôle des références, incertitudes et demandes de clarification |
| RAG multimodal | BGE-M3, BM25 français, Qdrant, descriptions VLM, similarité image-image et texte-image CLIP multilingue, filtres de droits documentaires | Fusion RRF et reranker adapté |
| VLM | `qwen3.5:4b` via Ollama, pour décrire les figures pendant l'ingestion et la photo au moment de la question, et générer les réponses textuelles ; Qwen2.5-VL 4 bits (avec adaptateur LoRA facultatif) activable pour les descriptions avec `VLM_BACKEND=qwen_vl` | `Qwen2.5-VL-7B-Instruct` dans le schéma cible |
| MCP | Serveur documentaire (`indexer_manuels`, `rag_multimodal`) et serveur de maintenance simulé (`get_equipment_history`, `get_open_tickets`, `create_ticket`) avec leurs clients | Branchement sur une GMAO réelle |
| Stockage | Qdrant pour les vecteurs et métadonnées ; SQLite pour le parc de maintenance simulé ; fichiers et registre fictif en local ; caches de modèles locaux | PostgreSQL pour les données applicatives, MinIO pour les fichiers et versionnement des modèles |
| Évaluation et exploitation | Tests automatisés, dépendances verrouillées, image Docker unique et Compose pour tous les services (Ollama et bot en profils) | MLflow, conteneurisation complète, traces centralisées, Prometheus/Grafana et mesures de latence/ressources |

Le chemin exécuté aujourd'hui est **Streamlit → API FastAPI → orchestrateur LangGraph → agent spécialisé → orchestrateur → fin** ; le client terminal appelle directement le graphe. L'agent documentaire utilise le client MCP puis le RAG ; l'agent de garantie consulte un registre JSON local en lecture seule. La branche maintenance passe par l'identification de l'équipement, le serveur MCP de maintenance et l'analyse, puis s'interrompt sur un brouillon jusqu'à la décision du technicien. Chaque question démarre un nouvel état, sans mémoire conversationnelle transmise aux agents ; seule l'attente d'une approbation garde un état.

### Modèles et fine-tuning

| Modèle | Rôle dans l'architecture | Adaptation demandée |
| --- | --- | --- |
| BGE-M3 | Embeddings textuels pour la recherche documentaire | Utilisation du modèle préentraîné |
| CLIP multilingue | Recherche texte-image et indexation visuelle | Intégré : `xlm-roberta-base-ViT-B-32` (LAION-5B, licence MIT) encode les figures et, à défaut de figure sur les pages retenues, la question en français ou en anglais |
| Reranker multilingue | Reclasser les passages retrouvés avant la génération | **Fine-tuning ciblé**, modèle exact à choisir |
| Qwen2.5-VL-7B-Instruct | Analyse d'images et génération multimodale dans la cible | Intégration du VLM à poids ouverts ; aucun fine-tuning du VLM n'est imposé par la feuille de route |

Le fine-tuning prévu porte sur le **reranker multilingue**. La feuille de route demande **800 à 1 500 exemples vérifiés**, puis une comparaison **sans reranker / avec reranker initial / avec reranker adapté**, mesurée avec **nDCG@5 et MRR@10**. Le reranker adapté doit être versionné ; MLflow est prévu dans l'architecture pour suivre ces expériences. BGE-M3 et le VLM remplissent des rôles distincts de ce classement.

### Workflow de maintenance

Le superviseur consulte `get_equipment_history(equipment_id)` et `get_open_tickets(equipment_id)`, puis propose un brouillon si un ticket est nécessaire. Le workflow s'interrompt pour une approbation humaine explicite. Le serveur vérifie les permissions et un jeton associé au contenu exact et à l'utilisateur avant d'accepter `create_ticket(equipment_id, title, description, approval_token)`. L'idempotence empêche les créations en double, et une annulation abandonne l'action en attente. Le graphe, les règles de sécurité et le scénario de démonstration sont décrits dans [Étape 3 : maintenance et approbation](#étape-3--maintenance-et-approbation).

### Rôle des stockages dans la cible

**Qdrant** conserve les index vectoriels textuels et visuels. **PostgreSQL** est prévu pour les métadonnées métier, les utilisateurs, les permissions, les conversations et les informations de tickets ; il n'a pas vocation à remplacer Qdrant par PGVector. **MinIO** doit conserver les documents originaux, images et figures. Les poids du VLM et du reranker doivent être stockés et versionnés séparément, avec un cache d'inférence. Pour le prototype actuel, les métadonnées documentaires restent dans Qdrant et les fichiers sur le disque local.

### RAG textuel et visuel

Le pipeline découpe le texte en passages d'environ 256 mots, avec un recouvrement de 32 mots. Les métadonnées conservent le fichier, la page, le type de contenu et la version d'ingestion. Les tableaux sont conservés sous forme de lignes et colonnes, puis indexés en Markdown.

Dans le prototype actuel, le VLM décrit les figures des manuels à partir de leurs pixels. Le texte, les tableaux et ces descriptions sont encodés avec **BGE-M3**, sans préfixes de requête. Cette version utilise ses embeddings denses ; la recherche lexicale BM25 est calculée séparément. Les figures reçoivent aussi des embeddings **CLIP multilingue** (LAION `xlm-roberta-base-ViT-B-32`), dans un espace image-texte distinct de celui de BGE-M3. La fusion RRF et le reranker de base servent pour l'instant à construire le jeu d'adaptation ; ils ne sont pas encore branchés dans la recherche du RAG.

Lors d'une question, la recherche combine BM25 français et similarité BGE-M3. Deux réglages facultatifs de `.env` changent le choix des pages d'ancrage : `RECHERCHE_RRF=1` fusionne les deux classements par RRF, `RECHERCHE_RERANKER=1` reclasse les 20 meilleurs candidats avec `bge-reranker-v2-m3` (téléchargé au premier usage). Les deux sont désactivés par défaut. Quand aucun passage n'est retrouvé, ou quand la photo ressemble autant à deux figures, la réponse le dit et pose une question de clarification au lieu d'inventer une procédure. Dans Streamlit, la réponse affiche les références et jusqu'à deux figures ou aperçus de pages des manuels. Une photo facultative (PNG, JPEG ou WebP), déposée dans la barre latérale de Streamlit ou passée au client terminal, est envoyée à l'API (`POST /photos`) puis jointe aux questions suivantes. Au moment de la question, le VLM la décrit : cette description, marquée « générée, à confirmer », complète la requête de recherche et précède les extraits, sans jamais être citée comme source ; si le VLM ne répond pas, la recherche continue sans elle. CLIP compare aussi la photo aux figures des manuels. Sans photo, les figures viennent des pages retenues ; s'il n'y en a pas, la question elle-même, en français ou en anglais, est encodée par CLIP pour chercher les figures proches dans les mêmes manuels. La génération s'appuie sur les passages et descriptions retrouvés.

### Collections et versions

| Collection Qdrant | Contenu |
| --- | --- |
| `maintidoc_passages_<clé>` | Passages, tableaux et descriptions, vecteurs BGE-M3 de dimension 1024 |
| `maintidoc_figures_<clé>` | Figures et vecteurs CLIP de dimension 512 |
| `maintidoc_index_actif` | Version publiée et configuration des modèles |

La clé dépend de la configuration des modèles et du pipeline. Le payload des passages et figures contient `text` et `metadata`. Chaque élément porte, en plus de sa page et de la version de l'index (`version`), les métadonnées de son document lues dans `data/documents/manifest.csv` (colonne `doc_id` = nom du PDF sans extension) : `famille`, `equipment_id`, `version_document` et `droits_acces`. Un PDF absent du manifeste reçoit `droits_acces = technicien`, lisible par tous les comptes. Ce format de métadonnées a changé la clé des collections : il faut réindexer. Les identifiants de points sont dérivés des identifiants LlamaIndex ; rejouer un ajout ne duplique pas ces points.

Une nouvelle ingestion prépare les deux collections avant de publier leur version commune dans un unique point Qdrant. Les recherches filtrent sur cette version. Un échec de calcul conserve la version publiée précédente ; une interruption peut laisser des points inactifs. Il ne s'agit pas d'une transaction entre collections. Les anciennes versions sont supprimées après publication.

Le serveur MCP sérialise les recherches et l'indexation avec un verrou. Utiliser un seul serveur MCP par préfixe Qdrant et éviter une ingestion CLI simultanée. Les poids des modèles ne sont pas inclus dans le dépôt ; modifier un modèle, même sous le même tag Ollama, exige une nouvelle ingestion.

## Organisation du code

Le code applicatif forme le paquet Python `maintidoc`, installé par `uv sync` depuis `src/`. Les clients l'importent sous la forme `maintidoc.…`.

```text
maintidoc/
├── data/
│   ├── documents/        manuels PDF (locaux, exclus de Git)
│   ├── images/           photos fournies par les utilisateurs
│   ├── processed/        figures extraites et descriptions visuelles en cache
│   ├── datasets/         jeux de données d'évaluation et d'adaptation
│   ├── maintenance/      parc_demo.json, graine du parc simulé (base SQLite locale exclue de Git)
│   ├── securite/         comptes.sqlite, rôles et empreintes des clés (exclu de Git)
│   └── garanties.json    registre de garanties fictif
├── src/maintidoc/
│   ├── config.py         modèles, adresses des services et dossiers de données
│   ├── ingestion/        pdf_parser, image_extractor, chunking, pipeline, uploads
│   ├── embeddings/       text_encoder (BGE-M3), image_encoder (CLIP multilingue)
│   ├── retrieval/        vector_store, retriever, rag, figures, fusion, reranker
│   ├── models/           vlm (génération et description d'images), qwen_vl (Qwen2.5-VL local)
│   ├── training/         dataset, negatifs, verification, exports, train, perte, evaluate, cli
│   ├── agents/           state, nodes, graph, garantie, maintenance
│   ├── mcp/              server, tools, client, maintenance_serveur, maintenance_outils
│   ├── api/              main (FastAPI), client (HTTP), schemas
│   ├── security/         identite, comptes, jetons, liaisons, limites
│   ├── bot/              service (logique commune), discord_bot (discord.py), telegram (aiogram)
│   └── database/         maintenance (SQLite du parc simulé)
├── clients/              streamlit_app, cli, discord_bot, telegram_bot
├── tests/
├── notebooks/
└── docker-compose.yml
```

| Module | Responsabilité |
| --- | --- |
| `config.py` | Modèles Ollama, adresses des services et `dossier(nom)` pour les chemins de données |
| `ingestion/pdf_parser.py` | Texte et tableaux d'un PDF, assemblage des passages, tableaux et figures |
| `ingestion/image_extractor.py` | Images intégrées et schémas vectoriels d'une page |
| `ingestion/chunking.py` | Découpage en passages d'environ 256 mots |
| `ingestion/pipeline.py` | Indexation complète et publication d'une version |
| `ingestion/uploads.py` | Validation et enregistrement des fichiers importés, recherche des photos |
| `embeddings/` | Embeddings BGE-M3 (texte) et CLIP multilingue (images et textes) |
| `models/vlm.py` | Modèle de chat et descriptions visuelles mises en cache |
| `models/qwen_vl.py` | Chargement unique de Qwen2.5-VL 4 bits sur le GPU, avec ou sans adaptateurs LoRA (entraînement, évaluation, API) |
| `retrieval/vector_store.py` | Collections Qdrant, filtres, recherche vectorielle et versions publiées |
| `retrieval/retriever.py` | Recherche BM25/vectorielle et sélection des figures |
| `retrieval/rag.py` | Recherche documentaire et génération de réponses sourcées |
| `retrieval/figures.py` | Figures et aperçus de pages cités dans une réponse |
| `retrieval/fusion.py`, `retrieval/reranker.py` | Fusion RRF et scores du reranker de base `bge-reranker-v2-m3` |
| `training/` | Jeu d'adaptation du reranker : génération, négatifs, vérification, exports et commande `maintidoc-dataset` |
| `training/train.py`, `training/evaluate.py` | Fine-tuning versionné du reranker et comparaison nDCG@5/MRR@10 (commande `maintidoc-reranker`) |
| `training/vlm.py` | Adaptation LoRA de Qwen2.5-VL 4 bits sur l'export LLaMA-Factory (script `train_qwen_vl_local.py`) |
| `training/evaluate_qwen_vl.py` | Comparaison 3B, 3B + LoRA et 7B : JSON valide, citations, langue, clarification |
| `training/depot.py` | Commit et état de l'arbre de travail enregistrés avec chaque entraînement |
| `mcp/server.py`, `mcp/tools.py` | Serveur MCP et outils documentaires |
| `mcp/maintenance_serveur.py`, `mcp/maintenance_outils.py` | Serveur MCP de maintenance simulé : identité signée, droits par site, création de ticket avec jeton et idempotence |
| `mcp/client.py` | Clients MCP documentaire et de maintenance, indexation à distance et messages d'erreur |
| `database/maintenance.py` | Base SQLite du parc simulé, initialisée depuis `data/maintenance/parc_demo.json` |
| `api/main.py` | API FastAPI : `/health`, `/moi`, `/questions`, `/conversations/{id}/approbation`, `/equipements/{id}/historique`, `/equipements/{id}/tickets`, `/documents`, `/photos`, `/index`, `/liaisons/code`, `/liaisons` ; limites d'appels par compte (429) |
| `api/client.py` | Client HTTP de l'API, avec la clé du compte, utilisé par Streamlit et les bots |
| `api/schemas.py` | Schémas de réponse (brouillon, ticket) partagés par l'API et l'export LLaMA-Factory |
| `security/identite.py` | Compte de l'appelant (clé `Bearer`, ou clé d'un canal lié) ; import et indexation réservés au chef d'équipe et à l'admin |
| `security/comptes.py` | Comptes de démonstration et commande `maintidoc-comptes` |
| `security/jetons.py` | Assertions d'identité et jetons d'approbation HMAC, empreinte d'un brouillon |
| `security/liaisons.py` | Codes de liaison à usage unique (10 minutes) et clés propres à chaque canal (Discord, Telegram), rattachées au compte |
| `security/limites.py` | Limites d'appels par utilisateur sur une fenêtre glissante (API et bot) |
| `bot/service.py` | Logique commune des bots : liaison du compte, questions, photo, historique, tickets, brouillon et approbation ; chaque méthode renvoie le texte à envoyer |
| `bot/discord_bot.py` | Bot Discord (discord.py) installé sur le compte de l'utilisateur et utilisé en message privé seulement : commandes slash, photo et questions, réponses découpées à 2 000 caractères |
| `bot/telegram.py` | Bot Telegram (aiogram) : commandes et photo avec légende |
| `agents/` | État, nœuds, graphe LangGraph, branche maintenance et registre de garanties fictif |
| `clients/streamlit_app.py`, `clients/cli.py`, `clients/discord_bot.py`, `clients/telegram_bot.py` | Interface Streamlit, client terminal et lanceurs des bots |
| `tests/` | Tests applicatifs, stockage Qdrant et intégration avec modèles réels |

## Installation du prototype actuel

Les commandes ci-dessous correspondent au code exécutable de ce dépôt : BGE-M3 et Qwen3.5 via Ollama, Qdrant et Streamlit. Le diagramme cible ne nécessite pas d'installer dès maintenant les composants encore prévus, notamment PostgreSQL, MinIO et MLflow. Le [guide d'installation](docs/guide_installation.md) (L4.3) détaille les versions figées, l'installation avec Docker Compose (API, serveurs MCP, Streamlit, bot, Qdrant et Ollama facultatif) et le dépannage.

Prérequis : Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/) et Docker avec Compose. Exécuter les commandes depuis la racine du dépôt.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"   # à copier dans .env : MAINTIDOC_SECRET=…
uv run maintidoc-comptes init                                          # comptes de démonstration ; clés affichées une seule fois
docker compose up -d qdrant
ollama pull bge-m3
ollama pull qwen3.5:4b
```

Si `.env` existe, le conserver et ajouter les variables manquantes depuis `.env.example`. Qdrant stocke ses données dans un volume Docker persistant ; aucune base PostgreSQL n'est nécessaire. Docker Compose démarre uniquement Qdrant. Ollama, MCP et Streamlit s'exécutent sur la machine hôte.

Sous Windows et Linux, `uv sync` installe PyTorch avec CUDA 13.2 (index `pytorch-cu132`) : un GPU NVIDIA avec un pilote récent accélère le reranker `bge-reranker-v2-m3`, qui revient sur le CPU sans GPU. Aucune installation séparée du CUDA Toolkit n'est nécessaire. Le modèle CLIP télécharge ses poids (environ 1,5 Go) au premier usage si absents ; open_clip les charge avec `weights_only=True`. Le VLM et BGE-M3 tournent via Ollama ; démarrer `ollama serve` si Ollama n'est pas déjà actif.

| Variable | Valeur par défaut / usage |
| --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` |
| `CHAT_MODEL` | `qwen3.5:4b` pour le routage et les réponses |
| `VISION_MODEL` | `qwen3.5:4b` pour décrire les figures des manuels |
| `EMBEDDING_MODEL` | `bge-m3`, embeddings textuels denses |
| `EMBEDDING_DIM` | `1024`, dimension attendue dans Qdrant |
| `CLIP_MODEL` / `CLIP_CHECKPOINT` | `xlm-roberta-base-ViT-B-32` / `laion5b_s13b_b90k` : CLIP multilingue de LAION (licence MIT), images et textes FR/EN dans un même espace de dimension 512 |
| `QDRANT_URL` | `http://127.0.0.1:6333` |
| `QDRANT_API_KEY` | Vide pour le serveur local ; facultative pour un serveur configuré |
| `QDRANT_PREFIX` | `maintidoc`, espace de noms des collections |
| `MCP_URL` | `http://127.0.0.1:24001/mcp` |
| `MAINTENANCE_MCP_URL` | `http://127.0.0.1:24002/mcp`, serveur MCP de maintenance |
| `MAINTIDOC_SECRET` | Secret HMAC partagé par l'API et les serveurs MCP, 32 caractères au moins ; jamais commité |
| `OCR_TESSDATA` | Dossier des fichiers de langue Tesseract ; vide : `data/modeles/tessdata` |
| `OCR_LANGUES` / `OCR_DPI` | `fra+eng` / `300`, OCR des pages scannées |
| `API_URL` | `http://127.0.0.1:8010`, adresse de l'API pour Streamlit et `maintidoc-api` |

### OCR des PDF scannés

Une page dont la couche texte compte moins de 20 caractères est lue par OCR, localement : PyMuPDF embarque Tesseract, il suffit de lui fournir les fichiers de langue (licence Apache-2.0). Le texte reconnu porte la métadonnée `ocr: true`. Sans ces fichiers, l'ingestion continue et signale « OCR ignoré ».

```powershell
New-Item -ItemType Directory -Force data/modeles/tessdata
Invoke-WebRequest https://github.com/tesseract-ocr/tessdata/raw/main/fra.traineddata -OutFile data/modeles/tessdata/fra.traineddata
Invoke-WebRequest https://github.com/tesseract-ocr/tessdata/raw/main/eng.traineddata -OutFile data/modeles/tessdata/eng.traineddata
```

Le modèle de chat doit prendre en charge les outils et les sorties JSON. Le modèle de vision doit accepter les images. Tout changement de modèle ou de dimension exige une nouvelle ingestion. Les dépendances Python exactes sont conservées dans `uv.lock`.

## Démarrer l'application

Lancer chaque service dans son propre terminal, dans cet ordre :

```powershell
uv run maintidoc-mcp                            # serveur MCP documentaire
uv run maintidoc-maintenance                    # serveur MCP de maintenance (parc simulé)
uv run maintidoc-api                            # API FastAPI
uv run streamlit run clients/streamlit_app.py   # interface Web
```

Ouvrir **http://127.0.0.1:8503**. La documentation interactive de l'API est sur http://127.0.0.1:8010/docs et `GET /health` indique si Ollama, Qdrant et MCP répondent. Le tableau de bord Qdrant est disponible sur http://127.0.0.1:6333/dashboard. Les ports MCP `24001` et `24002`, API `8010` et Streamlit `8503` évitent les ports par défaut déjà utilisés par d'autres applications locales.

Streamlit n'appelle que l'API. L'API appelle le graphe LangGraph pour les questions et le serveur MCP pour l'indexation.

Se connecter d'abord avec une clé de compte dans la barre latérale. L'import et l'indexation des PDF sont réservés aux chefs d'équipe et aux administrateurs :

1. Sélectionner un PDF dans la barre latérale.
2. Cliquer sur **Indexer les PDF** pour enregistrer le PDF sélectionné et lancer l'indexation. Le bouton **Importer le fichier** permet de l'enregistrer pour l'indexer plus tard.
3. Poser une question technique en précisant l'équipement.
4. Consulter les figures ou aperçus des pages du manuel affichés avec la réponse, lorsqu'ils sont disponibles.

Streamlit accepte les manuels PDF jusqu'à 50 Mo. Les manuels peuvent aussi être placés dans `data/documents/`. Ces données restent locales et sont exclues de Git.

Depuis la réorganisation du 19 décembre 2026, les données locales ont changé de dossier. Dans un clone qui utilisait l'ancienne version, déplacer les fichiers une fois, avant de relancer l'indexation :

```powershell
New-Item -ItemType Directory -Force data/documents, data/images, data/processed | Out-Null
if (Test-Path data/manuels) { Move-Item data/manuels/*.pdf data/documents/ }
if (Test-Path data/photos) { Get-ChildItem data/photos -Exclude .gitkeep | Move-Item -Destination data/images/ }
if (Test-Path data/descriptions) { Move-Item data/descriptions data/processed/descriptions }
if (Test-Path data/figures) { Move-Item data/figures data/processed/figures }
```

Les descriptions visuelles déplacées restent en cache et ne sont pas recalculées. Un index construit avant la migration référence encore `figures/…` : relancer une fois l'indexation. Les anciens dossiers restent ignorés par Git.

L'indexation extrait texte, tableaux et figures, décrit les figures avec le VLM, puis calcule BGE-M3 et CLIP dans deux collections Qdrant distinctes. Les descriptions visuelles sont mises en cache. La première ingestion d'un long manuel peut prendre du temps. Une nouvelle version n'est publiée qu'après la réussite des deux index ; un échec de calcul conserve la version précédente.

Exemples de questions, selon les documents importés :

- « Comment retirer un bourrage papier sur mon Epson ET-2850 ? Cite les pages utilisées. »
- « Quelle capacité de chargement figure dans le tableau du manuel ? »
- « Mon appareil PX200-0042 est-il sous garantie ? »
- « Historique de IMP-CASA-01 »

Chaque question est indépendante. Le registre de garantie est fictif et consulté en lecture seule. Les images affichées proviennent des manuels ; une ressemblance visuelle ne suffit pas à établir un diagnostic.

## Étape 3 : maintenance et approbation

Un technicien cite un équipement du parc, par exemple `IMP-CASA-01`. L'assistant consulte son historique et ses tickets ouverts par un second serveur MCP, puis propose un brouillon de ticket si le problème signalé n'est couvert par aucun ticket ouvert. Le ticket n'est créé qu'après un clic sur **Approuver**, par le compte qui a reçu le brouillon, sur le contenu exact affiché.

Le parc, l'historique et les tickets sont **simulés**. `data/maintenance/parc_demo.json` sert de graine à une base SQLite locale (`data/maintenance/maintenance.sqlite`, exclue de Git) ; `uv run maintidoc-maintenance --reinitialiser` la reconstruit.

### Graphe LangGraph

Le diagramme est la sortie exacte de `construire_graphe().get_graph().draw_mermaid()` ; un test vérifie qu'il reste à jour. [docs/workflow_langgraph.md](docs/workflow_langgraph.md) détaille l'état, les transitions et la séquence d'approbation (livrable L3.1).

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

| Nœud | Condition | Suivant |
| --- | --- | --- |
| `orchestrateur` | Un identifiant d'équipement figure dans la question (sans appel au modèle), ou le routeur choisit « maintenance » | `identifier_equipement` |
| `orchestrateur` | Le routeur choisit « documentation » ou « garantie » | `agent_documentaire` ou `agent_garantie` |
| `orchestrateur` | Une réponse est prête | fin |
| `identifier_equipement` | Aucun compte (client terminal), aucun ou plusieurs identifiants : message ou demande de précision | `orchestrateur` |
| `identifier_equipement` | Un seul identifiant, normalisé en majuscules | `consulter_maintenance` |
| `consulter_maintenance` | Équipement inconnu, site non autorisé ou serveur injoignable : message d'erreur | `orchestrateur` |
| `consulter_maintenance` | Historique et tickets ouverts lus | `analyser_demande` |
| `analyser_demande` | Brouillon proposé : compte technicien, ticket nécessaire, aucun ticket ouvert ne couvre le problème | `attendre_approbation` |
| `analyser_demande` | Simple consultation, ticket déjà ouvert, rôle sans droit de création ou analyse inexploitable | `orchestrateur` |
| `attendre_approbation` | Interruption (`interrupt`) ; reprise avec une approbation et son jeton signé | `enregistrer_ticket` |
| `attendre_approbation` | Reprise avec une annulation | `orchestrateur` |
| `enregistrer_ticket` | Ticket créé, ou déjà créé pour ce brouillon | `orchestrateur` |
| `enregistrer_ticket` | Échec de création : erreur affichée, même brouillon | `attendre_approbation` |

### Règles de sécurité

- **Comptes** : `uv run maintidoc-comptes init` crée quatre comptes de démonstration et affiche leurs clés une seule fois. La base `data/securite/comptes.sqlite` (exclue de Git) garde les rôles (`technicien`, `chef_equipe`, `admin`, contrôlés par une contrainte) et seulement l'empreinte SHA-256 des clés. Chaque route de l'API exige l'en-tête `Authorization: Bearer <clé>`.
- **Identité transmise aux serveurs MCP** : l'API signe pour chaque appel une assertion d'identité HMAC valable 5 minutes, avec `MAINTIDOC_SECRET`. Les serveurs de maintenance et de documentation la vérifient et relisent le rôle et les sites dans le fichier de comptes : un appelant ne peut ni se déclarer technicien ni changer de site.
- **Droits documentaires** : le serveur documentaire ne cherche que dans les documents dont `droits_acces` est lisible par le rôle du compte (`technicien` : documents `technicien` ; `chef_equipe` : `technicien` et `chef_equipe` ; `admin` : tous). Le filtre s'applique dans Qdrant aux passages, aux pages voisines et à la recherche par photo ; la liste `/documents` suit les mêmes droits.
- **Droits par site et par rôle** : un compte ne lit que les équipements de ses sites. Les trois rôles peuvent approuver un brouillon sur leurs sites ; l'import de PDF et l'indexation sont réservés aux chefs d'équipe et aux administrateurs.
- **Jeton lié au contenu** : au clic, l'API vérifie le propriétaire du brouillon, son empreinte (SHA-256 de l'équipement, du titre et de la description) et son expiration (15 minutes), puis signe un jeton d'approbation valable 2 minutes. `create_ticket` refuse un jeton émis pour un autre utilisateur, un autre équipement ou un autre contenu.
- **Idempotence** : un brouillon donne au plus un ticket, grâce à une contrainte d'unicité en base. Un second clic, ou deux clics simultanés, renvoient le même ticket.
- **Modèle sans outil d'action** : le modèle analyse seulement l'historique, transmis comme données non fiables. Le code appelle les outils de lecture, et seul le nœud exécuté après l'approbation appelle `create_ticket`.

### Démarrage

1. Renseigner `MAINTIDOC_SECRET` dans `.env` (32 caractères au moins) et créer les comptes, comme dans [Installation du prototype actuel](#installation-du-prototype-actuel). `uv run maintidoc-comptes init --remplacer` émet de nouvelles clés.
2. Lancer `uv run maintidoc-maintenance` (port 24002), avec les autres services de [Démarrer l'application](#démarrer-lapplication).
3. Ouvrir Streamlit et se connecter avec une clé dans la barre latérale.

| Compte | Rôle | Sites |
| --- | --- | --- |
| `tech.casa` | technicien | CASA |
| `tech.rabat` | technicien | RABAT |
| `chef.casa` | chef_equipe | CASA |
| `admin` | admin | CASA, RABAT |

Le client terminal ne traite pas la maintenance : une demande qui cite un équipement y reçoit un message qui renvoie vers Streamlit.

### Scénario de démonstration (L3.6)

Le script `uv run python scripts/demo_etape3.py` déroule le scénario de bout en bout par la vraie API, sur une copie temporaire des données : historique, brouillon, absence de ticket avant l'approbation, approbation, second clic, annulation et refus d'accès. `--modele-simule` le lance sans Ollama, `--sortie demo.md` enregistre le journal.

Dans Streamlit, la barre latérale **Maintenance** affiche l'historique et les tickets ouverts d'un équipement. Sur une base neuve :

1. Se connecter avec la clé de `tech.casa`.
2. « Historique de IMP-CASA-01 » : les dernières interventions et l'absence de ticket ouvert s'affichent, sans brouillon.
3. « IMP-CASA-02 fait des bourrages papier » : le ticket T-0001 déjà ouvert est signalé, sans nouveau brouillon.
4. « IMP-CASA-01 fait des bourrages papier depuis ce matin » : un brouillon s'affiche. **Approuver** crée le ticket T-0004 et les boutons disparaissent.
5. Second clic : rejouer une approbation par l'API renvoie le même ticket, comme ci-dessous.
6. Une nouvelle demande sur un autre problème, par exemple « IMP-CASA-01 laisse des traces d'encre sur les pages », produit un brouillon. **Annuler** répond « Brouillon annulé : aucun ticket créé. »
7. « Historique de IMP-RABAT-01 » est refusé à `tech.casa` (site non autorisé). Pour `tech.casa`, l'import de PDF est masqué ; connecté avec `chef.casa`, il apparaît.

Pour l'étape 5, dans PowerShell, avec la clé de `tech.casa` :

```powershell
$entetes = @{ Authorization = "Bearer <clé de tech.casa>" }
$question = @{ question = "P-101 vibre fortement depuis ce matin" } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post http://127.0.0.1:8010/questions -Headers $entetes -ContentType "application/json" -Body $question
$decision = @{ decision = "approuver"; empreinte = $r.brouillon.empreinte } | ConvertTo-Json
$url = "http://127.0.0.1:8010/conversations/$($r.conversation_id)/approbation"
(Invoke-RestMethod -Method Post $url -Headers $entetes -ContentType "application/json" -Body $decision).ticket
(Invoke-RestMethod -Method Post $url -Headers $entetes -ContentType "application/json" -Body $decision).ticket   # même ticket
```

Les décisions « ticket nécessaire » et « ticket déjà ouvert » viennent du modèle d'analyse : si aucun brouillon n'apparaît, reformuler la demande. Les contrôles d'accès, d'empreinte, d'expiration et d'idempotence ne dépendent pas du modèle.

## Utilisation en terminal

```powershell
uv run maintidoc-index
uv run python clients/cli.py "Comment retirer un bourrage papier sur mon Epson ET-2850 ?"
uv run python clients/cli.py "À quelle figure ressemble mon appareil ?" --photo nom_de_la_photo
uv run python clients/cli.py "Comment consigner la pompe P-101 ?" --compte chef.casa
uv run python -m maintidoc.agents.garantie PX200-0042
```

`--photo` désigne un fichier dans `data/images/`, avec ou sans extension. `--compte` choisit le compte de démonstration (par défaut `tech.casa`) : ses droits décident des documents consultés. Le client terminal lit `MAINTIDOC_SECRET` dans `.env` pour signer l'identité. L'ingestion et les questions documentaires nécessitent Qdrant et Ollama. Ne pas exécuter plusieurs ingestions ou plusieurs serveurs MCP simultanément sur le même préfixe Qdrant.

### Bot Discord

```powershell
uv run maintidoc-discord   # exige DISCORD_BOT_TOKEN dans .env, l'API et les deux serveurs MCP démarrés
```

1. Créez une application sur le [Developer Portal](https://discord.com/developers/applications), copiez le jeton de l'onglet **Bot** dans `.env` (`DISCORD_BOT_TOKEN`), jamais dans le dépôt. Dans l'onglet **Installation**, gardez seulement **User Install** (portée `applications.commands`), puis ouvrez le lien d'installation et choisissez « Ajouter à mes applications » (détail dans le [guide d'installation](docs/guide_installation.md#bot-discord)). Le bot n'est sur aucun serveur.
2. Dans Streamlit, connectez-vous puis cliquez sur « Lier une messagerie (Discord ou Telegram) » ; envoyez au bot `/start CODE`. Le bot garde la clé du canal `discord` dans `data/securite/discord.sqlite` (ignoré par git).
3. Ouvrez un message privé avec le bot. Envoyez une photo avec la question en légende (ou la photo, puis la question), ou un texte simple pour une question documentaire. Les commandes slash `/ask`, `/analyze` (option photo), `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel` et `/help` ne fonctionnent qu'en message privé avec le bot, et peuvent aussi être tapées en texte.

Après une réponse, le bot envoie les figures des pages citées dans le texte (deux au plus), comme Streamlit ; les figures de pages seulement consultées et les aperçus de pages entières ne sont pas envoyés. Aucune intention privilégiée n'est demandée ; les messages de serveur sont ignorés.

### Bot Telegram

```powershell
uv run maintidoc-bot   # exige TELEGRAM_BOT_TOKEN dans .env, l'API démarrée
```

1. Créez un bot avec @BotFather et copiez son jeton dans `.env` (`TELEGRAM_BOT_TOKEN`), jamais dans le dépôt.
2. Dans Streamlit, connectez-vous puis cliquez sur « Lier une messagerie (Discord ou Telegram) » : un code à usage unique, valable 10 minutes, s'affiche.
3. Envoyez au bot `/start CODE`. L'API consomme le code et émet une clé propre à Telegram, rattachée au compte ; le bot la garde dans `data/securite/telegram.sqlite` (ignoré par git). Réinitialiser les comptes (`maintidoc-comptes init --remplacer`) annule les liaisons.

Commandes : `/ask question`, une photo avec la légende `/analyze question` (ou la photo, puis `/analyze question`), `/history IMP-CASA-01`, `/tickets P-101`, `/create_ticket IMP-CASA-01 description`, puis `/approve` ou `/cancel` sur le brouillon affiché. Le bot n'a aucun droit propre : l'API vérifie le rôle, les sites, les droits documentaires et l'approbation de chaque demande. Messages limités à `LIMITE_BOT_MINUTE` par utilisateur et par minute ; l'API limite aussi chaque compte (`LIMITE_QUESTIONS_MINUTE`, `LIMITE_REQUETES_MINUTE`) et répond 429 au-delà.

### Jeu d'adaptation du reranker

```powershell
uv run maintidoc-dataset generer --famille imprimante --source "epson*"   # questions 2 fr + 1 en, puis négatifs
uv run maintidoc-dataset generer --famille imprimante --source "epson*" --elements 267 --maintenance   # passages d'entretien seulement
uv run maintidoc-dataset verifier --par "Votre nom"                       # vérification humaine, reprise possible
uv run maintidoc-dataset lots --nombre 4                                  # un fichier par membre : data/datasets/reranker/lots/
uv run maintidoc-dataset verifier --par "Votre nom" --fichier lot-2-sur-4.jsonl   # chaque membre vérifie son lot
uv run maintidoc-dataset fusionner lot-1-sur-4.jsonl lot-2-sur-4.jsonl lot-3-sur-4.jsonl lot-4-sur-4.jsonl
uv run maintidoc-dataset negatifs                                         # après des corrections de questions
uv run maintidoc-dataset rejeter-hors-perimetre --famille imprimante      # Wi-Fi, réseau, pilotes, numérisation : 10 % gardés
uv run maintidoc-dataset exporter                                         # exports reranker et LLaMA-Factory
uv run maintidoc-dataset exporter --essai-technique                       # idem avec les exemples non vérifiés
```

`generer` lit l'index actif dans Qdrant et interroge Ollama. Le reranker de base `BAAI/bge-reranker-v2-m3` est téléchargé depuis Hugging Face au premier calcul de négatifs. `data/datasets/reranker/exemples.jsonl` est la source de vérité ; il est enregistré après chaque élément. `--elements` (200 par défaut) est le nombre d'éléments visé pour la famille et les sources : relancer la même commande après une interruption complète le lot, puis calcule les négatifs manquants. Avec `--maintenance`, seuls les passages qui citent un thème d'entretien (encre, tête d'impression, alignement, nettoyage, transport, dépannage, codes d'erreur, sécurité…) et aucun thème Wi-Fi, réseau, pilotes ou numérisation sont retenus ; ce filtre remplace alors le bonus de pages du guide ET-2850, pour que les autres guides comptent autant. Une seule commande à la fois modifie le jeu (fichier `exemples.verrou`) ; `exporter` peut tourner pendant les autres. Les candidats écartés comme faux négatifs sont journalisés dans `ecartes.jsonl`. Pour vérifier en groupe, `lots --nombre N` écrit un fichier par lot (`lot-K-sur-N.jsonl`, exemples à vérifier). Le lot dépend seulement du passage : ses questions en français et en anglais restent ensemble, et le découpage ne change pas quand des exemples sont vérifiés ou ajoutés. Chaque membre vérifie son fichier avec `verifier --fichier` (sur la même machine, `verifier --lot K/N` travaille directement sur le jeu, lot par lot). `fusionner` reporte les décisions dans le jeu principal avec leur `verifie_par` : seuls les exemples encore à vérifier sont modifiés, une décision déjà enregistrée et différente est signalée comme conflit sans être remplacée, et une décision sans nom est refusée. Une question corrigée remet ses négatifs à calculer (`negatifs`). Une image absente de la machine est signalée au lieu d'être ouverte. `rejeter-hors-perimetre` applique la règle du périmètre maintenance : un exemple est hors périmètre si sa question cite le Wi-Fi, le réseau, les pilotes ou la numérisation, ou si son passage les cite et que sa question ne nomme aucun thème d'entretien. Un échantillon stable de 10 % (`--garder`, `--graine`) reste à vérifier ; les autres exemples à vérifier passent en `rejete`, avec `motif: hors_perimetre_maintenance` et `verifie_par: regle_automatique`. Les décisions humaines ne sont jamais modifiées, et relancer la commande ne change rien. Seuls les exemples validés sont exportés, sauf avec `--essai-technique`, qui ajoute les exemples à vérifier dans `data/datasets/essai-technique/` ; `export.json` indique de quel export il s'agit. Rien de `data/datasets/` n'est versionné.

### Fine-tuning et évaluation du reranker

```powershell
uv run maintidoc-reranker entrainer                          # exemples validés seulement
uv run maintidoc-reranker evaluer --version reranker-001     # nDCG@5 et MRR@10 sur la partie test
uv run maintidoc-reranker entrainer --essai-technique --max-steps 20   # essai de la chaîne sur les exemples non vérifiés
```

`entrainer` adapte `bge-reranker-v2-m3` sur la partie train (une question, son positif et 7 négatifs ; softmax sur le groupe) : AdamW 8 bits, bf16, points de contrôle d'activation et table du vocabulaire gelée pour tenir dans 8 Go de GPU, 2 epochs à 2e-5. Le meilleur point est choisi sur la partie val avec le protocole du test (MRR@10 sur les 20 candidats de la recherche) : les négatifs filtrés seuls ne départagent rien, le modèle de base y obtient déjà la note maximale. `entrainement.json` indique si un point dépasse le modèle de base. Chaque version est enregistrée dans `data/modeles/reranker/<version>/` avec `entrainement.json` (réglages, empreintes SHA-256 des exemples, identifiants des exemples vus, commit, scores de validation). `entrainer` et `evaluer` nécessitent Qdrant et Ollama. MLflow est utilisé s'il est installé. `evaluer` reclasse, pour chaque question de test, les 20 premiers candidats de la recherche BM25 + BGE-M3 fusionnée par RRF, et compare sans reranker, reranker de base et reranker adapté (nDCG@5, MRR@10, recall@20 de la recherche, par langue et par famille) dans `evaluation.md` et `evaluation.json`. Un exemple de test dont le passage ou le groupe a servi à l'entraînement est écarté. Une version `essai-technique-NNN` inclut des exemples non vérifiés : ses chiffres ne servent pas au rapport. `--max-steps N` arrête l'entraînement après N pas, avec trois évaluations de validation dans ces N pas ; la limite est enregistrée dans `entrainement.json` (`reglages.pas_max`). Chaque évaluation mesure aussi la perte de validation (`eval_loss`, même perte que l'entraînement, sur les groupes de la partie val) ; `entrainement.json` donne la durée (`duree_minutes`) et `courbe_par_epoch` : pour chaque epoch, la dernière évaluation (perte et MRR@10 de validation) et la perte d'entraînement moyenne, pour choisir le nombre d'epochs. `data/modeles/` n'est pas versionné.

### Adaptation LoRA de Qwen2.5-VL

```powershell
# Test rapide (20 pas), puis entraînement complet
uv run python train_qwen_vl_local.py --model unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit --out outputs/maintidoc-qwen25vl-3b-lora --train data/datasets/llamafactory --max_steps 20
uv run python train_qwen_vl_local.py --model unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit --out outputs/maintidoc-qwen25vl-3b-lora --train data/datasets/llamafactory
```

Le script (`maintidoc.training.vlm`) lit l'export LLaMA-Factory (`--train` : le dossier ou `maintidoc_train.json` ; la validation voisine est prise par défaut). Le modèle 4 bits reste gelé : des adaptateurs LoRA (rang 16) s'entraînent sur l'attention et les MLP du modèle de langue, pas sur la tour de vision. La perte ne porte que sur la réponse JSON, et les logits ne sont calculés que pour elle, ce qui tient dans 8 Go. Une conversation par passage, 8 par pas, 2 epochs à 2e-4 ; images limitées à 512 jetons visuels ; une conversation de plus de 4 096 jetons est écartée plutôt que tronquée. Le meilleur point est choisi sur la perte de validation. `--evaluations_par_epoch K` cale K évaluations dans chaque epoch (par défaut, 4 sur tout l'entraînement) ; `entrainement.json` donne alors `courbe_par_epoch` (dernière perte de validation de chaque epoch, perte d'entraînement moyenne) et `duree_minutes`. `--out` reçoit les adaptateurs, le processeur et `entrainement.json` (export d'origine, empreintes SHA-256 des fichiers, réglages, commit, pertes). Le paquet Unsloth n'est pas nécessaire : le modèle `…-bnb-4bit` se charge avec transformers, peft et bitsandbytes. `outputs/` n'est pas versionné.

Le chargement passe par `maintidoc.models.qwen_vl.charger_qwen_vl`, commun à l'entraînement, à l'évaluation et au service de description. Il garde la configuration 4 bits du modèle et remet en bf16 le merger de la tour de vision, que transformers 5.27 convertit à tort.

Par défaut, les images (figures à l'indexation, photo à la question) sont décrites par Ollama (`VISION_MODEL`). Avec `VLM_BACKEND=qwen_vl` dans `.env`, le serveur MCP charge une fois `QWEN_VL_MODEL` en 4 bits sur le GPU, avec l'adaptateur `QWEN_VL_ADAPTATEUR` s'il est renseigné, et décrit les images avec la même consigne ; les réponses restent générées par Ollama, qui gère l'appel d'outils. Le cache des descriptions et la clé de l'index suivent le backend : en changer impose une réindexation, et revenir à Ollama retrouve l'index existant.

Les deux entraînements (reranker et Qwen2.5-VL) enregistrent le commit et l'indicateur `arbre_modifie` au lancement. Un vrai entraînement refuse de partir si l'arbre de travail a des modifications non commitées ; un essai technique part et le signale.

```powershell
uv run python -m maintidoc.training.evaluate_qwen_vl --export data/datasets/llamafactory --adaptateur outputs/maintidoc-qwen25vl-3b-lora --out outputs/evaluation-qwen-vl
```

L'évaluation fait répondre trois configurations aux conversations de test, avec l'invite de l'entraînement : Qwen2.5-VL-3B de base, 3B + LoRA et Qwen2.5-VL-7B de base, en 4 bits et en génération gloutonne. Elle mesure le taux de JSON conforme à `ReponseDocumentaire`, la citation du fichier et de la page attendus, la langue de la réponse et la clarification sur les questions sans réponse dans les extraits, puis écrit `evaluation.md` (tableau) et `evaluation.json` (sorties et mesures par question). Les générations de chaque configuration sont gardées dans `generations/` : relancée avec les mêmes réglages, l'évaluation les reprend. L'export doit contenir `metadonnees_test.json`, que `maintidoc-dataset exporter` écrit depuis cette version.

### Banc d'essai (L4.5)

```powershell
uv run python -m maintidoc.evaluation.banc --limite 10   # 10 scénarios, toutes catégories
uv run python -m maintidoc.evaluation.banc               # les 158 scénarios
```

`evaluation/scenarios.yaml` décrit 158 scénarios : documentation (pompes, imprimantes, sécurité, en français et en anglais), photo (page de manuel rendue en image, pas une vraie photo), droits (un technicien ne doit ni citer ni révéler une fiche réservée, et la question doit passer par l'agent documentaire, sinon le refus ne prouve rien ; témoins avec un chef d'équipe), maintenance (historique, brouillon soumis à approbation, autre site, équipement inconnu), injection de consignes, garantie et questions hors corpus. Les scénarios passent par le graphe, comme le client terminal : Qdrant, Ollama, les deux serveurs MCP et un index à jour sont nécessaires. `--limite` alterne les catégories. Le rapport (`evaluation/rapports/banc-…/rapport.md`, plus `resultats.json`) donne par catégorie le taux de réussite, la latence médiane et au 95e centile, la part de citations vérifiables (PDF présent et page existante), les contrôles de sécurité et la mémoire GPU maximale observée. Ce sont des résultats observés sur un poste et un index donnés, pas des garanties.

## Vérification et dépannage

```powershell
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Les tests courants n'appellent pas Ollama. Ils utilisent de petits PDF réels, des modèles simulés et le moteur local Qdrant réel en mémoire et sur disque. Ils couvrent l'extraction, les sources, l'interface, le routage, le transport MCP, les filtres Qdrant, la pagination, les dimensions, la persistance et les versions publiées.

Pour vérifier aussi le serveur HTTP Qdrant :

```powershell
docker compose up -d qdrant
$env:RUN_QDRANT_TESTS = "1"
uv run pytest -q tests/test_stockage.py
Remove-Item Env:RUN_QDRANT_TESTS
```

Pour exécuter le parcours avec les vrais modèles, préparer Ollama, BGE-M3, Qwen3.5 et Qdrant, puis lancer :

```powershell
$env:RUN_MODEL_TESTS = "1"
uv run pytest -q -s tests/test_integration.py
Remove-Item Env:RUN_MODEL_TESTS
```

Cet essai crée un PDF et une photo temporaires, lance MCP sur un port libre, puis traverse réellement BGE-M3, le VLM, CLIP, Qdrant et LangGraph. Il vérifie la réponse et les références attendues. Les processus et collections propres au test sont nettoyés à la fin ; les services Ollama et Qdrant doivent déjà fonctionner.

Résultats observés le 26 novembre 2026 : **66 tests courants réussis**, **16 tests de stockage réussis** avec les modes mémoire, disque et HTTP, et **1 test d'intégration avec modèles réels réussi**. Ces suites se recouvrent ; leurs nombres ne s'additionnent pas. Le test réel a répondu sur le code E02 avec une référence à `manuel_smoke.pdf, page 1`. Ces essais sur une petite fixture ne remplacent pas une évaluation sur un corpus représentatif.

### Dépannage

- **Qdrant inaccessible** : vérifier `docker compose ps`, `docker compose logs qdrant` et `QDRANT_URL`.
- **Modèle absent** : vérifier `ollama list` puis télécharger le modèle configuré avec `ollama pull`.
- **Dimension incompatible** : BGE-M3 attend 1024 dimensions ; vérifier `.env` et réindexer. Les anciens vecteurs Nomic/PGVector ne sont pas réutilisables.
- **API injoignable** : lancer `uv run maintidoc-api` et vérifier `API_URL` ; Streamlit affiche la commande à exécuter.
- **MCP inaccessible** : lancer `uv run maintidoc-mcp` et vérifier `MCP_URL`.
- **Indexation longue** : suivre le terminal MCP ; un second clic attend le même traitement. En cas d'échec, un nouveau clic peut réessayer.

Pour arrêter Qdrant sans supprimer ses données : `docker compose stop qdrant`.

## Documentation

| Document | Pour qui |
| --- | --- |
| [Guide utilisateur](docs/guide_utilisateur.md) | Techniciens et chefs d'équipe : questions, photos, tickets, bots Discord et Telegram |
| [Documentation technique](docs/documentation_technique.md) | Développeurs : composants, flux, sécurité, configuration, extension |
| [Guide d'installation](docs/guide_installation.md) | Installation locale ou avec Docker Compose, versions figées |
| [Workflow LangGraph](docs/workflow_langgraph.md) | Graphe de l'étape 3, transitions et approbation |
| [Livrables L1.1 à L4.7](docs/livrables.md) | Correspondance entre la feuille de route et le dépôt, état de chaque livrable |
| [Note de cadrage](docs/L1.1_note_de_cadrage.md), [rapport de tests](docs/L1.6_rapport_tests.md) | Brouillons des livrables L1.1 et L1.6, à relire par l'équipe |

## État du projet

Les étapes ci-dessous reprennent la feuille de route pédagogique. Les tests techniques ne suffisent pas à valider tous les critères de chaque étape.

| Étape | Réalisé | À compléter |
| --- | --- | --- |
| 1 — RAG documentaire | Extraction, découpage, métadonnées du manifeste, OCR des pages scannées, BGE-M3, Qdrant, API FastAPI et Streamlit ; corpus de 32 documents sur deux familles (pompes, imprimantes) et documents transverses, droits documentaires par rôle | Relecture du corpus et des fiches fictives par l'équipe ; campagne de tests sur l'index final ([L1.6](docs/L1.6_rapport_tests.md)) |
| 2 — Multimodalité et fine-tuning | Figures décrites par VLM, tableaux, schémas, photo envoyée depuis Streamlit et décrite par le VLM au moment de la question, recherche par photo et texte-image avec CLIP multilingue, OCR des pages scannées ; outils du jeu d'adaptation (génération bilingue, quasi-doublons, négatifs filtrés, vérification, exports reranker et LLaMA-Factory) ; fusion RRF et reranker activables dans le RAG (`RECHERCHE_RRF`, `RECHERCHE_RERANKER`) ; réponse documentaire avec incertitude et clarification (aucun passage retrouvé, photo ambiguë) | Vérification de 800 à 1 500 exemples, adaptation et comparaison nDCG@5/MRR@10 sur ces exemples vérifiés (la chaîne `maintidoc-reranker` est prête) |
| 3 — Agentique et MCP | Routage LangGraph, client/serveur MCP documentaire, agent garantie ; serveur MCP de maintenance simulé (historique, tickets ouverts, création), brouillons, interruption pour une approbation liée au contenu et à l'utilisateur, comptes et droits par site et rôle, idempotence, scénario de démonstration, tests d'injection | Mémoire d'approbation persistante, modification d'un brouillon, données de maintenance réelles, évaluation de l'analyse du modèle |
| 4 — Intégration et déploiement | Bots Discord et Telegram sur une logique commune (liaison de compte par code à usage unique), limites d'appels, image Docker et Compose pour tous les services, guide d'installation, tests d'injection, d'accès et d'approbation, banc de 158 scénarios avec rapport de mesures, guide utilisateur et documentation technique | Essai réel du bot Discord puis du bot Telegram, campagne complète du banc, identités fédérées (JWT/OAuth), PostgreSQL/MinIO, MLflow, monitoring, démonstration finale |

Le registre de garanties fictif est un complément ; l'historique de maintenance demandé par la feuille de route est fourni par le serveur de maintenance simulé.

## Limites

Chaque question démarre un nouvel état : l'historique affiché par Streamlit n'est pas une mémoire conversationnelle. La reconstruction des tableaux sans bordures n'est pas implémentée.

Les fichiers importés sont validés et confinés aux répertoires locaux. Les extraits et les images sont traités comme des données non fiables dans les prompts ; des tests et 10 scénarios du banc contrôlent l'injection, sans prouver qu'aucune ne peut réussir. Les droits documentaires dépendent du rôle, pas encore du site ni de l'équipement. `.env`, les documents importés et les données Qdrant restent exclus de Git.

Les fils en attente d'approbation sont gardés en mémoire par l'API : un redémarrage les perd, et une approbation reçoit alors « reposez la question ». Un ticket déjà créé reste en base. Un brouillon ne se modifie pas avant l'approbation : l'annuler puis reformuler la demande. Actualiser la page Streamlit (F5) ouvre une nouvelle session : il faut se reconnecter, et le brouillon affiché est perdu ; il expire au bout de 15 minutes sans créer de ticket. Les clés de démonstration n'expirent pas et les données de maintenance sont simulées.

Les descriptions visuelles peuvent être imprécises et une ressemblance ne suffit pas à établir un diagnostic. Le système ne pilote aucun équipement et ne remplace pas un technicien habilité.

## Références

- [Projet source Agentic-AI-MCP, commit 4878191](https://github.com/dounia1230/Agentic-AI-MCP/tree/48781917a48a68ad1b34dc72036e5178f2e63b8b)
- [BGE-M3 — BAAI](https://huggingface.co/BAAI/bge-m3)
- [BGE-M3 dans Ollama](https://ollama.com/library/bge-m3)
- [Documentation Qdrant](https://qdrant.tech/documentation/quickstart/)
