# Livrables de MAINTiDOC (L1.1 à L4.7)

Correspondance entre les livrables de la feuille de route et le dépôt. État au 20 décembre 2026 :

- **fait** : le livrable existe et des tests automatisés le couvrent ;
- **partiel** : le code est prêt, mais une étape humaine ou une mesure manque ;
- **à faire** : le livrable reste à produire.

## Étape 1 — RAG documentaire

| Réf. | Livrable | Où | État | Preuves et remarques |
| --- | --- | --- | --- | --- |
| L1.1 | Note de cadrage et architecture | [L1.1_note_de_cadrage.md](L1.1_note_de_cadrage.md), README (architecture cible) | partiel | Brouillon à relire et compléter par l'équipe (calendrier réel, répartition des rôles). |
| L1.2 | Pipeline d'ingestion documentaire | `src/maintidoc/ingestion/` (`pipeline`, `pdf_parser`, `chunking`, `manifeste`, `corpus`), `uv run maintidoc-index` | fait | PyMuPDF, OCR Tesseract `fra+eng` des pages sans texte, tableaux, figures décrites par le VLM, métadonnées du manifeste. Tests : `test_documentation`, `test_ocr`, `test_manifeste`, `test_corpus`. |
| L1.3 | Index Qdrant et métadonnées | `src/maintidoc/retrieval/vector_store.py` | fait | Collections texte (BGE-M3) et figures (CLIP), point d'état de la version active ; métadonnées `famille`, `equipment_id`, `version_document`, `droits_acces`, page et source. Tests : `test_stockage` (mémoire et disque, serveur avec `RUN_QDRANT_TESTS=1`). |
| L1.4 | API FastAPI et chaîne RAG | `src/maintidoc/api/main.py`, `src/maintidoc/retrieval/rag.py`, `src/maintidoc/mcp/` | fait | Réponse avec citations fichier et page, filtrée selon les droits du compte. Tests : `test_api`, `test_documentation`, `test_serveur_documentaire`. |
| L1.5 | Interface de démonstration Streamlit | `clients/streamlit_app.py` | fait | Connexion par clé, questions, figures citées, photo, import de manuels (chefs d'équipe), fiche équipement, brouillons de tickets. Tests : `test_streamlit_app`. |
| L1.6 | Rapport de tests documentaires et d'accès | [L1.6_rapport_tests.md](L1.6_rapport_tests.md) | partiel | Brouillon : à compléter avec une campagne sur l'index final (banc d'essai complet). |

Critère de validation : une question technique produit une réponse fondée sur des passages accessibles au compte, avec des références vérifiables. Les tests le vérifient sur un index simulé. Le banc d'essai mesure en plus la part de citations vérifiables sur l'index réel.

## Étape 2 — Multimodalité et fine-tuning

| Réf. | Livrable | Où | État | Preuves et remarques |
| --- | --- | --- | --- | --- |
| L2.1 | Module d'analyse d'images avec VLM | `src/maintidoc/models/vlm.py`, `src/maintidoc/models/qwen_vl.py` | fait | Description des figures à l'indexation et de la photo au moment de la question. Ollama (`qwen3.5:4b`) par défaut, Qwen2.5-VL 4 bits (avec adaptateur LoRA facultatif) avec `VLM_BACKEND=qwen_vl`. Tests : `test_vision`, `test_qwen_vl`, `test_documentation`. Le service Qwen2.5-VL n'a été essayé qu'avec un modèle simulé. |
| L2.2 | Pipeline RAG multimodal | `src/maintidoc/retrieval/` | fait | BM25 français et BGE-M3 ; CLIP multilingue (photo vers figure, texte vers figure) ; fusion RRF et reranker activables (`RECHERCHE_RRF`, `RECHERCHE_RERANKER`). |
| L2.3 | Jeu de données d'adaptation | `src/maintidoc/training/`, `data/datasets/reranker/exemples.jsonl` (hors git) | partiel | 1 392 exemples générés (801 Epson, 591 pompes ; questions 2 en français et 1 en anglais par passage). 198 exemples Epson Wi-Fi, réseau, pilotes et numérisation rejetés par la règle « hors périmètre maintenance » (10 % gardés pour la vérification) ; 1 194 restent `a_verifier`. La feuille de route demande 800 à 1 500 exemples **vérifiés** : la vérification humaine, découpable en lots par membre (`maintidoc-dataset lots`, `verifier --fichier`, `fusionner`), reste à faire. |
| L2.4 | Reranker adapté et versionné | `src/maintidoc/training/train.py`, `data/modeles/reranker/` (hors git) | partiel | Chaîne prête et versionnée (réglages, empreinte du jeu, commit, indicateur d'arbre modifié). Seul un essai technique sur exemples non vérifiés existe. |
| L2.5 | Rapport comparatif des métriques | `src/maintidoc/training/evaluate.py` | à faire | Comparaison sans reranker, reranker de base et reranker adapté (nDCG@5, MRR@10, recall@20, par langue et par famille) prête ; à produire après la vérification et l'entraînement réel. |
| L2.6 | Application V2 texte + photographie | Streamlit (photo dans la barre latérale), `clients/cli.py --photo`, bots Discord et Telegram | fait | La photo part à l'API, puis le VLM la décrit et CLIP la compare aux figures. Photo ambiguë : clarification explicite. Tests : `test_streamlit_app`, `test_documentation`. |

Critère de validation : une photographie donne une réponse sourcée ou une clarification explicite. Le code le fait, et les tests le vérifient avec des modèles simulés. Il reste à le mesurer sur de vraies photos d'équipement, que le corpus ne contient pas.

## Étape 3 — Orchestration agentique et MCP

| Réf. | Livrable | Où | État | Preuves et remarques |
| --- | --- | --- | --- | --- |
| L3.1 | Workflow LangGraph documenté | [workflow_langgraph.md](workflow_langgraph.md), `src/maintidoc/agents/` | fait | Le diagramme Mermaid est vérifié par un test (`test_readme_graphe`). |
| L3.2 | Serveur MCP de démonstration | `src/maintidoc/mcp/maintenance_serveur.py`, `maintenance_outils.py` | fait | `get_equipment_history`, `get_open_tickets`, `create_ticket(…, approval_token)`. Tests : `test_maintenance_serveur`, `test_maintenance_outils`. |
| L3.3 | Client MCP intégré | `src/maintidoc/mcp/client.py` | fait | Assertion d'identité HMAC en en-tête. Tests : `test_client_maintenance`. |
| L3.4 | Génération de brouillons de tickets | `src/maintidoc/agents/maintenance.py` | fait | Sortie structurée, données délimitées et traitées comme non fiables. Tests : `test_agent_maintenance`. |
| L3.5 | Validation humaine et contrôles d'accès | `src/maintidoc/api/main.py` (approbation), `security/jetons.py`, `security/roles.py` | fait | Jeton lié au contenu exact, au compte et à une durée ; idempotence ; annulation. Tests : `test_api_approbation`, `test_graphe_maintenance`, `test_jetons`. |
| L3.6 | Démonstration de bout en bout | `scripts/demo_etape3.py` | fait | Scénario complet par la vraie API, sur données temporaires (`--modele-simule` sans Ollama). Test : `test_demo_etape3`. |

## Étape 4 — Messagerie, sécurité et déploiement

| Réf. | Livrable | Où | État | Preuves et remarques |
| --- | --- | --- | --- | --- |
| L4.1 | Bot Telegram ou Discord opérationnel | `src/maintidoc/bot/` (`service`, `discord_bot`, `telegram`), `uv run maintidoc-discord`, `uv run maintidoc-bot` | partiel | La feuille de route demande un bot Telegram ou Discord (discord.py). Les deux partagent la même logique : toutes les commandes de la feuille de route, la photo, l'approbation et l'annulation, testées sans réseau (`test_bot_discord`, `test_bot_telegram`, `test_bot_service`). Discord : application installée sur le compte de l'utilisateur, utilisée en message privé seulement (photo, questions, commandes). Reste l'essai réel avec le bot Discord (jeton dans `.env`), puis Telegram. |
| L4.2 | Backend intégré avec gestion des identités | `src/maintidoc/api/`, `security/comptes.py`, `security/liaisons.py`, `security/limites.py` | fait | Comptes à clé hachée, rôles et sites ; liaison Telegram par code à usage unique ; limites d'appels par compte. Tests : `test_comptes`, `test_liaisons`, `test_limites`. |
| L4.3 | Docker Compose et guide d'installation | `docker-compose.yml`, `Dockerfile`, [guide_installation.md](guide_installation.md) | fait | Versions figées (Python, uv, Qdrant, Ollama, `uv.lock`). Tests : `test_deploiement`, `test_ecoute_mcp`. |
| L4.4 | Tests automatisés et scénarios de sécurité | `tests/` (dont `test_securite.py`) | fait | Injection de consignes (documents, photos, question, historique), contrôle d'accès, approbation. Tests avec modèles réels : `RUN_MODEL_TESTS=1`. |
| L4.5 | Rapport d'évaluation et de performances | `src/maintidoc/evaluation/banc.py`, `evaluation/scenarios.yaml`, `evaluation/rapports/` | partiel | 158 scénarios ; un échantillon de 10 exécuté sur l'index réindexé (`evaluation/rapports/banc-20261220-0544/`, résumé dans [L1.6](L1.6_rapport_tests.md)) : 5 réussis sur 10, 30 citations vérifiables sur 30. Campagne complète à faire. |
| L4.6 | Documentation utilisateur et technique | [guide_utilisateur.md](guide_utilisateur.md), [documentation_technique.md](documentation_technique.md), README | fait | À relire par l'équipe. |
| L4.7 | Démonstration et soutenance finale | — | à faire | À préparer par l'équipe. Supports possibles : `scripts/demo_etape3.py`, le banc d'essai, le bot. |

Critère de validation de l'étape 4 : depuis Telegram ou Discord, un technicien envoie une photo, reçoit une réponse sourcée, consulte un historique et approuve un ticket ; les actions non autorisées sont bloquées. Chaque étape est couverte par les tests du bot et de l'API. La démonstration avec un vrai bot (Discord d'abord) reste à faire.
