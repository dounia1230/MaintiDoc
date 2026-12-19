# Workflow LangGraph de MAINTiDOC (livrable L3.1)

Ce document décrit le graphe construit par `maintidoc.agents.graph.construire_graphe()`. Le diagramme ci-dessous est la sortie exacte de `construire_graphe().get_graph().draw_mermaid()` ; le test `tests/test_readme_graphe.py` échoue s'il ne correspond plus au code.

## Graphe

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

Les flèches pleines sont des transitions fixes ; les flèches pointillées sont conditionnelles.

## État partagé (`agents/state.py`)

| Champ | Rôle |
| --- | --- |
| `question`, `photo_reference` | Demande de l'utilisateur |
| `utilisateur` | Compte authentifié par l'API : identifiant, rôle, sites. Absent pour le client terminal |
| `destination` | Choix de l'orchestrateur : `documentation`, `garantie`, `maintenance` ou `fin` |
| `equipement` | Identifiant repéré dans la question, en majuscules |
| `donnees_maintenance` | Historique et tickets ouverts lus par MCP (données non fiables) |
| `brouillon` | `id`, `equipement`, `titre`, `description`, `empreinte`, `expire_le` |
| `decision`, `jeton` | Décision du technicien et jeton d'approbation signé par l'API |
| `ticket` | Ticket créé (ou déjà créé pour ce brouillon) |
| `reponse`, `clarification`, `erreur` | Réponse affichée, demande de précision, erreur de création |

## Transitions

| Nœud | Condition | Suivant |
| --- | --- | --- |
| `orchestrateur` | Identifiant d'équipement dans la question (`IMP-CASA-01`, `P-101`…), sans appel au modèle ; ou routeur Pydantic « maintenance » | `identifier_equipement` |
| `orchestrateur` | Routeur « documentation » ou « garantie » | `agent_documentaire` ou `agent_garantie` |
| `orchestrateur` | Une réponse est prête | fin |
| `agent_documentaire` | Recherche par le serveur MCP documentaire puis RAG | `orchestrateur` |
| `agent_garantie` | Registre de garanties fictif | `orchestrateur` |
| `identifier_equipement` | Aucun compte, aucun ou plusieurs identifiants : message ou demande de précision | `orchestrateur` |
| `identifier_equipement` | Un seul identifiant | `consulter_maintenance` |
| `consulter_maintenance` | Équipement inconnu, site non autorisé, serveur injoignable | `orchestrateur` |
| `consulter_maintenance` | `get_equipment_history` et `get_open_tickets` lus | `analyser_demande` |
| `analyser_demande` | Ticket nécessaire, aucun ticket ouvert ne le couvre, titre et description valides | `attendre_approbation` |
| `analyser_demande` | Consultation, ticket existant, rôle sans droit, analyse inexploitable | `orchestrateur` |
| `attendre_approbation` | `interrupt()` ; reprise `approuver` avec un jeton | `enregistrer_ticket` |
| `attendre_approbation` | Reprise `annuler` | `orchestrateur` |
| `enregistrer_ticket` | `create_ticket` réussi, ou ticket déjà créé pour ce brouillon | `orchestrateur` |
| `enregistrer_ticket` | Échec de création : erreur affichée, même brouillon | `attendre_approbation` |

## Interruption, reprise et checkpointer

Le graphe est compilé avec un checkpointer `InMemorySaver` (`graph.MEMOIRE`). Chaque question ouvre un fil (`conversation_id`). Si le parcours s'arrête sur `interrupt()`, l'état du fil reste en mémoire et l'API renvoie `statut: "approbation_requise"` avec le brouillon. Un fil sans brouillon est supprimé dès la fin.

La reprise passe par `graph.reprendre(conversation_id, decision)`, qui relance le fil avec `Command(resume=decision)`. `graph.etat_conversation()` donne le propriétaire du fil, le brouillon et l'état d'attente ; un fil interrompu par une panne n'est ni en attente ni terminé, et l'API répond « reposez la question ».

```mermaid
sequenceDiagram
    actor T as Technicien
    participant S as Streamlit
    participant A as API FastAPI
    participant G as Graphe LangGraph
    participant M as Serveur MCP maintenance
    T->>S: « IMP-CASA-01 fait des bourrages papier »
    S->>A: POST /questions (clé Bearer)
    A->>G: interroger(question, utilisateur)
    G->>M: get_equipment_history, get_open_tickets (identité signée)
    M-->>G: historique et tickets du site autorisé
    G->>G: analyse (sortie structurée, aucun outil)
    G-->>A: interrupt() : brouillon + empreinte
    A-->>S: approbation_requise
    T->>S: Approuver
    S->>A: POST /conversations/{id}/approbation (empreinte affichée)
    A->>A: propriétaire, empreinte, rôle, expiration ; signe le jeton (2 min)
    A->>G: reprendre(Command(resume={approuver, jeton}))
    G->>M: create_ticket(equipment_id, title, description, approval_token)
    M->>M: vérifie identité, site, jeton, empreinte ; idempotence par brouillon
    M-->>G: T-0004
    G-->>A: terminee, ticket
    A-->>S: Ticket T-0004 créé
```

## Garanties de conception

- Le modèle n'a accès à aucun outil : il analyse seulement l'historique, transmis comme données non fiables entre balises.
- `create_ticket` n'est appelé que par `enregistrer_ticket`, après une reprise portant un jeton signé par l'API au clic du propriétaire du brouillon.
- Le serveur relit le rôle et les sites dans la base des comptes, vérifie le jeton (utilisateur, équipement, empreinte du contenu exact, expiration) et refuse tout doublon pour un même brouillon.
- Ces garanties sont vérifiées par les tests `tests/test_graphe_maintenance.py`, `tests/test_api_approbation.py`, `tests/test_maintenance_outils.py` et par `scripts/demo_etape3.py` (livrable L3.6).
