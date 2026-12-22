"""Nœuds du graphe : orchestrateur, agent garantie local et agent documentaire MCP."""

from langchain.agents import create_agent
from langchain.tools import tool

from maintidoc.agents.garantie import consulter_garantie
from maintidoc.agents.maintenance import equipements_cites
from maintidoc.agents.state import Etat, Routage
from maintidoc.langue import CONSIGNE_LANGUE, langue_du_texte
from maintidoc.mcp import client
from maintidoc.models.vlm import modele

COMPTE_REQUIS = (
    "La recherche documentaire exige un compte : posez la question depuis "
    "l'application, ou avec --compte dans la ligne de commande."
)


def creer_agent_garantie():
    return create_agent(
        model=modele(),
        tools=[consulter_garantie],
        system_prompt=(
            "Tu es l'agent garantie du SAV. "
            + CONSIGNE_LANGUE
            + "Si le numéro de série manque, demande-le sans inventer de numéro. "
            "Sinon, appelle obligatoirement consulter_garantie et utilise exclusivement son résultat. "
            "Donne le statut, les dates et la date de vérification. "
            "Un numéro introuvable ne signifie pas que la garantie a expiré."
        ),
    )


async def creer_agent_documentaire(
    photo_reference: str, identifiant: str, question_originale: str
):
    # L'identité signée permet au serveur de filtrer les documents selon les droits.
    outil_distant = await client.outil_distant("rag_multimodal", identifiant)

    @tool(return_direct=True)
    async def rag_multimodal():
        """Rechercher dans les manuels et analyser la photo fournie, s'il y en a une."""
        # La photo vient de l'utilisateur : le LLM ne choisit jamais sa référence.
        return await outil_distant.ainvoke(
            {
                "question": question_originale,
                "photo_reference": photo_reference,
            }
        )

    return create_agent(
        model=modele(),
        tools=[rag_multimodal],
        system_prompt=(
            "Tu es l'agent documentaire du SAV. Appelle obligatoirement rag_multimodal. "
            "L'outil reçoit déjà la question originale et la référence photo si elle existe. "
            "La réponse de l'outil sera transmise directement avec ses sources. "
            "N'ajoute aucune connaissance technique personnelle. Si l'outil échoue, indique l'échec. "
            + CONSIGNE_LANGUE
        ),
    )


def creer_orchestrateur():
    """Le routeur est construit une fois par graphe ; le nœud rend la main au retour."""
    routeur = modele().with_structured_output(Routage, method="json_schema")

    async def orchestrateur(etat: Etat):
        # Au retour de l'agent, la réponse est déjà prête : on termine.
        if etat.get("reponse"):
            return {"destination": "fin"}
        # Un identifiant du parc désigne une demande de maintenance, sans modèle.
        if equipements_cites(etat["question"]):
            return {"destination": "maintenance"}
        decision = await routeur.ainvoke(
            [
                (
                    "system",
                    "Classe la demande du SAV dans une seule catégorie. "
                    "garantie : couverture, durée ou validité de garantie à partir d'un numéro de série. "
                    "documentation : panne, voyant, pictogramme, fonctionnement ou manuel : "
                    "comment réparer ou utiliser un appareil. "
                    "maintenance : historique des interventions, tickets ouverts, ou "
                    "enregistrer une panne pour un équipement du parc. "
                    "La présence d'un numéro de série ne suffit pas à choisir garantie.",
                ),
                ("human", etat["question"]),
            ]
        )
        return {"destination": decision.categorie}

    return orchestrateur


async def agent_garantie(etat: Etat):
    agent = creer_agent_garantie()
    resultat = await agent.ainvoke(
        {"messages": [("human", etat["question"])]},
        config={"recursion_limit": 12},
    )
    return {"reponse": resultat["messages"][-1].text}


async def agent_documentaire(etat: Etat):
    utilisateur = etat.get("utilisateur")
    if not utilisateur:
        # Sans compte, impossible de savoir quels documents la personne peut lire.
        return {
            "reponse": (
                "Document search requires an account. Sign in to the app or use --compte in the CLI."
                if langue_du_texte(etat["question"], question=True) == "en"
                else COMPTE_REQUIS
            )
        }
    # Le serveur MCP n'est nécessaire que pour la branche documentaire.
    agent = await creer_agent_documentaire(
        etat.get("photo_reference", ""), utilisateur["identifiant"], etat["question"]
    )
    question = etat["question"]
    if etat.get("photo_reference"):
        question += f"\nphoto_reference : {etat['photo_reference']}"
    resultat = await agent.ainvoke(
        {"messages": [("human", question)]},
        config={"recursion_limit": 12},
    )
    return {"reponse": resultat["messages"][-1].text}
