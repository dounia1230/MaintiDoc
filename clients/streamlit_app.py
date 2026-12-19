"""Interface Streamlit locale du SAV : chaque question lance un nouveau parcours."""

import asyncio
from io import BytesIO

import streamlit as st
from PIL import Image
from qdrant_client.http.exceptions import ApiException

from maintidoc.agents.graph import construire_graphe
from maintidoc.ingestion.uploads import enregistrer_fichier
from maintidoc.mcp.client import indexer_manuels, message_erreur
from maintidoc.retrieval.figures import figures_reponse
from maintidoc.retrieval.vector_store import manuels_indexes

ETAPES = {
    "orchestrateur": "Orchestrateur",
    "agent_documentaire": "Agent documentaire",
    "agent_garantie": "Agent garantie",
}


async def interroger(question, statut):
    graphe = construire_graphe()
    etat = {"question": question}
    reponse, parcours = "", []
    async for mise_a_jour in graphe.astream(etat, stream_mode="updates"):
        for nom, valeurs in mise_a_jour.items():
            parcours.append(ETAPES[nom])
            statut.write(f"{ETAPES[nom]} : terminé")
            if valeurs.get("reponse"):
                reponse = valeurs["reponse"]
    if not reponse:
        raise RuntimeError(
            "Le parcours s'est terminé sans réponse. Merci de réessayer."
        )
    parcours.append("END")
    return reponse, " → ".join(parcours)


def afficher_message(message):
    with st.chat_message(message["role"]):
        if message.get("erreur"):
            st.error(message["content"])
            with st.expander("Détails de l'erreur"):
                st.code(message["erreur"], language=None)
        else:
            # Les références fichier/page/figure sont conservées telles quelles.
            st.markdown(message["content"])
        for figure in message.get("figures", []):
            with Image.open(BytesIO(figure["contenu"])) as image:
                largeur = min(image.width, 680)
            st.image(
                figure["contenu"],
                caption=figure["legende"],
                width=largeur,
                output_format="PNG",
            )
        if message.get("parcours"):
            st.caption(message["parcours"])


def main():
    st.set_page_config(page_title="MAINTiDOC", page_icon="🔧", layout="centered")
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.header("Manuels")
        fichier = st.file_uploader(
            "Ajouter un manuel PDF",
            type=["pdf"],
            max_upload_size=50,
        )
        importer = fichier is not None and st.button(
            "Importer le fichier", key="importer"
        )
        indexer = st.button("Indexer les PDF", key="indexer")
        if fichier is not None and (importer or indexer):
            try:
                chemin = enregistrer_fichier(fichier.name, fichier.getvalue())
            except ValueError as erreur:
                st.error(str(erreur))
                indexer = False
            else:
                st.session_state["import_pdf"] = chemin.name
                if importer:
                    st.success(f"Fichier ajouté : {chemin.name}")
        if indexer:
            with st.spinner(
                "Indexation des PDF… Si un traitement est déjà en cours, attente de son résultat."
            ):
                try:
                    resultat = asyncio.run(indexer_manuels())
                except Exception as erreur:
                    st.error(f"Indexation échouée : {message_erreur(erreur)}")
                else:
                    st.session_state.pop("import_pdf", None)
                    st.success(resultat)
        if st.session_state.get("import_pdf"):
            st.info(
                f"PDF ajouté : {st.session_state['import_pdf']}. Cliquez sur Indexer les PDF."
            )
        st.caption(
            "Les PDF sont analysés avec LlamaIndex : texte, tableaux et descriptions visuelles. "
            "Un clic supplémentaire attend l'indexation existante."
        )
        try:
            manuels = manuels_indexes()
        except (ApiException, ValueError):
            st.caption("Liste des PDF indexés indisponible.")
        else:
            st.selectbox(
                "PDF indexés",
                manuels,
                index=None,
                placeholder="Voir les PDF indexés" if manuels else "Aucun PDF indexé",
                disabled=not manuels,
            )
        st.divider()
        st.caption(
            "Chaque question est indépendante. Précisez le modèle de l'appareil "
            "ou son numéro de série à chaque demande."
        )
        if st.button("Effacer l'historique", key="effacer", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.title("MAINTiDOC — Votre assistant de maintenance")
    st.write("Un problème avec votre appareil ? Trouvons la bonne réponse.")
    if not st.session_state.messages:
        documentation, garantie = st.columns(2)
        with documentation, st.container(border=True):
            st.subheader("Dépannage")
            st.write("Consultez vos manuels, avec les pages et figures utilisées.")
            st.caption("Exemple : Comment charger le papier sur une Epson ET-2850 ?")
        with garantie, st.container(border=True):
            st.subheader("Garantie")
            st.write(
                "Vérifiez la couverture de votre appareil avec son numéro de série."
            )
            st.caption("Exemple : Mon imprimante PX200-0042 est-elle sous garantie ?")

    for message in st.session_state.messages:
        afficher_message(message)

    saisie = st.chat_input("Décrivez votre problème ou posez votre question…")
    question = (saisie or "").strip()
    if not question:
        return
    message = {"role": "user", "content": question}
    st.session_state.messages.append(message)
    afficher_message(message)

    with st.status("Recherche d'une réponse…", expanded=True) as statut:
        try:
            reponse, parcours = asyncio.run(interroger(question, statut))
        except Exception as erreur:
            statut.update(label="La demande a échoué", state="error", expanded=False)
            message = {
                "role": "assistant",
                "content": "Impossible de répondre. Vérifiez qu'Ollama est démarré et, "
                "pour les manuels, que le serveur MCP est lancé et l'ingestion effectuée. "
                "Vous pouvez ensuite poser à nouveau votre question.",
                "erreur": str(erreur),
            }
        else:
            statut.update(label="Réponse prête", state="complete", expanded=False)
            message = {
                "role": "assistant",
                "content": reponse,
                "parcours": parcours,
                "figures": figures_reponse(reponse),
            }
    st.session_state.messages.append(message)
    afficher_message(message)


if __name__ == "__main__":
    main()
