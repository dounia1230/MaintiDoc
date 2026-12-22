"""Interface Streamlit locale : chaque question passe par l'API MAINTiDOC."""

import hashlib
from datetime import datetime
from io import BytesIO

import streamlit as st
from PIL import Image

from maintidoc.api import client as api
from maintidoc.config import LONGUEUR_MAX_QUESTION
from maintidoc.retrieval.figures import PIED_SOURCES
from maintidoc.security.roles import peut_modifier_corpus

SANS_COMPTE = (
    "Connectez-vous avec votre clé d'accès dans la barre latérale. "
    "Les comptes de démonstration se créent avec : uv run maintidoc-comptes init"
)
TYPES_PHOTO = ["png", "jpg", "jpeg", "webp"]
DECISIONS = {
    "approuver": "Brouillon approuvé.",
    "annuler": "Brouillon annulé.",
}


def heure_locale(instant: str) -> str:
    return datetime.fromisoformat(instant).astimezone().strftime("%H:%M")


def message_resultat(resultat: dict) -> dict:
    """Message assistant tiré d'une réponse de l'API, brouillon éventuel compris."""
    return {
        "role": "assistant",
        "content": resultat["reponse"],
        "parcours": " → ".join(resultat["parcours"]),
        "figures": resultat.get("figures", []),
        "conversation_id": resultat.get("conversation_id"),
        "brouillon": resultat.get("brouillon")
        if resultat.get("statut") == "approbation_requise"
        else None,
        "decision": None,
        "erreur_creation": resultat.get("erreur"),
    }


def decider(message: dict, decision: str):
    """Transmettre la décision du technicien ; les boutons restent si elle échoue."""
    brouillon = message["brouillon"]
    with st.spinner("Transmission de la décision…"):
        try:
            resultat = api.approuver(
                message["conversation_id"],
                decision,
                brouillon["empreinte"],
                cle=st.session_state["cle"],
            )
        except api.ErreurAPI as erreur:
            st.error(erreur.message)
            return
    if resultat["statut"] == "terminee":
        message["decision"] = decision
        message["erreur_creation"] = None
        st.session_state.messages.append(message_resultat(resultat))
    else:
        # Échec de création : même brouillon, erreur affichée, boutons conservés.
        message["erreur_creation"] = resultat.get("erreur")
    st.rerun()


def afficher_brouillon(message: dict):
    brouillon = message["brouillon"]
    with st.container(border=True):
        st.subheader(f"Brouillon de ticket — {brouillon['equipement']}")
        # Le contenu approuvé s'affiche tel quel : aucune mise en forme ne doit
        # en masquer une partie.
        st.markdown("**Titre** :")
        st.text(brouillon["titre"])
        st.markdown("**Description** :")
        st.text(brouillon["description"])
        st.caption(f"Expire à {heure_locale(brouillon['expire_le'])}")
        if message.get("decision"):
            st.caption(DECISIONS[message["decision"]])
            return
        if message.get("erreur_creation"):
            st.error(message["erreur_creation"])
        approuver, annuler = st.columns(2)
        cle = message["conversation_id"]
        if approuver.button("Approuver", key=f"approuver_{cle}", type="primary"):
            decider(message, "approuver")
        if annuler.button("Annuler", key=f"annuler_{cle}"):
            decider(message, "annuler")


def afficher_message(message):
    with st.chat_message(message["role"]):
        if message.get("erreur"):
            st.error(message["content"])
            with st.expander("Détails de l'erreur"):
                st.code(message["erreur"], language=None)
        else:
            texte = message["content"]
            if message["role"] == "assistant" and PIED_SOURCES in texte:
                reponse, _, sources = texte.rpartition(PIED_SOURCES)
                st.markdown(reponse)
                with st.expander("Sources consultées", expanded=False):
                    st.markdown(sources)
            else:
                st.markdown(texte)
        if message.get("photo"):
            st.caption(f"Photo jointe : {message['photo']}")
        for figure in message.get("figures", []):
            with Image.open(BytesIO(figure["contenu"])) as image:
                largeur = min(image.width, 680)
            st.image(
                figure["contenu"],
                caption=figure["legende"],
                width=largeur,
                output_format="PNG",
            )
        if message.get("brouillon"):
            afficher_brouillon(message)
        if message.get("parcours"):
            st.caption(message["parcours"])


def barre_compte():
    st.header("Compte")
    compte = st.session_state.get("compte")
    if compte is None:
        saisie = st.text_input("Clé d'accès", type="password", key="saisie_cle")
        if st.button("Se connecter", key="connexion"):
            cle = saisie.strip()
            try:
                compte = api.moi(cle=cle)
            except api.ErreurAPI as erreur:
                st.error(erreur.message)
            else:
                st.session_state["cle"] = cle
                st.session_state["compte"] = compte
                st.session_state.messages = []
                st.rerun()
        return
    sites = ", ".join(compte["sites"])
    st.caption(f"Connecté : {compte['identifiant']} ({compte['role']}, {sites})")
    if st.button("Lier une messagerie (Discord ou Telegram)", key="lier_messagerie"):
        try:
            st.session_state["code_liaison"] = api.code_liaison(
                cle=st.session_state["cle"]
            )
        except api.ErreurAPI as erreur:
            st.error(erreur.message)
    code = st.session_state.get("code_liaison")
    if code:
        st.code(f"/start {code['code']}", language=None)
        st.caption(
            f"Envoyez ce message au bot MAINTiDOC (Discord ou Telegram). Code à usage unique. "
            f"Expire à {heure_locale(code['expire_le'])}."
        )
    if st.button("Se déconnecter", key="deconnexion"):
        for nom in (
            "cle",
            "compte",
            "fiche_equipement",
            "photo_importee",
            "code_liaison",
        ):
            st.session_state.pop(nom, None)
        st.session_state.messages = []
        st.rerun()


def barre_maintenance(cle: str):
    """Consultation directe d'un équipement : historique et tickets ouverts."""
    st.header("Maintenance")
    saisie = st.text_input(
        "Équipement", placeholder="IMP-CASA-01 ou P-101", key="equipement_saisi"
    )
    if st.button("Consulter", key="consulter_equipement"):
        equipement = saisie.strip().upper()
        try:
            st.session_state["fiche_equipement"] = {
                "historique": api.historique_equipement(equipement, cle=cle),
                "tickets": api.tickets_ouverts(equipement, cle=cle),
            }
        except api.ErreurAPI as erreur:
            st.session_state.pop("fiche_equipement", None)
            st.error(erreur.message)


def afficher_fiche_equipement(fiche: dict):
    equipement = fiche["historique"]["equipement"]
    with st.container(border=True):
        st.subheader(
            f"{equipement['id']} — {equipement['modele']}, site {equipement['site']}"
        )
        st.caption(
            f"N° de série {equipement['numero_serie']}, "
            f"mis en service le {equipement['mise_en_service']}"
        )
        st.markdown("**Interventions**")
        if fiche["historique"]["interventions"]:
            st.table(fiche["historique"]["interventions"])
        else:
            st.caption("Aucune intervention enregistrée.")
        st.markdown("**Tickets ouverts**")
        tickets = [
            {cle: ticket[cle] for cle in ("id", "titre", "description", "cree_le")}
            for ticket in fiche["tickets"]["tickets"]
        ]
        if tickets:
            st.table(tickets)
        else:
            st.caption("Aucun ticket ouvert.")
        st.caption(
            "Pour proposer un ticket, décrivez le problème dans le chat en citant "
            "l'identifiant : un brouillon vous sera soumis avant toute création."
        )


def barre_photo():
    st.header("Photo")
    st.file_uploader(
        "Photo de l'appareil (facultative)",
        type=TYPES_PHOTO,
        max_upload_size=50,
        key="photo_question",
    )
    st.caption(
        "La photo accompagne vos questions tant qu'elle reste ici. Sa description "
        "est générée automatiquement : vérifiez-la."
    )


def reference_photo(cle: str) -> str:
    """Importer la photo jointe une seule fois ; une autre photo est réimportée."""
    fichier = st.session_state.get("photo_question")
    if fichier is None:
        return ""
    contenu = fichier.getvalue()
    empreinte = hashlib.sha256(contenu).hexdigest()
    importee = st.session_state.get("photo_importee")
    if importee and importee["empreinte"] == empreinte:
        return importee["reference"]
    reference = api.importer_photo(fichier.name, contenu, cle=cle)
    st.session_state["photo_importee"] = {
        "empreinte": empreinte,
        "reference": reference,
    }
    return reference


def barre_manuels(cle: str, gestion_corpus: bool):
    st.header("Manuels")
    if gestion_corpus:
        fichier = st.file_uploader(
            "Ajouter un manuel PDF",
            type=["pdf"],
            max_upload_size=50,
            key="manuel_pdf",
        )
        importer = fichier is not None and st.button(
            "Importer le fichier", key="importer"
        )
        indexer = st.button("Indexer les PDF", key="indexer")
        if fichier is not None and (importer or indexer):
            try:
                nom = api.importer_document(fichier.name, fichier.getvalue(), cle=cle)
            except api.ErreurAPI as erreur:
                st.error(erreur.message)
                indexer = False
            else:
                st.session_state["import_pdf"] = nom
                if importer:
                    st.success(f"Fichier ajouté : {nom}")
        if indexer:
            with st.spinner(
                "Indexation des PDF… Si un traitement est déjà en cours, attente de son résultat."
            ):
                try:
                    resultat = api.indexer(cle=cle)
                except api.ErreurAPI as erreur:
                    st.error(f"Indexation échouée : {erreur.message}")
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
        manuels = api.documents_indexes(cle=cle)
    except api.ErreurAPI:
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
        "Chaque question est indépendante. Précisez le modèle de l'appareil, "
        "son numéro de série ou son identifiant de parc à chaque demande."
    )
    if st.button("Effacer l'historique", key="effacer", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def cartes_accueil():
    documentation, garantie, maintenance = st.columns(3)
    with documentation, st.container(border=True):
        st.subheader("Dépannage")
        st.write("Consultez vos manuels, avec les pages et figures utilisées.")
        st.caption("Exemple : Comment charger le papier sur une Epson ET-2850 ?")
    with garantie, st.container(border=True):
        st.subheader("Garantie")
        st.write("Vérifiez la couverture de votre appareil avec son numéro de série.")
        st.caption("Exemple : Mon imprimante PX200-0042 est-elle sous garantie ?")
    with maintenance, st.container(border=True):
        st.subheader("Maintenance")
        st.write(
            "Historique et tickets d'un équipement du parc ; un ticket n'est créé "
            "qu'après votre approbation."
        )
        st.caption(
            "Exemples : Historique de IMP-CASA-01 ; "
            "IMP-CASA-02 fait des bourrages papier"
        )


def main():
    st.set_page_config(page_title="MAINTiDOC", page_icon="🔧", layout="centered")
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        barre_compte()
        compte = st.session_state.get("compte")
        if compte is not None:
            barre_maintenance(st.session_state["cle"])
            barre_photo()
            barre_manuels(st.session_state["cle"], peut_modifier_corpus(compte["role"]))

    st.title("MAINTiDOC — Votre assistant de maintenance")
    st.write("Un problème avec votre appareil ? Trouvons la bonne réponse.")
    if compte is None:
        st.info(SANS_COMPTE)
    if compte is not None and st.session_state.get("fiche_equipement"):
        afficher_fiche_equipement(st.session_state["fiche_equipement"])
    if not st.session_state.messages:
        cartes_accueil()

    for message in st.session_state.messages:
        afficher_message(message)

    saisie = st.chat_input(
        "Décrivez votre problème ou posez votre question…",
        max_chars=LONGUEUR_MAX_QUESTION,
        disabled=compte is None,
    )
    question = (saisie or "").strip()
    if not question or compte is None:
        return
    photo = st.session_state.get("photo_question")
    message = {
        "role": "user",
        "content": question,
        "photo": photo.name if photo is not None else None,
    }
    st.session_state.messages.append(message)
    afficher_message(message)

    with st.status("Recherche d'une réponse…", expanded=True) as statut:
        try:
            reference = reference_photo(st.session_state["cle"])
            resultat = api.poser_question(
                question, reference, cle=st.session_state["cle"]
            )
        except api.ErreurAPI as erreur:
            statut.update(label="La demande a échoué", state="error", expanded=False)
            message = {
                "role": "assistant",
                "content": "Impossible de répondre. Vérifiez que l'API et Ollama sont "
                "démarrés et, pour les manuels, que le serveur MCP est lancé et "
                "l'ingestion effectuée. Vous pouvez ensuite poser à nouveau votre question.",
                "erreur": erreur.message,
            }
        else:
            for etape in resultat["parcours"]:
                if etape != "END":
                    statut.write(f"{etape} : terminé")
            libelle = (
                "Brouillon prêt : votre approbation est requise"
                if resultat.get("statut") == "approbation_requise"
                else "Réponse prête"
            )
            statut.update(label=libelle, state="complete", expanded=False)
            message = message_resultat(resultat)
    st.session_state.messages.append(message)
    afficher_message(message)


if __name__ == "__main__":
    main()
