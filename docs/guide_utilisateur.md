# MAINTiDOC — Guide utilisateur

Ce guide s'adresse aux techniciens et aux chefs d'équipe. MAINTiDOC répond à vos questions à partir des manuels et des fiches internes autorisés pour votre compte. Il consulte l'historique des équipements et prépare des tickets que vous approuvez vous-même.

**À garder en tête** : MAINTiDOC ne pilote aucun équipement et ne donne aucun diagnostic garanti. Vérifiez toujours la page citée avant d'agir, et appliquez les consignes de sécurité de votre site.

## 1. Se connecter

Votre administrateur vous remet une **clé d'accès**, personnelle et à ne pas partager.

1. Ouvrez l'interface : http://127.0.0.1:8503.
2. Dans la barre latérale, collez votre clé, puis cliquez sur **Se connecter**.
3. Votre identifiant, votre rôle et vos sites s'affichent.

## 2. Poser une question sur la documentation

Écrivez votre question dans la zone de chat, en précisant le **modèle de l'appareil** : « Comment retirer un bourrage papier sur l'Epson ET-2850 ? », « Quelles consignes avant d'intervenir sur la pompe KSB Etanorm-RX ? ». Vous pouvez écrire en français ou en anglais.

La réponse contient :
- les indications tirées des documents, avec **le fichier et la page** ;
- jusqu'à deux figures ou pages des manuels ;
- éventuellement une ligne **Incertitude** (ce qui n'est pas sûr) ou **Clarification** (une question pour préciser votre demande) ;
- la liste **Sources consultées**.

Si aucun document accessible ne traite de votre question, MAINTiDOC le dit et vous demande de préciser le modèle ou le symptôme, au lieu d'inventer une procédure.

Chaque question est indépendante : rappelez le modèle de l'appareil à chaque fois.

## 3. Joindre une photo

Dans la barre latérale, section **Photo**, déposez une photo de l'appareil (PNG, JPEG ou WebP), puis posez votre question. La photo accompagne vos questions tant qu'elle reste déposée.

- MAINTiDOC décrit la photo automatiquement et cherche les figures des manuels qui lui ressemblent. La description est marquée « générée, à confirmer » : elle peut se tromper.
- Si la photo ressemble à plusieurs figures, ou à aucune, MAINTiDOC vous demande laquelle correspond, ou une photo de la plaque signalétique.

## 4. Consulter un équipement

Dans la barre latérale, section **Maintenance**, saisissez l'identifiant de l'équipement (par exemple `IMP-CASA-01` ou `P-101`), puis cliquez sur **Consulter** : interventions passées et tickets ouverts s'affichent. Vous ne voyez que les équipements de vos sites.

Vous pouvez aussi écrire dans le chat : « Historique de P-101 ».

## 5. Demander un ticket

Décrivez le problème dans le chat **en citant l'identifiant** : « IMP-CASA-02 fait des bourrages papier depuis ce matin ».

1. MAINTiDOC consulte l'historique et les tickets ouverts, puis propose un **brouillon** (titre et description).
2. Relisez le brouillon tel qu'il est affiché : c'est exactement ce qui sera enregistré.
3. Cliquez sur **Approuver** pour créer le ticket, ou sur **Annuler**.

Le brouillon expire au bout de 15 minutes. Aucun ticket n'est créé sans votre clic, et un double clic ne crée pas deux tickets. Si un ticket semblable est déjà ouvert, MAINTiDOC le signale.

## 6. Utiliser Discord ou Telegram

### Lier votre compte (une fois par messagerie)

1. Dans Streamlit, une fois connecté, cliquez sur **Lier une messagerie (Discord ou Telegram)**.
2. Envoyez au bot MAINTiDOC le message affiché, de la forme `/start ABCD2345`. Le code ne sert qu'une fois et expire au bout de 10 minutes.
3. Le bot confirme votre identifiant et votre rôle.

### Sur Discord

- Le bot s'utilise seulement en message privé : ajoutez l'application à votre compte (lien donné par l'administrateur, « Ajouter à mes applications »), puis ouvrez un message privé avec lui.
- Prenez ou choisissez une photo de l'appareil et envoyez-la, avec votre question en légende. Sans légende, le bot vous demande la question : votre message suivant porte sur cette photo. Un texte simple est une question sur la documentation. Les commandes ci-dessous fonctionnent aussi, en commande slash ou tapées en texte.
- Les longues réponses arrivent en plusieurs messages.
- Quand la réponse cite une page du manuel qui contient une figure, le bot envoie ensuite cette illustration (deux au plus), avec le manuel et la page. Sans page illustrée citée, il n'envoie que le texte.

### Commandes

| Commande | Usage |
| --- | --- |
| `/ask question` | Question sur la documentation |
| Photo avec la légende `/analyze question` (Telegram), `/analyze` avec l'option photo ou photo en message privé (Discord) | Analyse d'une photo de l'appareil |
| `/analyze question` | Nouvelle question sur la dernière photo envoyée |
| `/history IMP-CASA-01` | Historique d'un équipement |
| `/tickets P-101` | Tickets ouverts |
| `/create_ticket IMP-CASA-01 description` | Brouillon de ticket |
| `/approve` | Créer le ticket du brouillon affiché |
| `/cancel` | Abandonner le brouillon |

Le bot a les mêmes droits que votre compte, ni plus ni moins. Si vos clés sont réinitialisées, le bot vous demande de relier votre compte.

## 7. Pour les chefs d'équipe

- Vous lisez aussi les documents réservés (retours d'expérience, contrats et pièces, astreintes).
- Section **Manuels** de la barre latérale : **Ajouter un manuel PDF**, puis **Indexer les PDF**. L'indexation peut durer longtemps : chaque figure est décrite.

## 8. Messages fréquents

| Message | Que faire |
| --- | --- |
| « Clé d'accès invalide » | Vérifiez la clé ou demandez-en une nouvelle à l'administrateur. |
| « Trop de requêtes : réessayez dans N s » | Patientez : le nombre de questions par minute est limité. |
| « Base documentaire vide » | L'index n'est pas prêt : prévenez un chef d'équipe. |
| « Brouillon expiré » | Reposez la question pour obtenir un nouveau brouillon. |
| « Ce brouillon appartient à un autre compte » | Seul l'auteur de la demande peut l'approuver. |
| « Impossible de répondre… » | Un service est arrêté (API, Ollama, serveur MCP) : prévenez l'administrateur. |
