"""Perte de bge-reranker : softmax sur le positif et ses négatifs difficiles.

Équivaut à MultipleNegativesRankingLoss sans négatifs aléatoires, avec les logits
bruts, mais note toutes les paires d'un lot en un seul passage : appeler le modèle
une fois par colonne sur une seule séquence est neuf fois plus lent sur ce GPU.
"""

import torch
from torch import nn


class PerteParGroupe(nn.Module):
    def __init__(self, model, taille_passage: int = 32) -> None:
        super().__init__()
        self.model = model
        self.taille_passage = taille_passage

    def forward(
        self, inputs: list[list[str]], labels=None, prompt=None, task=None
    ) -> torch.Tensor:
        questions, documents = inputs[0], inputs[1:]
        # Pour chaque question : le positif d'abord, puis ses négatifs.
        paires = [
            (question, colonne[i])
            for i, question in enumerate(questions)
            for colonne in documents
        ]
        logits = []
        for debut in range(0, len(paires), self.taille_passage):
            jetons = self.model.preprocess(
                paires[debut : debut + self.taille_passage], prompt=prompt, task=task
            )
            jetons = {
                cle: valeur.to(self.model.device)
                if isinstance(valeur, torch.Tensor)
                else valeur
                for cle, valeur in jetons.items()
            }
            logits.append(self.model(jetons)["scores"].view(-1))
        groupes = torch.cat(logits).float().view(len(questions), len(documents))
        cibles = torch.zeros(len(questions), dtype=torch.long, device=groupes.device)
        return nn.functional.cross_entropy(groupes, cibles)

    def get_config_dict(self) -> dict:
        return {"taille_passage": self.taille_passage}
