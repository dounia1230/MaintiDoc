"""Limites d'appels par utilisateur, sur une fenêtre glissante, en mémoire du processus.

Chaque processus (API, bot) tient ses propres compteurs : un redémarrage les remet à zéro.
Seules les actions acceptées comptent : insister pendant un refus ne prolonge pas l'attente.
"""

import threading
import time
import weakref
from collections import deque
from collections.abc import Callable

# Toutes les limites créées, pour les remettre à zéro entre deux tests.
INSTANCES: "weakref.WeakSet[LimiteDebit]" = weakref.WeakSet()


class LimiteDebit:
    """Au plus `nombre` actions par clé sur `fenetre` secondes."""

    def __init__(
        self,
        nombre: int,
        fenetre: float = 60.0,
        horloge: Callable[[], float] = time.monotonic,
    ):
        self.nombre = nombre
        self.fenetre = fenetre
        self.horloge = horloge
        self._instants: dict[str, deque[float]] = {}
        self._verrou = threading.Lock()
        INSTANCES.add(self)

    def attente(self, cle: str) -> float:
        """0 si l'action est acceptée (et comptée), sinon les secondes à attendre."""
        maintenant = self.horloge()
        with self._verrou:
            instants = self._instants.setdefault(cle, deque())
            while instants and instants[0] <= maintenant - self.fenetre:
                instants.popleft()
            if len(instants) >= self.nombre:
                return instants[0] + self.fenetre - maintenant
            instants.append(maintenant)
            return 0.0

    def vider(self) -> None:
        with self._verrou:
            self._instants.clear()


def vider_tout() -> None:
    for limite in list(INSTANCES):
        limite.vider()
