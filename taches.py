"""Lance un test en arriere-plan : il continue si le telephone se verrouille."""
import re
import threading
import time
import traceback

_etat = {"nom": None, "fraction": 0.0, "message": "", "debut": 0.0}
_resultats, _erreurs = {}, {}
_verrou = threading.Lock()


def en_cours():
    return dict(_etat) if _etat["nom"] else None


def resultat(nom):
    return _resultats.get(nom)


def erreur(nom):
    return _erreurs.get(nom)


def progres(*a):
    """Accepte progres(fraction, message) ou progres(message)."""
    if len(a) == 2:
        _etat["fraction"], _etat["message"] = min(max(a[0], 0.0), 1.0), a[1]
        return
    _etat["message"] = a[0]
    m = re.search(r"(\d+)/(\d+)", a[0])
    if m:
        _etat["fraction"] = 0.8 * int(m[1]) / int(m[2])
    elif "H3" in a[0]:
        _etat["fraction"] = 0.9
    elif "H2" in a[0]:
        _etat["fraction"] = 0.82


def lancer(nom, fonction):
    """Un seul test a la fois. Renvoie False si un autre tourne deja."""
    with _verrou:
        if _etat["nom"]:
            return False
        _etat.update(nom=nom, fraction=0.0, message="Démarrage", debut=time.time())
        _erreurs.pop(nom, None)

    def travail():
        try:
            _resultats[nom] = fonction(progres)
        except BaseException as e:
            traceback.print_exc()
            _erreurs[nom] = f"{type(e).__name__} : {e}"
        finally:
            _etat["nom"] = None
    threading.Thread(target=travail, daemon=True).start()
    return True
