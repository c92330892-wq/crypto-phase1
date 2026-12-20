"""
REGLES DE H2 ET H3. Ce fichier servira au backtest ET au scan de l'application.
Regles ecrites AVANT tout resultat, le 20/12/2026.

Bougies de 4 h. Signal a la cloture d'une bougie, entree a l'ouverture suivante.
sigma = variation habituelle du token sur 24 h (mesuree sur les 30 jours
        precedents, sans compter les dernieres 24 h).
"""
import numpy as np
import pandas as pd

PAR_JOUR = 6                      # bougies de 4 h par jour
HISTO = 30 * PAR_JOUR
AGE_MIN = 120 * PAR_JOUR
# Volume quotidien median sur Binance ($). Les spreads passes n'existent pas
# gratuitement : le volume sert donc de substitut pour former les groupes.
BORNES = ((50e6, 1), (10e6, 2), (2e6, 3))
SIGMA_MIN, SIGMA_MAX = 0.02, 0.20  # trop calme : les frais mangent tout ; trop agite : refuse

# 3 parametres par hypothese, pas plus
H2 = {"k": 3.0, "m": 1.0, "jours": 5}    # chute en sigma, stop/objectif en sigma, duree
H3 = {"k": 3.0, "v": 3.0, "m": 1.0}      # hausse en sigma, volume x habituel, stop en sigma
H3_JOURS = 10                            # fixe par le mandat (1 a 10 jours)
VOISINS = {                              # robustesse : un seul parametre change a la fois
    "H2": [{"k": 2.5}, {"k": 3.5}, {"m": 0.75}, {"m": 1.5}, {"jours": 3}, {"jours": 8}],
    "H3": [{"k": 2.5}, {"k": 3.5}, {"v": 2.0}, {"v": 5.0}, {"m": 0.75}, {"m": 1.5}],
}
BASE = {"H2": H2, "H3": H3}
RISQUE = {"H2": 0.005, "H3": 0.0025}     # perte prevue par trade
RISQUE_TOTAL = 0.02


def indicateurs(df):
    """Uniquement des donnees connues a la cloture de chaque bougie."""
    c = df["c"]
    lr = np.log(c / c.shift(1))
    vol24 = df["vq"].rolling(PAR_JOUR).sum()
    x = pd.DataFrame({
        "r24": np.log(c / c.shift(PAR_JOUR)),
        "sigma": (lr.rolling(HISTO).std() * np.sqrt(PAR_JOUR)).shift(PAR_JOUR),
        "vol24": vol24,
        "median": vol24.rolling(HISTO).median().shift(PAR_JOUR)})
    g = np.zeros(len(x), dtype=np.int8)
    for borne, n in reversed(BORNES):
        g[(x["median"] >= borne).to_numpy()] = n
    x["groupe"] = g
    x["eligible"] = (np.arange(len(x)) >= AGE_MIN) & np.isin(g, (2, 3)) \
        & x["sigma"].between(SIGMA_MIN, SIGMA_MAX).to_numpy()
    return x


def signaux(nom, x, p):
    """Vrai a la premiere bougie ou la condition apparait."""
    if nom == "H2":
        s = x["r24"] <= -p["k"] * x["sigma"]
    else:
        s = (x["r24"] >= p["k"] * x["sigma"]) & (x["vol24"] >= p["v"] * x["median"])
    s = s.to_numpy()
    neuf = s.copy()
    neuf[1:] &= ~s[:-1]
    return neuf & x["eligible"].to_numpy()


def sortie(nom, p, o, h, l, c, i, sigma):
    """
    Deroule un trade entre a l'ouverture de la bougie i.
    Renvoie [(bougie, part vendue, prix, type)], type = stop / objectif / duree / fin.
    Stop et objectif touches dans la meme bougie : on compte le stop.
    """
    entree, d = o[i], p["m"] * sigma
    stop, objectif = entree * (1 - d), entree * (1 + d)
    duree = int((p["jours"] if nom == "H2" else H3_JOURS) * PAR_JOUR)
    ventes, reste, haut = [], 1.0, 0.0
    fin = min(i + duree, len(c)) - 1
    for j in range(i, fin + 1):
        if l[j] <= stop:                         # ouverture sous le stop : prix pire
            ventes.append((j, reste, min(stop, o[j]), "stop"))
            return ventes
        if reste == 1.0 and h[j] >= objectif:
            if nom == "H2":
                ventes.append((j, 1.0, objectif, "objectif"))
                return ventes
            ventes.append((j, 0.5, objectif, "objectif"))
            reste = 0.5
        if reste < 1.0:                          # stop suiveur, actif a la bougie suivante
            haut = max(haut, c[j])
            stop = max(stop, haut * (1 - d))
    # fin == derniere bougie disponible : token retire de la cote
    ventes.append((fin, reste, c[fin], "duree" if i + duree <= len(c) else "fin"))
    return ventes
