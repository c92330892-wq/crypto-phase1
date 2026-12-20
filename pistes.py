"""
CAMPAGNE DE PISTES (20/12/2026). Regles et conditions ecrites AVANT le test.
H2 et H3 sont rejetees et ne sont pas retouchees. H1 attend le test de mardi.

Deux familles :
  A = allocation : on detient ou non, plusieurs semaines si la tendance dure.
      Sort du cadre "1 a 10 jours", accepte pour l'exploration seulement.
  T = trades de 1 a 10 jours, sur tokens liquides (groupe 1), marche porteur.
Les 12 derniers mois ne sont pas utilises.
"""
import numpy as np
import pandas as pd

import backtest as b
import strategie as s

VERSION = "pistes-v1"
JOUR = 86400
b.COUT[1], b.COUT_STOP[1] = 0.0010, 0.0010        # couts du groupe 1, hors frais
VOL_CIBLE = 0.15          # risque annuel vise : mise reduite quand le marche s'agite
MIN_LIGNES = 3            # jamais plus d'un tiers de la mise sur un seul petit nom
EVAL = pd.Timestamp("2020-05-01", tz="UTC").timestamp()
DEJA_TESTEES = 2          # H2 et H3 comptent dans la correction

PISTES = {
    "A1": ("BTC seulement si son prix depasse sa moyenne", {"sma": 100},
           [{"sma": x} for x in (50, 75, 125, 150, 200, 250)]),
    "A2": ("BTC et ETH, chacun selon sa tendance", {"sma": 100},
           [{"sma": x} for x in (50, 75, 125, 150, 200, 250)]),
    "A3": ("Panier des 10 plus liquides en tendance", {"sma": 100, "n": 10},
           [{"sma": 50}, {"sma": 75}, {"sma": 150}, {"sma": 200}, {"n": 5}, {"n": 15}]),
    "A4": ("Achat au plus haut 20 jours, sortie au plus bas 10 jours",
           {"haut": 20, "bas": 10, "n": 10},
           [{"haut": 15}, {"haut": 30}, {"haut": 40}, {"bas": 5}, {"bas": 15}, {"n": 5}]),
    "T5": ("Cassure d'un plus haut, marche porteur", {"n": 20, "m": 1.5, "sma": 100},
           [{"n": 10}, {"n": 40}, {"m": 1.0}, {"m": 2.0}, {"sma": 50}, {"sma": 200}]),
    "T6": ("Repli dans une tendance haussiere", {"k": 1.5, "m": 1.0, "sma": 50, "jours": 5},
           [{"k": 1.0}, {"k": 2.0}, {"m": 0.75}, {"m": 1.5}, {"sma": 30}, {"sma": 100}]),
}
NB_PISTES = len(PISTES) + DEJA_TESTEES
MIN_SEMAINES = 250        # remplace "100 trades" pour la famille A


# ------------------------------------------------------------- famille A
class Panneau:
    """Une ligne par jour, une colonne par token. Cloture a minuit UTC."""

    def __init__(self, toks):
        btc = max((x for x in toks if x.paire == "BTCUSDT"), key=lambda x: len(x.t))
        eth = max((x for x in toks if x.paire == "ETHUSDT"), key=lambda x: len(x.t))
        self.toks = [btc, eth] + [x for x in toks if x is not btc and x is not eth
                                  and (x.groupe == 1).any()]
        fins = btc.t + b.PAS
        self.fin = np.unique(fins // JOUR * JOUR)          # instants de cloture
        self.fin = self.fin[(self.fin > btc.t[0]) & (self.fin <= fins[-1])]
        n, m = len(self.fin), len(self.toks)
        self.C, self.O = np.full((n, m), np.nan), np.full((n, m), np.nan)
        self.V, self.G1 = np.zeros((n, m)), np.zeros((n, m), bool)
        for k, x in enumerate(self.toks):
            j = np.searchsorted(x.t + b.PAS, self.fin, side="right") - 1   # bougie cloturee
            vivant = (j >= 0) & (self.fin - (x.t[np.maximum(j, 0)] + b.PAS) < 2 * JOUR)
            self.C[vivant, k] = x.c[j[vivant]]
            self.V[vivant, k] = np.nan_to_num(x.median[j[vivant]])
            self.G1[vivant, k] = x.groupe[j[vivant]] == 1
            q = np.searchsorted(x.t, self.fin)             # premiere ouverture ensuite
            ok = vivant & (q < len(x.t))
            self.O[ok, k] = x.o[q[ok]]
            dernier = np.flatnonzero(vivant & (q >= len(x.t)))
            if len(dernier):                               # retire de la cote
                self.O[dernier[0], k] = x.c[-1]
        lr = pd.DataFrame(np.log(self.C)).diff()
        self.vol = (lr.rolling(30).std() * np.sqrt(365)).to_numpy()
        self.lundi = pd.to_datetime(self.fin, unit="s").dayofweek.to_numpy() == 0

    def moyenne(self, n):
        return pd.DataFrame(self.C).rolling(n).mean().to_numpy()

    def univers(self, n):
        """Les n plus liquides du groupe 1, liste refaite chaque lundi."""
        U, actuel = np.zeros_like(self.G1), np.zeros(self.G1.shape[1], bool)
        for d in range(len(U)):
            if self.lundi[d] or d == 0:
                v = np.where(self.G1[d], self.V[d], 0)
                actuel = np.zeros(len(v), bool)
                rang = np.argsort(-v)[:n]
                actuel[rang[v[rang] > 0]] = True
            U[d] = actuel
        return U

    def mises(self, garde, lignes):
        with np.errstate(all="ignore"):
            w = np.minimum(1.0, VOL_CIBLE / self.vol)
        garde = garde & np.isfinite(w) & np.isfinite(self.C)
        nb = np.maximum(garde.sum(1, keepdims=True), lignes)
        return np.where(garde, w / nb, 0.0)


def poids(nom, p, pan):
    """Part du capital visee a la cloture de chaque jour."""
    with np.errstate(invalid="ignore"):
        if nom in ("A1", "A2", "A3"):
            haut = pan.C > pan.moyenne(p["sma"])
            if nom == "A3":
                garde = haut & pan.univers(p["n"]) & haut[:, [0]]
                return pan.mises(garde, MIN_LIGNES)
            lignes = 1 if nom == "A1" else 2
            garde = np.zeros_like(haut)
            garde[:, :lignes] = haut[:, :lignes]
            return pan.mises(garde, lignes)
        prix = pd.DataFrame(pan.C)
        entree = pan.C > prix.rolling(p["haut"]).max().shift(1).to_numpy()
        sort = pan.C < prix.rolling(p["bas"]).min().shift(1).to_numpy()
    entree &= pan.univers(p["n"])
    garde, etat = np.zeros_like(entree), np.zeros(entree.shape[1], bool)
    for d in range(len(garde)):
        etat = (etat | entree[d]) & ~sort[d] & np.isfinite(pan.C[d])
        garde[d] = etat
    return pan.mises(garde, MIN_LIGNES)


def simuler(W, pan, frais, decalage=0):
    """Decision a la cloture du jour d, execution a l'ouverture suivante.
    Mises refaites le lundi ou quand la liste des tokens change."""
    if decalage:
        W = np.roll(W, decalage, axis=0)
    c = frais + b.COUT[1]
    R = np.nan_to_num(pan.O[1:] / pan.O[:-1] - 1)          # ouverture a ouverture
    A = W > 0
    change = pan.lundi.copy()
    change[1:] |= (A[1:] != A[:-1]).any(1)
    w, ret, echanges = np.zeros(W.shape[1]), np.zeros(len(R)), 0.0
    for d in range(len(R)):
        cible = W[d] if change[d] else w
        tourne = np.abs(cible - w).sum()
        echanges += tourne
        brut = 1 + cible @ R[d]
        ret[d] = (1 - tourne * c) * brut - 1
        w = cible * (1 + R[d]) / brut
    return ret, echanges


def hebdo(ret):
    n = len(ret) // 7 * 7
    return np.prod(1 + ret[:n].reshape(-1, 7), axis=1) - 1


def pf(x):
    perte = -x[x < 0].sum()
    return float(x[x > 0].sum() / perte) if perte else 0.0


def ratio(ret):
    return float(ret.mean() / ret.std() * np.sqrt(365)) if ret.std() else 0.0


def bas_hebdo(x, graine=1):
    """Moyennes hebdo retirees au sort par blocs de 4 semaines."""
    n, rng = len(x), np.random.default_rng(graine)
    a = rng.integers(0, n, (b.TIRAGES_MARGE, n // 4 + 1))
    idx = ((a[:, :, None] + np.arange(4)) % n).reshape(b.TIRAGES_MARGE, -1)[:, :n]
    return x[idx].mean(1)


def tester_allocation(nom, pan):
    titre, p, voisins = PISTES[nom]
    z = int(np.searchsorted(pan.fin, EVAL))
    W = poids(nom, p, pan)
    ret, ech = simuler(W, pan, b.F0)
    r = ret[z:]
    sem, moy = hebdo(r), None
    moy = bas_hebdo(sem)
    v = np.cumprod(1 + r)
    btc = np.nan_to_num(pan.O[1:, 0] / pan.O[:-1, 0] - 1)[z:]
    rng = np.random.default_rng(2)
    hasard = [ratio(simuler(W, pan, b.F0, int(q))[0][z:])
              for q in rng.integers(30, len(W) - 30, b.TIRAGES_HASARD)]
    rang = float((np.array(hasard) < ratio(r)).mean())
    res_v = [(ch, simuler(poids(nom, {**p, **ch}, pan), pan, b.F0)[0][z:]) for ch in voisins]
    res_v = [(ch, ratio(x), np.prod(1 + x) - 1) for ch, x in res_v]
    milieu = len(r) // 2
    moities = [float(np.prod(1 + x) - 1) for x in (r[:milieu], r[milieu:])]
    annees = pd.to_datetime(pan.fin[:-1][z:], unit="s").year
    baisse = b.baisse_max(np.r_[1.0, v])
    bons = sum(x[1] > 0 for x in res_v)
    res = {"nom": nom, "titre": titre, "p": p, "courbe": v, "dates": pan.fin[1:][z:],
           "z": float(moy.mean() / moy.std()) if moy.std() else 0.0,
           "bas_corrige": float(np.percentile(moy, 100 * 0.05 / NB_PISTES))}
    bas = float(np.percentile(moy, 5))
    res["conditions"] = [
        (f"Au moins {MIN_SEMAINES} semaines (mesure : {len(sem)})", len(sem) >= MIN_SEMAINES),
        (f"Profit factor hebdo >= {b.MIN_PF} (mesure : {pf(sem):.2f})", pf(sem) >= b.MIN_PF),
        (f"Perte max <= {b.MAX_BAISSE:.0%} (mesure : {baisse:.1%})", baisse <= b.MAX_BAISSE),
        (f"Bas de la marge a 90 % > 0 (mesure : {bas:+.3%} par semaine)", bas > 0),
        (f"Bat le hasard dans 95% des tirages (mesure : {rang:.0%})", rang >= b.NIVEAU_HASARD),
        (f"Au moins 4 variantes voisines sur 6 positives (mesure : {bons})", bons >= b.MIN_VOISINS),
        (f"Meilleur gain par unite de risque que BTC garde (mesure : {ratio(r):.2f} contre "
         f"{ratio(btc):.2f})", ratio(r) > ratio(btc)),
        (f"Positive sur les deux moities (mesure : {moities[0]:+.0%} / {moities[1]:+.0%})",
         min(moities) > 0)]
    ans = len(r) / 365
    f2 = simuler(W, pan, 0.0025)[0][z:]
    f3 = simuler(W, pan, 0.0080)[0][z:]
    res["fragile"] = np.prod(1 + f2) <= 1
    res["lignes"] = [
        f"Capital : {v[-1] - 1:+.0%} au total, {v[-1] ** (1 / ans) - 1:+.1%} par an",
        f"Investi en moyenne : {W[z:].sum(1).mean():.0%} du capital | jours en cash : "
        f"{(W[z:].sum(1) == 0).mean():.0%} | capital echange par an : {ech / ans:.1f} fois",
        f"Frais 0.25 % : {np.prod(1 + f2) - 1:+.0%} | frais 0.80 % : {np.prod(1 + f3) - 1:+.0%}",
        "Par annee : " + ", ".join(f"{a} {np.prod(1 + r[annees == a]) - 1:+.0%}"
                                   for a in sorted(set(annees))),
        "Voisines : " + ", ".join(f"{c} {x:+.0%}" for c, _, x in res_v)]
    return res


# ------------------------------------------------------------- famille T
def signaux_t(nom, p, tok, btc):
    c = pd.Series(tok.c)
    bt = pd.Series(btc.c)
    porteur_btc = (bt > bt.rolling((p["sma"] if nom == "T5" else 100) * s.PAR_JOUR).mean()).to_numpy()
    j = np.searchsorted(btc.t, tok.t, side="right") - 1
    porteur = (j >= 0) & porteur_btc[np.maximum(j, 0)]
    if nom == "T5":
        x = c > pd.Series(tok.h).rolling(p["n"] * s.PAR_JOUR).max().shift(1)
    else:
        x = (c > c.rolling(p["sma"] * s.PAR_JOUR).mean()) & (tok.x["r24"] <= -p["k"] * tok.x["sigma"])
    x = x.to_numpy()
    neuf = x.copy()
    neuf[1:] &= ~x[:-1]
    return neuf & porteur & tok.x["eligible"].to_numpy()


def tester_trades(nom, toks, btc, grille):
    titre, p, voisins = PISTES[nom]
    moteur = "H3" if nom == "T5" else "H2"        # memes sorties et memes risques

    def jouer(q):
        cands = []
        for k, tok in enumerate(toks):
            for i in np.flatnonzero(signaux_t(nom, q, tok, btc) & b.possibles(moteur, q, tok)):
                cands.append(b.faire_trade(moteur, q, k, tok, int(i)))
        cands.sort(key=lambda x: (x["t"], -x["liquidite"]))
        return b.portefeuille(moteur, cands, toks)
    pris = jouer(p)
    m, R = b.mesures(pris, b.F0)
    v = b.capital(moteur, pris, toks, b.F0, grille)
    baisse = b.baisse_max(v)
    res_v = [(ch, b.mesures(jouer({**p, **ch}), b.F0)[0]) for ch in voisins]
    bons = sum(x["R"] > 0 for _, x in res_v)
    res = {"nom": nom, "titre": titre, "p": p, "courbe": v, "dates": grille,
           "z": 0.0, "bas_corrige": -1.0}
    bas, rang = float("-inf"), 0.0
    if len(pris) >= 2:
        sem = (np.array([x["t"] for x in pris]) // (7 * JOUR)).astype(int)
        _, inv = np.unique(sem, return_inverse=True)
        so, nb = np.bincount(inv, R), np.bincount(inv)
        t = np.random.default_rng(1).integers(0, len(nb), (b.TIRAGES_MARGE, len(nb)))
        moy = so[t].sum(1) / nb[t].sum(1)
        bas = float(np.percentile(moy, 5))
        res["bas_corrige"] = float(np.percentile(moy, 100 * 0.05 / NB_PISTES))
        res["z"] = float(moy.mean() / moy.std()) if moy.std() else 0.0
        rang = float((b.hasard(moteur, p, pris, toks) < m["R"]).mean())
    res["conditions"] = [
        (f"Au moins {b.MIN_TRADES} trades (mesure : {m['n']})", m["n"] >= b.MIN_TRADES),
        (f"Profit factor >= {b.MIN_PF} (mesure : {m['pf']:.2f})", m["pf"] >= b.MIN_PF),
        (f"Perte max <= {b.MAX_BAISSE:.0%} (mesure : {baisse:.1%})", baisse <= b.MAX_BAISSE),
        (f"Bas de la marge a 90 % > 0 (mesure : {bas:+.3f} R)", bas > 0),
        (f"Bat le hasard dans 95% des tirages (mesure : {rang:.0%})", rang >= b.NIVEAU_HASARD),
        (f"Au moins 4 variantes voisines sur 6 positives (mesure : {bons})", bons >= b.MIN_VOISINS)]
    f2 = b.mesures(pris, 0.0025)[0]
    res["fragile"] = f2["R"] <= 0
    res["lignes"] = [b.ligne(m), f"Capital : {v[-1] - 1:+.0%} au total", "Frais 0.25 % : " + b.ligne(f2),
                     "Par annee : " + ", ".join(
                         f"{a} {b.mesures([t for t in pris if pd.Timestamp(t['t'], unit='s').year == a], b.F0)[0]['R']:+.2f} R"
                         for a in range(2020, 2026)),
                     "Voisines : " + ", ".join(f"{c} {x['R']:+.2f} R" for c, x in res_v)]
    return res


# ------------------------------------------------------------- rapport
def verdict(r):
    if not r["conditions"][0][1]:
        return "NON CONCLUANT"
    if not all(c for _, c in r["conditions"]):
        return "REJETEE"
    if r["fragile"]:
        return "PASSE, MAIS FRAGILE (perd a 0.25 % de frais)"
    if r["bas_corrige"] <= 0:
        return "PASSE, A CONFIRMER (peut encore etre un coup de chance)"
    return "PASSE, SOLIDE (meme en comptant toutes les pistes essayees)"


def lancer(info=None, progres=print):
    info = info or b.charger(progres)
    if len(info["echecs"]) > 0.02 * info["paires"]:
        raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance le test.")
    tout = info["tokens"]
    for x in tout:                                # famille T : groupe 1 uniquement
        x.x["eligible"] = (np.arange(len(x.t)) >= s.AGE_MIN) & (x.groupe == 1) \
            & (x.sigma >= s.SIGMA_MIN) & (x.sigma <= s.SIGMA_MAX)
    pan = Panneau(tout)
    btc = pan.toks[0]
    toks = [x for x in pan.toks]
    res = []
    for i, nom in enumerate(PISTES):
        progres(0.8 + 0.2 * i / len(PISTES), f"Piste {nom} ({i + 1} sur {len(PISTES)})")
        res.append(tester_allocation(nom, pan) if nom[0] == "A"
                   else tester_trades(nom, toks, btc, btc.t))
        res[-1]["verdict"] = verdict(res[-1])
    bons = [r for r in res if r["verdict"].startswith("PASSE")]
    choix = max(bons, key=lambda r: r["z"])["nom"] if bons else None
    nb = sum(len(v[2]) + 1 for v in PISTES.values())
    L = [f"PISTES - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "Periode : 2020-05-01 a 2025-12-19 (12 derniers mois non utilises)",
         f"Variantes de cette campagne : {nb} | total avec H2 et H3 : {nb + 14}",
         f"Candidate pour le test final (une seule) : {choix or 'AUCUNE'}"]
    for r in res:
        L += ["", "=" * 40, f"{r['nom']} - {r['titre']}", f"VERDICT : {r['verdict']}",
              f"Parametres : {r['p']}"] + r["lignes"]
        L += [f"  [{'OK' if c else 'NON'}] {t}" for t, c in r["conditions"]]
    return {"texte": "\n".join(L), "res": res, "choix": choix}
