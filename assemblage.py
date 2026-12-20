"""
PHASES 3 ET 4 - A4 avec les 5 portes et les limites du mandat.
Ecrit le 20/12/2026, AVANT le resultat. Parametres de A4 inchanges.

  Achat  : cloture du jour au-dessus du plus haut des 20 jours precedents
  Sortie : cloture du jour sous le plus bas des 10 jours precedents
           (c'est le stop ; il remonte avec le prix)

Portes, dans l'ordre. Un seul refus = pas d'entree.
  1 Marche       : donnees BTC presentes. A4 a ete testee sans filtre de tendance,
                   je n'en ajoute donc pas apres coup.
  2 Token        : parmi les 10 plus liquides du groupe 1
  3 Signal       : plus haut de 20 jours
  4 Prix         : stop calculable et place sous le prix
  5 Portefeuille : perte prevue 0,5 %, risque cumule 2 %, pas de levier,
                   pause de 30 jours si le capital baisse de 8 %
"""
import contextlib
import os
import tempfile

import numpy as np
import pandas as pd

import backtest as b
import pistes as P

VERSION = "assemblage-v1"
PARAM = dict(P.PISTES["A4"][1])
VOISINS = P.PISTES["A4"][2]
RISQUE, RISQUE_TOTAL = 0.005, 0.02
BAISSE_PAUSE, JOURS_PAUSE = 0.08, 30

# Fenetre du test final : fixe, pour qu'un second lancement donne le meme resultat
FINAL_HISTO = pd.Timestamp("2025-06-01", tz="UTC").timestamp()
FINAL_DEBUT = b.COUPURE                                        # 2025-12-20
FINAL_FIN = pd.Timestamp("2026-12-20", tz="UTC").timestamp()


def niveaux(pan, p):
    prix = pd.DataFrame(pan.C)
    return (prix.rolling(p["haut"]).max().shift(1).to_numpy(),
            prix.rolling(p["bas"]).min().shift(1).to_numpy(),
            prix.rolling(p["bas"]).min().to_numpy())           # stop pour demain


def derouler(pan, p, frais):
    """Decision a la cloture du jour d, execution a l'ouverture suivante."""
    haut, bas, stop_demain = niveaux(pan, p)
    univers = pan.univers(p["n"])
    c = frais + b.COUT[1]
    n, m = pan.C.shape
    encaisse, pos, sommet, pause = 1.0, {}, 1.0, -1
    dernier = np.full(m, np.nan)
    E, H, T = np.ones(n), np.zeros((n, m)), np.zeros(n)
    trades, refus = [], {}

    def refuser(porte):
        refus[porte] = refus.get(porte, 0) + 1

    for d in range(n):
        O, C = pan.O[d], pan.C[d]
        dernier = np.where(np.isfinite(O), O, dernier)
        valeur = encaisse + sum(x["q"] * dernier[k] for k, x in pos.items())
        avant = valeur
        # --- sorties
        for k in list(pos):
            if not np.isfinite(C[k]) or C[k] < bas[d, k]:
                x = pos.pop(k)
                recu = x["q"] * dernier[k] * (1 - c - b.COUT_STOP[1])
                encaisse += recu
                T[d] += x["q"] * dernier[k] / avant
                trades.append({**x["info"], "sortie": pan.fin[d],
                               "net": recu / x["paye"] - 1, "gain": (recu - x["paye"]) / x["base"]})
        # --- pause
        sommet = max(sommet, valeur)
        if pause < d and valeur <= sommet * (1 - BAISSE_PAUSE):
            pause = d + JOURS_PAUSE
            sommet = valeur                                # nouveau repere apres la pause
        # --- entrees, du plus liquide au moins liquide
        with np.errstate(invalid="ignore"):
            signal = np.flatnonzero(C > haut[d])
        for k in sorted(signal, key=lambda k: -pan.V[d, k]):
            if k in pos:
                continue
            if not np.isfinite(C[0]):
                refuser("1 Marche"); continue
            if not univers[d, k]:
                refuser("2 Token"); continue
            stop = stop_demain[d, k]
            if not (np.isfinite(stop) and 0 < stop < C[k] and np.isfinite(O[k])
                    and np.isfinite(pan.vol[d, k]) and pan.vol[d, k] > 0):
                refuser("4 Prix"); continue
            if d <= pause:
                refuser("5 Portefeuille (pause)"); continue
            perte = (C[k] - stop) / C[k] + 2 * c + b.COUT_STOP[1]
            mise = min(RISQUE / perte, P.VOL_CIBLE / pan.vol[d, k] / P.MIN_LIGNES)
            ouvert = sum(x["q"] * dernier[j] / valeur * max(0.0, 1 - stop_demain[d, j] / C[j])
                         for j, x in pos.items())
            if ouvert + mise * perte > RISQUE_TOTAL + 1e-12 or mise * valeur > encaisse:
                refuser("5 Portefeuille (risque cumule)"); continue
            paye = mise * valeur
            encaisse -= paye
            pos[k] = {"q": paye / (O[k] * (1 + c)), "paye": paye, "base": valeur, "info": {
                "paire": pan.toks[k].paire, "entree": pan.fin[d], "prix": O[k], "stop": stop,
                "mise": mise, "risque": mise * perte}}
            T[d] += mise
        E[d] = encaisse + sum(x["q"] * dernier[k] for k, x in pos.items())
        for k, x in pos.items():
            H[d, k] = x["q"] * dernier[k] / E[d]
    ouverts = [{**x["info"], "stop": stop_demain[-1, k]} for k, x in pos.items()]
    return {"E": E, "H": H, "T": T, "trades": trades, "ouverts": ouverts, "refus": refus}


def rendements(sim, z):
    """Du jour z a la fin, depart a 1."""
    return sim["E"][z + 1:] / sim["E"][z:-1] - 1


def pf_trades(t):
    g = np.array([x["gain"] for x in t]) if t else np.zeros(1)
    return P.pf(g)


def resumer_trades(t):
    if not t:
        return "aucun trade termine"
    net = np.array([x["net"] for x in t])
    duree = np.array([(x["sortie"] - x["entree"]) / P.JOUR for x in t])
    return (f"{len(t)} trades | gagnants {(net > 0).mean():.0%} | gain moyen des gagnants "
            f"{net[net > 0].mean() if (net > 0).any() else 0:+.1%} | perte moyenne "
            f"{net[net <= 0].mean() if (net <= 0).any() else 0:+.1%} | PF {pf_trades(t):.2f}\n"
            f"Duree mediane {np.median(duree):.0f} jours | trades a +15 % ou plus : "
            f"{(net >= .15).sum()} | meilleur {net.max():+.0%} | pire {net.min():+.0%}")


def courbe(pan, z, r):
    return {"courbe": np.cumprod(1 + r), "dates": pan.fin[z + 1:]}


def controler(info=None, progres=print):
    """PHASE 3 : l'assemblage tient-il encore sur 2020-2025 ?"""
    info = info or b.charger(progres)
    if len(info["echecs"]) > 0.02 * info["paires"]:
        raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance.")
    progres(0.85, "Assemblage des 5 portes")
    pan = P.Panneau(info["tokens"])
    z = int(np.searchsorted(pan.fin, P.EVAL))
    sim = derouler(pan, PARAM, b.F0)
    r = rendements(sim, z)
    t = [x for x in sim["trades"] if x["entree"] >= P.EVAL]
    sem = P.hebdo(r)
    bas = float(np.percentile(P.bas_hebdo(sem), 5))
    btc = pan.O[z + 1:, 0] / pan.O[z:-1, 0] - 1
    progres(0.90, "Comparaison au hasard")
    R = np.nan_to_num(pan.O[1:] / pan.O[:-1] - 1)
    cout = b.F0 + b.COUT[1]

    def decale(q):
        h, e = np.roll(sim["H"][:-1], q, axis=0), np.roll(sim["T"][:-1], q)
        return P.ratio(((h * R).sum(1) - e * cout)[z:])
    tirs = np.random.default_rng(2).integers(30, len(R) - 30, b.TIRAGES_HASARD)
    rang = float((np.array([decale(int(q)) for q in tirs]) < decale(0)).mean())
    progres(0.95, "Variantes voisines")
    vois = []
    for ch in VOISINS:
        x = rendements(derouler(pan, {**PARAM, **ch}, b.F0), z)
        vois.append((ch, float(np.prod(1 + x) - 1)))
    bons = sum(x > 0 for _, x in vois)
    v = np.cumprod(1 + r)
    baisse = b.baisse_max(np.r_[1.0, v])
    mi = len(r) // 2
    moities = [float(np.prod(1 + x) - 1) for x in (r[:mi], r[mi:])]
    cond = [
        (f"Au moins {P.MIN_SEMAINES} semaines (mesure : {len(sem)})", len(sem) >= P.MIN_SEMAINES),
        (f"Profit factor hebdo >= {b.MIN_PF} (mesure : {P.pf(sem):.2f})", P.pf(sem) >= b.MIN_PF),
        (f"Perte max <= {b.MAX_BAISSE:.0%} (mesure : {baisse:.1%})", baisse <= b.MAX_BAISSE),
        (f"Bas de la marge a 90 % > 0 (mesure : {bas:+.3%} par semaine)", bas > 0),
        (f"Bat le hasard dans 95% des tirages (mesure : {rang:.0%})", rang >= b.NIVEAU_HASARD),
        (f"Au moins 4 variantes voisines sur 6 positives (mesure : {bons})", bons >= b.MIN_VOISINS),
        (f"Meilleur gain par unite de risque que BTC garde (mesure : {P.ratio(r):.2f} contre "
         f"{P.ratio(btc):.2f})", P.ratio(r) > P.ratio(btc)),
        (f"Positive sur les deux moities (mesure : {moities[0]:+.0%} / {moities[1]:+.0%})",
         min(moities) > 0)]
    # memes 8 conditions que le test des pistes ; les trades sont donnes pour information
    go = all(x for _, x in cond)
    ans = len(r) / 365
    f2, f3 = (np.prod(1 + rendements(derouler(pan, PARAM, f), z)) - 1 for f in (0.0025, 0.0080))
    an = pd.to_datetime(pan.fin[z:-1], unit="s").year
    L = [f"PHASE 3 - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "A4 avec 5 portes. Periode : 2020-05-01 a 2025-12-19",
         f"VERDICT : {'GO, le test final peut etre ouvert' if go else 'NO-GO, le test final reste ferme'}",
         f"Parametres : {PARAM}", resumer_trades(t),
         f"Capital : {v[-1] - 1:+.0%} au total, {v[-1] ** (1 / ans) - 1:+.1%} par an",
         f"Investi en moyenne : {sim['H'][z:].sum(1).mean():.0%} du capital",
         f"Frais 0.25 % : {f2:+.0%} | frais 0.80 % : {f3:+.0%}",
         "Par annee : " + ", ".join(f"{a} {np.prod(1 + r[an == a]) - 1:+.0%}" for a in sorted(set(an))),
         "Voisines : " + ", ".join(f"{c} {x:+.0%}" for c, x in vois),
         "Refus par porte : " + ", ".join(f"{k} {x}" for k, x in sorted(sim["refus"].items())),
         f"Critere d'origine du mandat (100 trades, PF >= 1.3) : {len(t)} trades, PF {pf_trades(t):.2f}",
         "Conditions :"] + [f"  [{'OK' if x else 'NON'}] {k}" for k, x in cond]
    rng = np.random.default_rng(3)                  # ce qu'une annee peut donner
    a = rng.integers(0, len(sem), (b.TIRAGES_MARGE, 13))
    idx = (a[:, :, None] + np.arange(4)).reshape(b.TIRAGES_MARGE, 52) % len(sem)
    an52 = np.prod(1 + sem[idx], axis=1) - 1
    return {"texte": "\n".join(L), "go": go, "conditions": cond, "trades": pd.DataFrame(t),
            "plancher": float(np.percentile(an52, 5)), **courbe(pan, z, r)}


@contextlib.contextmanager
def periode(debut, fin, cache):
    """Change temporairement la periode lue par le moteur."""
    garde = b.DEBUT, b.COUPURE, b.CACHE
    b.DEBUT, b.COUPURE, b.CACHE = debut, fin, cache
    try:
        yield
    finally:
        b.DEBUT, b.COUPURE, b.CACHE = garde


def test_final(phase3, info=None, progres=print, demande_client=False):
    """PHASE 4 : les 12 mois reserves. Regles figees, une seule utilisation."""
    if not phase3 or not (phase3["go"] or demande_client):
        raise RuntimeError("La phase 3 n'est pas validee : test final refuse.")
    if info is None:
        with periode(FINAL_HISTO, FINAL_FIN, os.path.join(
                tempfile.gettempdir(), "bougies_4h_final.pkl")):
            info = b.charger(progres)
    if len(info["echecs"]) > 0.02 * info["paires"]:
        raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance.")
    progres(0.9, "Test final")
    pan = P.Panneau(info["tokens"])
    z = int(np.searchsorted(pan.fin, FINAL_DEBUT))
    sim = derouler(pan, PARAM, b.F0)
    r = rendements(sim, z)
    t = [x for x in sim["trades"] if x["entree"] >= FINAL_DEBUT]
    v = np.cumprod(1 + r)
    net, baisse, pfh = float(v[-1] - 1), b.baisse_max(np.r_[1.0, v]), P.pf(P.hebdo(r))
    btc = pan.O[z:, 0]
    investi = float(sim["H"][z:].sum(1).mean())
    echec = baisse > b.MAX_BAISSE or net < phase3["plancher"]
    reussi = not echec and net > 0 and pfh >= b.MIN_PF
    verdict = "ECHEC" if echec else "REUSSI" if reussi else "NON CONCLUANT"
    cond = [(f"Perte max <= 20% (mesure : {baisse:.1%})", baisse <= b.MAX_BAISSE),
            (f"Pas pire que le plancher prevu sur un an, {phase3['plancher']:+.1%} "
             f"(mesure : {net:+.1%})", net >= phase3["plancher"]),
            (f"Gain net positif (mesure : {net:+.1%})", net > 0),
            (f"Profit factor hebdo >= 1.3 (mesure : {pfh:.2f})", pfh >= b.MIN_PF)]
    f2, f3 = (np.prod(1 + rendements(derouler(pan, PARAM, f), z)) - 1 for f in (0.0025, 0.0080))
    mois = pd.Series(r, index=pd.to_datetime(pan.fin[z + 1:] - 1, unit="s")).groupby(
        lambda t: t.strftime("%Y-%m")).apply(lambda x: np.prod(1 + x) - 1)
    net_trades = sorted(t, key=lambda x: x["entree"])
    L = [f"PHASE 4 - TEST FINAL - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         f"Periode : 2025-12-20 a 2026-12-19 | {len(r)} jours",
         f"VERDICT : {verdict}", f"Parametres : {PARAM} (inchanges)", resumer_trades(t),
         f"Positions encore ouvertes a la fin : {len(sim['ouverts'])}",
         f"Capital : {net:+.1%} | investi en moyenne : {investi:.0%}",
         f"Frais 0.25 % : {f2:+.1%} | frais 0.80 % : {f3:+.1%}",
         f"BTC garde : {btc[-1] / btc[0] - 1:+.0%}, perte max {b.baisse_max(btc):.0%} | Cash : 0 %",
         "Conditions :"] + [f"  [{'OK' if x else 'NON'}] {k}" for k, x in cond]
    if not phase3["go"]:
        L.insert(1, "OUVERT A LA DEMANDE DU CLIENT : A4 avait echoue en phase 3 (hasard 86 %). "
                    "Resultat informatif, A4 reste NON VALIDEE.")
    L += ["Par mois : " + ", ".join(f"{k} {x:+.1%}" for k, x in mois.items()),
          "Trades (token, entree, sortie, net) :"]
    L += [f"  {x['paire'][:-4]} {pd.Timestamp(x['entree'], unit='s'):%d/%m/%y} "
          f"{pd.Timestamp(x['sortie'], unit='s'):%d/%m/%y} {x['net']:+.1%}" for x in net_trades]
    return {"texte": "\n".join(L), "verdict": verdict, "conditions": cond,
            "trades": pd.DataFrame(t), **courbe(pan, z, r)}


def douze_mois(progres=print):
    """Phase 3 relancee pour retrouver le plancher, puis 12 derniers mois. Regles inchangees."""
    def moitie(debut):
        def f(*a):
            if len(a) == 2:
                progres(debut + 0.5 * a[0], a[1])
            else:
                m = a[0].split(" ")[2].split("/") if "/" in a[0] else (0, 1)
                progres(debut + 0.4 * int(m[0]) / int(m[1]), a[0])
        return f
    p3 = controler(progres=moitie(0.0))
    return test_final(p3, progres=moitie(0.5), demande_client=True)
