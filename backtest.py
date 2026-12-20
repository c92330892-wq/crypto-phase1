"""
PHASE 2 - TEST DE H2 ET H3. Aucun ordre, aucune cle.
Les 12 derniers mois ne sont ni telecharges ni regardes.
"""
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import donnees as d
import strategie as s

VERSION = "phase2-v1-streamlit"     # memes regles que phase2-v1
DEBUT = pd.Timestamp("2020-01-01", tz="UTC").timestamp()
COUPURE = pd.Timestamp("2025-12-20", tz="UTC").timestamp()   # apres : test final
PAS = 4 * 3600
CACHE = os.path.join(tempfile.gettempdir(), "bougies_4h_phase2.pkl")

# Couts par ordre, hors frais : demi-spread + glissement ; puis surcout d'un stop
COUT = {2: 0.0015, 3: 0.0040}
COUT_STOP = {2: 0.0020, 3: 0.0050}
FRAIS = {"0.10 % (hypothese client)": 0.0010, "0.25 % (Bitvavo)": 0.0025,
         "0.80 % (Kraken)": 0.0080}
F0 = 0.0010

# CONDITIONS DE REJET, ecrites avant le test
MIN_TRADES, MIN_PF, MAX_BAISSE = 100, 1.3, 0.20
NIVEAU_HASARD, MIN_VOISINS = 0.95, 4
TIRAGES_HASARD, TIRAGES_MARGE = 200, 5000

FIAT = {"EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UAH", "NGN", "BIDR", "IDRT", "BVND",
        "ZAR", "PLN", "RON", "ARS", "JPY", "MXN", "CZK", "COP", "AEUR", "XUSD", "USDSB",
        "USDS", "SUSD", "PAX", "USTC", "BFUSD", "U", "KGST"}


# ------------------------------------------------------------------ donnees
def lister_paires():
    r = d.telecharger(d.BINANCE, "/api/v3/exchangeInfo", {"showPermissionSets": "false"})
    api = {x["symbol"]: x["status"] for x in r["symbols"] if x["quoteAsset"] == "USDT"}
    archive = {p for p in d.paires_archive() if p.endswith("USDT")}
    garder = []
    for p in sorted(set(api) | archive):
        b = p[:-4]
        levier = b.endswith(("UP", "DOWN", "BULL", "BEAR")) and b not in ("JUP", "SYRUP")
        if b and not levier and b not in d.SIGLES_STABLES | d.SIGLES_INDEXES | FIAT:
            garder.append(p)
    return garder, api


def telecharger_paire(p, dans_api):
    """API d'abord, archive mensuelle en secours."""
    if dans_api:
        lignes, t = [], int(DEBUT * 1000)
        while True:
            b = d.telecharger(d.BINANCE, "/api/v3/klines", {
                "symbol": p, "interval": "4h", "startTime": t,
                "endTime": int(COUPURE * 1000) - 1, "limit": 1000}, essais=5)
            lignes += [(x[0] / 1000, x[1], x[2], x[3], x[4], x[7]) for x in b]
            if len(b) < 1000:
                break
            t = b[-1][0] + 1
        df = pd.DataFrame(lignes, columns=["t", "o", "h", "l", "c", "vq"]).astype(float)
        if len(df):
            return df
    _, f = d._lister_archive(f"data/spot/monthly/klines/{p}/4h/")
    mois = sorted(x[-11:-4] for x in f if x.endswith(".zip"))
    limite = pd.Timestamp(COUPURE, unit="s").strftime("%Y-%m")
    morceaux = [d.lire_archive(p, "4h", m) for m in mois if "2020-01" <= m <= limite]
    return pd.concat(morceaux) if morceaux else pd.DataFrame()


def nettoyer(df):
    """Coupe l'historique en troncons : un sigle peut etre reutilise par un autre
    token (LUNA en 2022) et une conversion peut multiplier le prix."""
    if df.empty:
        return []
    df = df[(df["t"] >= DEBUT) & (df["t"] + PAS <= COUPURE)]
    df = df.drop_duplicates("t").sort_values("t")
    df = df[(df[["o", "h", "l", "c"]] > 0).all(axis=1)].reset_index(drop=True)
    if df.empty:
        return []
    trou = df["t"].diff()
    saut = np.log(df["o"] / df["c"].shift(1)).abs()
    coupe = (trou > 3 * 86400) | ((trou > PAS) & (saut > np.log(3)))
    return [g.reset_index(drop=True) for _, g in df.groupby(coupe.cumsum())
            if len(g) > s.AGE_MIN]


def charger_tokens(p, dans_api):
    """Telecharge, calcule les indicateurs et jette le reste : l'hebergement
    gratuit a peu de memoire."""
    return [Token(p, g) for g in nettoyer(telecharger_paire(p, dans_api))]


def charger(progres=print, garder=None):
    if os.path.exists(CACHE):
        progres("Donnees deja telechargees : reutilisation.")
        return pd.read_pickle(CACHE)
    paires, api = lister_paires()
    if garder is not None:
        paires = [p for p in paires if garder(p)]
    brut, echecs = {}, []
    with ThreadPoolExecutor(8) as ex:
        fut = {ex.submit(charger_tokens, p, p in api): p for p in paires}
        for n, f in enumerate(as_completed(fut), 1):
            try:
                brut[fut[f]] = f.result()
            except Exception as e:
                echecs.append(f"{fut[f]} ({e})"[:80])
            if n % 50 == 0 or n == len(fut):
                progres(f"Telechargement : {n}/{len(fut)} paires")
    actifs = {p for p, e in api.items() if e == "TRADING"}
    r = {"tokens": [x for p in sorted(brut) for x in brut[p]], "echecs": echecs,
         "paires": len(paires), "disparues": len([p for p in paires if p not in actifs]),
         "disparues_lues": len([p for p in brut if p not in actifs and brut[p]])}
    if len(echecs) <= 0.02 * len(paires):
        pd.to_pickle(r, CACHE)
    return r


class Token:
    def __init__(self, paire, df):
        self.paire = paire
        self.t, self.o, self.h, self.l, self.c = (df[k].to_numpy() for k in "tohlc")
        self.x = s.indicateurs(df)
        for col in ("r24", "sigma", "vol24", "median"):      # moitie moins de memoire
            self.x[col] = self.x[col].astype("float32")
        self.sigma = self.x["sigma"].to_numpy(dtype=float)
        self.groupe = self.x["groupe"].to_numpy()
        self.median = self.x["median"].to_numpy()


# ------------------------------------------------------------------ trades
def faire_trade(nom, p, k, tok, i):
    """Signal a la cloture de i, entree a l'ouverture de i + 1."""
    a = i + 1
    z = a + duree_max(nom, p)
    v = [(a + j, *reste) for j, *reste in s.sortie(
        nom, p, *(y[a:z].tolist() for y in (tok.o, tok.h, tok.l, tok.c)), 0, tok.sigma[i])]
    return {"k": k, "i": i + 1, "t": tok.t[i + 1], "fin": tok.t[v[-1][0]], "ventes": v,
            "groupe": int(tok.groupe[i]), "stop": p["m"] * tok.sigma[i],
            "entree": tok.o[i + 1], "liquidite": tok.median[i]}


def resultat(tr, frais):
    """Gain net en % et en R (1 R = perte prevue, couts compris)."""
    g = tr["groupe"]
    c = frais + COUT[g]
    recu = sum(part * prix * (1 - c - (COUT_STOP[g] if typ in ("stop", "fin") else 0))
               for _, part, prix, typ in tr["ventes"])
    net = recu / (tr["entree"] * (1 + c)) - 1
    prevu = tr["stop"] + 2 * c + COUT_STOP[g]
    return net, net / prevu, prevu


def duree_max(nom, p):
    return int((p["jours"] if nom == "H2" else s.H3_JOURS) * s.PAR_JOUR)


def possibles(nom, p, tok):
    """Indices assez loin de la coupure pour que le trade se termine avant."""
    n = duree_max(nom, p)
    i = np.arange(len(tok.t))
    return (i + 1 < len(tok.t)) & (tok.t + (n + 1) * PAS < COUPURE)


def candidats(nom, p, toks):
    sortie = []
    for k, tok in enumerate(toks):
        for i in np.flatnonzero(s.signaux(nom, tok.x, p) & possibles(nom, p, tok)):
            sortie.append(faire_trade(nom, p, k, tok, int(i)))
    return sorted(sortie, key=lambda x: (x["t"], -x["liquidite"]))


def portefeuille(nom, cands, toks):
    """Risque cumule 2 % max, un seul trade par token. Priorite au plus liquide."""
    places = round(s.RISQUE_TOTAL / s.RISQUE[nom])
    ouverts, pris = [], []
    for tr in cands:
        ouverts = [x for x in ouverts if x["fin"] >= tr["t"]]
        paire = toks[tr["k"]].paire
        if len(ouverts) < places and all(toks[x["k"]].paire != paire for x in ouverts):
            ouverts.append(tr)
            pris.append(tr)
    return pris


def capital(nom, trades, toks, frais, grille):
    """Valeur du capital a chaque cloture de 4 h, positions ouvertes comprises."""
    valeur, encaisse = 1.0, 1.0
    courbe = np.empty(len(grille))
    n, ouverts = 0, []
    for a, t in enumerate(grille):
        while n < len(trades) and trades[n]["t"] <= t:
            tr = trades[n]
            n += 1
            _, _, prevu = resultat(tr, frais)
            engage = sum(x[1] for x in ouverts)
            mise = min(s.RISQUE[nom] / prevu * valeur, max(0.0, valeur - engage))  # sans levier
            ouverts.append((tr, mise))
        latent, restants = 0.0, []
        for tr, mise in ouverts:
            if tr["fin"] <= t:
                encaisse += mise * resultat(tr, frais)[0]
                continue
            tok = toks[tr["k"]]
            j = int(np.searchsorted(tok.t, t, side="right")) - 1
            c = frais + COUT[tr["groupe"]]
            recu, reste = 0.0, 1.0
            for jj, part, prix, _ in tr["ventes"]:
                if jj <= j:
                    recu += part * prix
                    reste -= part
            latent += mise * ((recu + reste * tok.c[j]) * (1 - c) / (tr["entree"] * (1 + c)) - 1)
            restants.append((tr, mise))
        ouverts = restants
        valeur = encaisse + latent
        courbe[a] = valeur
    return courbe


# ------------------------------------------------------------------ mesures
def baisse_max(v):
    return float((1 - v / np.maximum.accumulate(np.maximum(v, v[0]))).max())


def marge_basse(trades, R, graine=1):
    """Bas de la marge d'incertitude a 90 %. On retire des SEMAINES entieres :
    des trades d'une meme secousse ne sont pas des preuves independantes."""
    sem = (np.array([x["t"] for x in trades]) // (7 * 86400)).astype(int)
    _, inv = np.unique(sem, return_inverse=True)
    somme, nb = np.bincount(inv, R), np.bincount(inv)
    tir = np.random.default_rng(graine).integers(0, len(nb), (TIRAGES_MARGE, len(nb)))
    return float(np.percentile(somme[tir].sum(1) / nb[tir].sum(1), 5))


def hasard(nom, p, trades, toks, graine=2):
    """Entrees au hasard : meme mois, meme groupe, memes sorties, memes couts."""
    cles, ks, ids = [], [], []
    for k, tok in enumerate(toks):
        i = np.flatnonzero(tok.x["eligible"].to_numpy() & possibles(nom, p, tok))
        m = pd.to_datetime(tok.t[i], unit="s")
        cles.append((m.year * 12 + m.month).to_numpy() * 10 + tok.groupe[i])
        ks.append(np.full(len(i), k))
        ids.append(i)
    cles, ks, ids = map(np.concatenate, (cles, ks, ids))
    ordre = np.argsort(cles, kind="stable")
    cles, ks, ids = cles[ordre], ks[ordre], ids[ordre]
    m = pd.to_datetime([x["t"] - PAS for x in trades], unit="s")
    voulu = (m.year * 12 + m.month).to_numpy() * 10 + np.array([x["groupe"] for x in trades])
    a, b = np.searchsorted(cles, voulu), np.searchsorted(cles, voulu, side="right")
    rng = np.random.default_rng(graine)
    moy = []
    for _ in range(TIRAGES_HASARD):
        z = a + (rng.random(len(a)) * (b - a)).astype(int)
        moy.append(np.mean([resultat(faire_trade(nom, p, int(ks[q]), toks[ks[q]], int(ids[q])),
                                     F0)[1] for q in z]))
    return np.array(moy)


def mesures(trades, frais):
    if not trades:
        return {"n": 0, "net": 0.0, "R": 0.0, "pf": 0.0, "gagnants": 0.0}, np.array([])
    x = np.array([resultat(t, frais)[:2] for t in trades])
    R = x[:, 1]
    perte = -R[R < 0].sum()
    return {"n": len(R), "net": x[:, 0].mean(), "R": R.mean(),
            "pf": R[R > 0].sum() / perte if perte else float("inf"),
            "gagnants": (R > 0).mean()}, R


def tester(nom, toks, grille, progres=print):
    p = s.BASE[nom]
    tous = candidats(nom, p, toks)
    pris = portefeuille(nom, tous, toks)
    m, R = mesures(pris, F0)
    res = {"nom": nom, "p": p, "signaux": mesures(tous, F0)[0], "m": m, "trades": pris,
           "courbe": capital(nom, pris, toks, F0, grille)}
    res["baisse"] = baisse_max(res["courbe"])
    res["frais"] = {n: mesures(pris, f)[0] for n, f in FRAIS.items()}
    progres(f"{nom} : variantes voisines")
    res["voisins"] = []
    for ch in s.VOISINS[nom]:
        q = {**p, **ch}
        res["voisins"].append((ch, mesures(portefeuille(nom, candidats(nom, q, toks), toks), F0)[0]))
    if len(pris) >= 2:
        progres(f"{nom} : comparaison au hasard")
        res["bas"] = marge_basse(pris, R)
        h = hasard(nom, p, pris, toks)
        res["hasard"], res["rang"] = float(h.mean()), float((h < m["R"]).mean())
    else:
        res["bas"], res["hasard"], res["rang"] = float("-inf"), 0.0, 0.0
    bons = sum(v["R"] > 0 for _, v in res["voisins"])
    res["conditions"] = [
        (f"Profit factor >= {MIN_PF} (mesure : {m['pf']:.2f})", m["pf"] >= MIN_PF),
        (f"Perte max <= {MAX_BAISSE:.0%} (mesure : {res['baisse']:.1%})", res["baisse"] <= MAX_BAISSE),
        (f"Bas de la marge a 90 % > 0 (mesure : {res['bas']:+.3f} R)", res["bas"] > 0),
        (f"Bat le hasard dans {NIVEAU_HASARD:.0%} des tirages (mesure : {res['rang']:.0%})",
         res["rang"] >= NIVEAU_HASARD),
        (f"Au moins {MIN_VOISINS} variantes voisines sur 6 positives (mesure : {bons})",
         bons >= MIN_VOISINS)]
    if m["n"] < MIN_TRADES:
        res["verdict"] = "NON CONCLUANT (moins de 100 trades)"
    elif not all(c for _, c in res["conditions"]):
        res["verdict"] = "REJETEE"
    elif res["frais"]["0.25 % (Bitvavo)"]["R"] <= 0:
        res["verdict"] = "PASSE, MAIS FRAGILE (perd de l'argent a 0.25 % de frais)"
    else:
        res["verdict"] = "PASSE (reste a confirmer par le test final)"
    return res


# ------------------------------------------------------------------ rapport
def ligne(m):
    return (f"{m['n']} trades | gagnants {m['gagnants']:.0%} | net moyen {m['net']:+.2%} "
            f"| {m['R']:+.3f} R | PF {m['pf']:.2f}")


def rapport(res, info, btc, annees):
    L = [f"PHASE 2 - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "Periode : 2020-01-01 a 2025-12-19 (12 derniers mois non utilises)",
         f"Paires : {info['paires']} dont {info['disparues']} disparues "
         f"({info['disparues_lues']} avec assez d'historique) | echecs : {len(info['echecs'])}",
         f"Garde BTC : {btc[-1] / btc[0] - 1:+.0%}, perte max {baisse_max(btc):.0%} | Cash : 0 %",
         "Variantes essayees : 14 (2 centrales + 12 voisines)"]
    for r in res:
        v = r["courbe"]
        L += ["", "=" * 40, f"{r['nom']} : {r['verdict']}", f"Parametres : {r['p']}",
              "Portefeuille : " + ligne(r["m"]), "Tous les signaux : " + ligne(r["signaux"]),
              f"Capital : {v[-1] - 1:+.1%} au total, {v[-1] ** (1 / annees) - 1:+.1%} par an",
              f"Hasard : {r['hasard']:+.3f} R en moyenne", "Conditions :",
              f"  [{'OK' if r['m']['n'] >= MIN_TRADES else 'NON'}] Au moins {MIN_TRADES} trades "
              f"(mesure : {r['m']['n']})"]
        L += [f"  [{'OK' if c else 'NON'}] {t}" for t, c in r["conditions"]]
        L += ["Selon les frais par ordre :"] + [f"  {n} : {ligne(m)}" for n, m in r["frais"].items()]
        L += ["Par groupe :"] + [f"  {g} : " + ligne(mesures(
            [t for t in r["trades"] if t["groupe"] == g], F0)[0]) for g in (2, 3)]
        L += ["Par annee :"]
        for a in range(2020, 2026):
            L.append(f"  {a} : " + ligne(mesures([t for t in r["trades"] if pd.Timestamp(
                t["t"], unit="s").year == a], F0)[0]))
        L += ["Variantes voisines :"] + [f"  {c} : {ligne(m)}" for c, m in r["voisins"]]
    if info["echecs"]:
        L += ["", "Echecs de telechargement : " + ", ".join(info["echecs"][:10])]
    return "\n".join(L)


def lancer(info=None, progres=print):
    info = info or charger(progres)
    if len(info["echecs"]) > 0.02 * info["paires"]:
        raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance le test. "
                           f"Exemples : {info['echecs'][:3]}")
    tout = info["tokens"]
    btc = max((x for x in tout if x.paire == "BTCUSDT"), key=lambda x: len(x.t))
    grille = btc.t
    toks = [x for x in tout if x.paire != "BTCUSDT"]
    res = []
    for nom in ("H2", "H3"):
        progres(f"Test de {nom}")
        res.append(tester(nom, toks, grille, progres))
    texte = rapport(res, info, btc.c, (grille[-1] - grille[0]) / (365.25 * 86400))
    lignes = []
    for r in res:
        for t in r["trades"]:
            net, R, _ = resultat(t, F0)
            lignes.append({"hypothese": r["nom"], "paire": toks[t["k"]].paire,
                           "entree": pd.Timestamp(t["t"], unit="s"),
                           "sortie": pd.Timestamp(t["fin"], unit="s"), "groupe": t["groupe"],
                           "prix_entree": t["entree"], "stop_pct": t["stop"],
                           "raison_sortie": t["ventes"][-1][3], "net": net, "R": R})
    return texte, pd.DataFrame(lignes), res, grille, btc.c


if __name__ == "__main__":
    t0 = time.time()
    texte, trades, res, grille, btc = lancer()
    open("resume_phase2.txt", "w").write(texte)
    trades.to_csv("trades_phase2.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = pd.to_datetime(grille, unit="s")
    fig, axes = plt.subplots(len(res), 1, figsize=(9, 7), sharex=True)
    for ax, r in zip(axes, res):
        ax.plot(x, r["courbe"] * 100, color="#1f5fa8", lw=1.4)
        ax.axhline(100, color="#888", lw=0.8)
        ax.set_title(f"{r['nom']} : {r['verdict']}", loc="left", fontsize=10)
        ax.set_ylabel("Capital (depart = 100)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("capital_phase2.png", dpi=110)
    print("\n" + texte)
    print(f"\nDuree : {(time.time() - t0) / 60:.1f} minutes")
