"""
V1, V2, V3 : reperer ce qui PREPARE une hausse. Ecrit le 20/12/2026, avant tout resultat.

Donnees des contrats a effet de levier (lecture seule ; les achats restent en spot) :
  positions ouvertes : nombre de contrats en cours, relevé en fin de journee UTC
  prime              : ecart entre le prix du contrat et le prix spot.
                       Negative = les vendeurs a decouvert dominent.
Source : archive publique Binance, publiee le lendemain matin. Les donnees d'un jour
ne sont donc utilisees qu'a partir de 12 h UTC le lendemain, au test comme en direct.

V1 vendeurs pieges  : prime negative + positions en hausse + cassure du plus haut
V2 ressort comprime : fourchette de prix tres etroite + positions en hausse + cassure
V3 apres la purge   : forte chute + positions liquidees + reprise (jamais pendant la chute)
"""
import contextlib
import io
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import backtest as b
import donnees as d
import strategie as s

VERSION = "carburant-v1"
HISTO = pd.Timestamp("2021-06-01", tz="UTC").timestamp()
EVAL = pd.Timestamp("2022-01-01", tz="UTC").timestamp()
JOUR, PAS = 86400, b.PAS
J0 = int(HISTO // JOUR)
DELAI = 12 * 3600

# Profil de risque valide par le client le 20/12/2026 (petits tokens = "pepites")
RISQUE, RISQUE_TOTAL = 0.01, 0.10
BAISSE_PAUSE, JOURS_PAUSE, MAX_BAISSE = 0.20, 30, 0.35

# 3 parametres par piste. Distances de stop et fenetres : fixes.
PISTES = {
    "V1": ("Vendeurs pieges", {"prime": 0.0005, "oi": 0.10, "n": 18},
           [{"prime": 0.0003}, {"prime": 0.0010}, {"oi": 0.0}, {"oi": 0.20}, {"n": 12}, {"n": 30}]),
    "V2": ("Ressort comprime", {"q": 0.25, "oi": 0.10, "vol": 1.5},
           [{"q": 0.15}, {"q": 0.40}, {"oi": 0.0}, {"oi": 0.20}, {"vol": 1.0}, {"vol": 2.5}]),
    "V3": ("Apres la purge", {"k": 2.5, "oi": 0.15, "n": 6},
           [{"k": 2.0}, {"k": 3.0}, {"oi": 0.10}, {"oi": 0.25}, {"n": 4}, {"n": 12}]),
}
NB_PISTES = 8 + len(PISTES)                     # toutes les pistes essayees depuis le debut
RECUL_OI = {"V1": 3, "V2": 7, "V3": 3}          # jours de comparaison des positions
CREUX = {"V1": 18, "V2": 60, "V3": 18}          # le stop est sous le plus bas de n bougies
DIST_MIN, DIST_MAX = 0.05, 0.25
PARTIEL, PART = 0.15, 1 / 3                     # un tiers vendu a +15 %, le reste court
SUIVEUR, PATIENCE, DUREE = 12, 12, 60           # bougies de 4 h : 2 j, 2 j, 10 j
CRASH_BTC = 2.0
NOMS_SORTIE = {"stop": "niveau casse", "temps": "pas de depart", "carburant": "carburant epuise",
               "marche": "BTC decroche", "duree": "10 jours", "fin": "token retire"}


# ---------------------------------------------------------------- donnees
def _lignes_zip(chemin):
    octets = d.telecharger(d.ARCHIVE_FICHIERS, "/" + chemin, binaire=True, pause=0.012)
    with zipfile.ZipFile(io.BytesIO(octets)) as z:
        return [x.split(",") for x in z.read(z.namelist()[0]).decode().splitlines() if x]


def contrats():
    """{paire spot : contrat}. Certains contrats portent sur 1000 ou 1 000 000 de tokens."""
    base = "data/futures/um/monthly/premiumIndexKlines/"
    tous = {x[len(base):].strip("/") for x in d._lister_archive(base)[0]}
    sortie = {}
    for c in tous:
        if c.endswith("USDT"):
            sortie[c] = c
    for c in tous:
        for pre in ("1000000", "1000", "1M"):
            if c.endswith("USDT") and c.startswith(pre):
                sortie.setdefault(c[len(pre):], c)
                break
    return sortie


def lire_prime(contrat):
    """Prime moyenne de chaque jour UTC complet, jusqu'a la coupure."""
    _, f = d._lister_archive(f"data/futures/um/monthly/premiumIndexKlines/{contrat}/4h/")
    fin = pd.Timestamp(b.COUPURE - 1, unit="s").strftime("%Y-%m")
    nj = int(b.COUPURE // JOUR) - J0
    somme, nb = np.zeros(nj), np.zeros(nj)
    for x in f:
        if not x.endswith(".zip") or not "2021-12" <= x[-11:-4] <= fin:
            continue
        for l in _lignes_zip(x):
            if l[0].isdigit():
                t = int(l[0]) / (1e6 if len(l[0]) > 14 else 1e3)
                j = int(t // JOUR) - J0
                if 0 <= j < nj:
                    somme[j] += float(l[4])
                    nb[j] += 1
    return np.where(nb == 6, somme / np.maximum(nb, 1), np.nan).astype("float32")


def lire_oi(contrat, j):
    """Positions ouvertes a la fin du jour j (en tokens, donc sans effet de prix)."""
    jour = pd.Timestamp((j + J0) * JOUR, unit="s").strftime("%Y-%m-%d")
    try:
        L = _lignes_zip(f"data/futures/um/daily/metrics/{contrat}/{contrat}-metrics-{jour}.zip")
    except d.ErreurSource as e:
        if "404" in str(e) or "403" in str(e):
            return np.nan
        raise
    k = L[0].index("sum_open_interest") if "sum_open_interest" in L[0] else 2
    v = [x for x in L if x[0] != "create_time"]
    x = float(v[-1][k]) if v and v[-1][k] else 0.0
    return x if x > 0 else np.nan


class Positions:
    """Positions ouvertes, telechargees seulement pour les jours utiles."""

    def __init__(self, valeurs=None, lire=lire_oi):
        self.v, self.lire = valeurs or {}, lire

    def charger(self, besoins, progres):
        manque = sorted(set(besoins) - set(self.v))
        echecs = 0
        with ThreadPoolExecutor(16) as ex:
            fut = {ex.submit(self.lire, *x): x for x in manque}
            for n, f in enumerate(as_completed(fut), 1):
                try:
                    self.v[fut[f]] = f.result()
                except Exception:
                    echecs += 1
                if n % 200 == 0 or n == len(fut):
                    progres(0.55 + 0.2 * n / len(fut), f"Positions ouvertes : {n} sur {len(fut)}")
        if manque and echecs > 0.02 * len(manque):
            raise RuntimeError(f"ARRET : {echecs} fichiers de positions non telecharges. Relance.")

    def variation(self, contrat, j, recul):
        a, z = self.v.get((contrat, j - recul), np.nan), self.v.get((contrat, j), np.nan)
        return z / a - 1


@contextlib.contextmanager
def periode():
    garde = b.DEBUT, b.CACHE
    b.DEBUT, b.CACHE = HISTO, os.path.join(tempfile.gettempdir(), "bougies_4h_carburant.pkl")
    try:
        yield
    finally:
        b.DEBUT, b.CACHE = garde


def en_direct():
    """Les fichiers d'hier (ou d'avant-hier avant midi) sont-ils bien publies ?"""
    sortie = []
    for nom, modele in (("Positions", "data/futures/um/daily/metrics/{0}/{0}-metrics-{1}.zip"),
                        ("Prime", "data/futures/um/daily/premiumIndexKlines/{0}/4h/{0}-4h-{1}.zip")):
        ok = 0
        ref = pd.Timestamp.now("UTC") - pd.Timedelta(hours=36)     # derniere journee exploitable
        for c in ("SOLUSDT", "PEOPLEUSDT", "1000PEPEUSDT"):
            try:
                ok += len(_lignes_zip(modele.format(c, ref.strftime("%Y-%m-%d")))) >= 6
            except d.ErreurSource:
                pass
        sortie.append((f"{nom} du {ref:%d/%m} lisibles en direct (mesure : {ok} sur 3)", ok == 3))
    return sortie


def charger(progres):
    progres(0.01, "Liste des contrats")
    noms = contrats()
    direct = en_direct()

    def suite(*a):
        n = [int(x) for x in a[0].split(" ")[2].split("/")] if "/" in a[0] else (0, 1)
        progres(0.02 + 0.28 * n[0] / n[1], a[0])
    with periode():
        info = b.charger(suite, lambda p: p == "BTCUSDT" or p in noms)
    if len(info["echecs"]) > 0.02 * info["paires"]:
        raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance.")
    utiles = sorted({x.paire for x in info["tokens"] if x.x["eligible"].any()})
    cache = os.path.join(tempfile.gettempdir(), "prime_carburant.pkl")
    primes = pd.read_pickle(cache) if os.path.exists(cache) else {}
    reste, echecs = [p for p in utiles if p not in primes], 0
    with ThreadPoolExecutor(12) as ex:
        fut = {ex.submit(lire_prime, noms[p]): p for p in reste}
        for n, f in enumerate(as_completed(fut), 1):
            try:
                primes[fut[f]] = f.result()
            except Exception:
                echecs += 1
            if n % 5 == 0 or n == len(fut):
                progres(0.30 + 0.25 * n / len(fut), f"Prime des contrats : {n} sur {len(fut)}")
    if echecs > 0.02 * max(len(utiles), 1):
        raise RuntimeError(f"ARRET : {echecs} contrats non telecharges. Relance.")
    pd.to_pickle(primes, cache)
    c_oi = os.path.join(tempfile.gettempdir(), "oi_carburant.pkl")
    oi = Positions(pd.read_pickle(c_oi) if os.path.exists(c_oi) else None)
    return {"tokens": info["tokens"], "noms": noms, "primes": primes, "oi": oi, "direct": direct,
            "cache_oi": c_oi}


# ---------------------------------------------------------------- preparation
class Fiche:
    """Un token et tout ce qui est connu a la cloture de chaque bougie."""

    def __init__(self, tok, contrat, prime, btc):
        self.tok, self.paire, self.contrat = tok, tok.paire, contrat
        self.t, self.o, self.h, self.l, self.c = tok.t, tok.o, tok.h, tok.l, tok.c
        n = len(self.t)
        # dernier jour complet ET deja publie
        self.j = ((self.t + PAS - DELAI) // JOUR).astype(int) - 1 - J0
        p = pd.Series(prime)
        p3 = p.rolling(3).mean().to_numpy()

        def lire(a):
            v = np.full(n, np.nan, "float32")
            ok = (self.j >= 0) & (self.j < len(a))
            v[ok] = a[self.j[ok]]
            return v
        self.p1, self.p3 = lire(np.asarray(prime)), lire(p3)
        q = np.searchsorted(btc.t, self.t, side="right") - 1
        rb = (btc.x["r24"] / btc.x["sigma"]).to_numpy()
        self.crash = (q >= 0) & (rb[np.maximum(q, 0)] <= -CRASH_BTC)
        self.bas = pd.Series(self.l).rolling(SUIVEUR).min().to_numpy()
        self.groupe, self.median = tok.groupe, tok.median
        loin = self.t + (DUREE + 2) * PAS < b.COUPURE
        self.ok = tok.x["eligible"].to_numpy() & np.isfinite(self.p3) & (self.t + PAS >= EVAL) \
            & loin & ~self.crash & (np.arange(n) + 1 < n)

    def distance(self, nom):
        """Stop sous le dernier creux : distance propre a chaque token."""
        creux = pd.Series(self.l).rolling(CREUX[nom]).min().to_numpy()
        x = np.maximum((self.c - creux) / self.c, DIST_MIN)
        return np.where(x <= DIST_MAX, x, np.nan)


def plus_haut(x, n):
    return pd.Series(x).rolling(n).max().shift(1).to_numpy()


def conditions_prix(nom, p, f):
    """Tout sauf les positions ouvertes. Vrai a la premiere bougie de la cassure."""
    n = {"V1": p.get("n"), "V2": 60, "V3": p.get("n")}[nom]
    with np.errstate(invalid="ignore"):
        x = f.c > plus_haut(f.h, n)
        neuf = x.copy()
        neuf[1:] &= ~x[:-1]
        if nom == "V1":
            return neuf & f.ok & (f.p3 <= -p["prime"])
        if nom == "V2":
            haut = pd.Series(f.h).rolling(60).max()
            large = (haut / pd.Series(f.l).rolling(60).min() - 1).shift(1)
            serre = large <= large.rolling(90 * s.PAR_JOUR, min_periods=60 * s.PAR_JOUR).quantile(p["q"])
            return neuf & f.ok & serre.to_numpy() & (
                f.tok.x["vol24"] >= p["vol"] * f.tok.x["median"]).to_numpy()
        purge = (f.tok.x["r24"] <= -p["k"] * f.tok.x["sigma"]).astype(float)
        return neuf & f.ok & (purge.rolling(18, min_periods=1).max() > 0).to_numpy()


def accepte_oi(nom, p, var):
    if not np.isfinite(var):
        return False
    return var <= -p["oi"] if nom == "V3" else var >= p["oi"]


# ---------------------------------------------------------------- trade
def sortie(nom, f, i, dist):
    """Signal a la cloture de i, achat a l'ouverture de i + 1.
    Les annulations decidees a une cloture sont executees a l'ouverture suivante."""
    a, z = i + 1, min(i + 1 + DUREE, len(f.c))
    o, h, l, c = (x[a:z + 1].tolist() for x in (f.o, f.h, f.l, f.c))
    entree = o[0]
    stop, objectif = entree * (1 - dist), entree * (1 + PARTIEL)
    ventes, reste, ordre = [], 1.0, None
    prime0 = f.p1[i]
    for j in range(z - a):
        if ordre:
            ventes.append((a + j, reste, o[j], ordre))
            return ventes
        if l[j] <= stop:                                   # stop d'abord, toujours
            ventes.append((a + j, reste, min(stop, o[j]), "stop"))
            return ventes
        if reste == 1.0 and h[j] >= objectif:
            ventes.append((a + j, PART, max(objectif, o[j]), "partiel"))
            reste = 1 - PART
        k = a + j
        if reste < 1.0 and j + 1 >= SUIVEUR:
            stop = max(stop, f.bas[k])
        prime = f.p1[k]
        if f.crash[k]:
            ordre = "marche"
        elif nom == "V1" and prime0 < 0 <= prime:          # les vendeurs sont sortis
            ordre = "carburant"
        elif nom == "V2" and c[j] < entree * (1 - dist / 2):   # retour dans la fourchette
            ordre = "carburant"
        elif nom == "V3" and prime >= 0.0005:              # les acheteurs a levier reviennent
            ordre = "carburant"
        elif j + 1 >= PATIENCE and reste == 1.0 and c[j] <= entree:
            ordre = "temps"
    if z < len(f.c):                                       # 10 jours ecoules
        ventes.append((z, reste, o[z - a], ordre or "duree"))
    else:
        ventes.append((z - 1, reste, c[z - 1 - a], "fin"))
    return ventes


def faire(nom, k, f, i, dist):
    v = sortie(nom, f, i, dist)
    return {"k": k, "i": i + 1, "t": f.t[i + 1], "fin": f.t[v[-1][0]], "ventes": v, "stop": dist,
            "groupe": int(f.groupe[i]), "entree": f.o[i + 1], "liquidite": f.median[i], "piste": nom}


def resultat(tr, frais):
    g = tr["groupe"]
    c, surcout = frais + b.COUT[g], b.COUT_STOP[g]
    recu = sum(part * prix * (1 - c - (surcout if typ in ("stop", "fin", "marche") else 0))
               for _, part, prix, typ in tr["ventes"])
    net = recu / (tr["entree"] * (1 + c)) - 1
    prevu = tr["stop"] + 2 * c + surcout
    return net, net / prevu, prevu


def candidats(nom, p, fiches, oi):
    sortie_ = []
    for k, f in enumerate(fiches):
        dist = f.distance(nom)
        for i in np.flatnonzero(conditions_prix(nom, p, f) & np.isfinite(dist)):
            if accepte_oi(nom, p, oi.variation(f.contrat, int(f.j[i]), RECUL_OI[nom])):
                sortie_.append(faire(nom, k, f, int(i), float(dist[i])))
    return sorted(sortie_, key=lambda x: (x["t"], -x["liquidite"]))


def portefeuille(cands, fiches, frais, grille, reference=None):
    """1 % par trade, 10 % cumules, sans levier, pause a -20 %."""
    ref = reference if reference is not None else frais
    encaisse, valeur, sommet, pause = 1.0, 1.0, 1.0, -1.0
    ouverts, pris, courbe, n, refus = [], [], np.empty(len(grille)), 0, 0
    for a, t in enumerate(grille):
        while n < len(cands) and cands[n]["t"] <= t:
            tr = cands[n]
            n += 1
            prevu = resultat(tr, ref)[2]
            mise = RISQUE / prevu
            risque = sum(x[2] for x in ouverts)
            engage = sum(x[1] for x in ouverts)
            paire = fiches[tr["k"]].paire
            if tr["t"] < pause or risque + RISQUE > RISQUE_TOTAL + 1e-9 \
                    or engage + mise * valeur > valeur \
                    or any(fiches[x[0]["k"]].paire == paire for x in ouverts):
                refus += 1
                continue
            ouverts.append((tr, mise * valeur, RISQUE))
            pris.append(tr)
        latent, garde = 0.0, []
        for tr, mise, r in ouverts:
            if tr["fin"] <= t:
                encaisse += mise * resultat(tr, frais)[0]
                continue
            f = fiches[tr["k"]]
            j = int(np.searchsorted(f.t, t, side="right")) - 1
            c = frais + b.COUT[tr["groupe"]]
            recu, reste = 0.0, 1.0
            for jj, part, prix, _ in tr["ventes"]:
                if jj <= j:
                    recu += part * prix
                    reste -= part
            latent += mise * ((recu + reste * f.c[j]) * (1 - c) / (tr["entree"] * (1 + c)) - 1)
            garde.append((tr, mise, r))
        ouverts = garde
        valeur = encaisse + latent
        courbe[a] = valeur
        sommet = max(sommet, valeur)
        if t >= pause and valeur <= sommet * (1 - BAISSE_PAUSE):
            pause, sommet = t + JOURS_PAUSE * JOUR, valeur
    return pris, courbe, refus


# ---------------------------------------------------------------- mesures
def mesures(trades, frais):
    if not trades:
        return {"n": 0, "net": 0.0, "R": 0.0, "pf": 0.0, "gagnants": 0.0}, np.zeros(0)
    x = np.array([resultat(t, frais)[:2] for t in trades])
    R = x[:, 1]
    perte = -R[R < 0].sum()
    return {"n": len(R), "net": x[:, 0].mean(), "R": R.mean(), "gagnants": (R > 0).mean(),
            "pf": R[R > 0].sum() / perte if perte else 0.0}, R


def moyennes_tirees(trades, R):
    """Tirage par semaines entieres : des trades simultanes ne sont pas independants."""
    sem = (np.array([x["t"] for x in trades]) // (7 * JOUR)).astype(int)
    _, inv = np.unique(sem, return_inverse=True)
    so, nb = np.bincount(inv, R), np.bincount(inv)
    t = np.random.default_rng(1).integers(0, len(nb), (b.TIRAGES_MARGE, len(nb)))
    return so[t].sum(1) / nb[t].sum(1)


def hasard(nom, trades, fiches):
    """Memes mois, groupes, stops, annulations et couts ; seule la date d'entree change."""
    cles, ks, ids, ds = [], [], [], []
    for k, f in enumerate(fiches):
        dist = f.distance(nom)
        i = np.flatnonzero(f.ok & np.isfinite(dist))
        m = pd.to_datetime(f.t[i], unit="s")
        cles.append((m.year * 12 + m.month).to_numpy() * 10 + f.groupe[i])
        ks.append(np.full(len(i), k)); ids.append(i); ds.append(dist[i])
    cles, ks, ids, ds = map(np.concatenate, (cles, ks, ids, ds))
    q = np.argsort(cles, kind="stable")
    cles, ks, ids, ds = cles[q], ks[q], ids[q], ds[q]
    m = pd.to_datetime([x["t"] - PAS for x in trades], unit="s")
    voulu = (m.year * 12 + m.month).to_numpy() * 10 + np.array([x["groupe"] for x in trades])
    a, z = np.searchsorted(cles, voulu), np.searchsorted(cles, voulu, side="right")
    rng, moy = np.random.default_rng(2), []
    for _ in range(b.TIRAGES_HASARD):
        x = a + (rng.random(len(a)) * (z - a)).astype(int)
        moy.append(np.mean([resultat(faire(nom, int(ks[y]), fiches[ks[y]], int(ids[y]),
                                           float(ds[y])), b.F0)[1] for y in x]))
    return np.array(moy)


def tester(nom, fiches, oi, grille, progres, base):
    titre, p, voisins = PISTES[nom]
    progres(base, f"{nom} : test principal")
    cands = candidats(nom, p, fiches, oi)
    pris, v, refus = portefeuille(cands, fiches, b.F0, grille)
    m, R = mesures(pris, b.F0)
    res = {"nom": nom, "titre": titre, "courbe": v, "dates": grille, "trades": pris, "z": 0.0,
           "bas_corrige": -1.0}
    progres(base + 0.02, f"{nom} : variantes voisines")
    vois = [(ch, mesures(portefeuille(candidats(nom, {**p, **ch}, fiches, oi), fiches, b.F0,
                                      grille)[0], b.F0)[0]) for ch in voisins]
    bons = sum(x["R"] > 0 for _, x in vois)
    bas, rang, moyh = float("-inf"), 0.0, 0.0
    if m["n"] >= 2:
        moy = moyennes_tirees(pris, R)
        bas = float(np.percentile(moy, 5))
        res["bas_corrige"] = float(np.percentile(moy, 100 * 0.05 / NB_PISTES))
        res["z"] = float(moy.mean() / moy.std()) if moy.std() else 0.0
        progres(base + 0.04, f"{nom} : comparaison au hasard")
        hz = hasard(nom, pris, fiches)
        rang, moyh = float((hz < m["R"]).mean()), float(hz.mean())
    milieu = (EVAL + b.COUPURE) / 2
    moities = [mesures([t for t in pris if (t["t"] < milieu) == x], b.F0)[0]["R"] for x in (True, False)]
    baisse = b.baisse_max(np.r_[1.0, v])
    res["conditions"] = [
        (f"Au moins {b.MIN_TRADES} trades (mesure : {m['n']})", m["n"] >= b.MIN_TRADES),
        (f"Profit factor >= {b.MIN_PF} (mesure : {m['pf']:.2f})", m["pf"] >= b.MIN_PF),
        (f"Perte max <= {MAX_BAISSE:.0%} (mesure : {baisse:.1%})", baisse <= MAX_BAISSE),
        (f"Bas de la marge a 90 % > 0 (mesure : {bas:+.3f} R)", bas > 0),
        (f"Bat le hasard dans 95% des tirages (mesure : {rang:.0%})", rang >= b.NIVEAU_HASARD),
        (f"Au moins 4 variantes voisines sur 6 positives (mesure : {bons})", bons >= b.MIN_VOISINS),
        (f"Positive sur les deux moities (mesure : {moities[0]:+.2f} / {moities[1]:+.2f} R)",
         min(moities) > 0)]
    f2 = mesures(pris, 0.0025)[0]
    ok = [x for _, x in res["conditions"]]
    res["verdict"] = "NON CONCLUANT (moins de 100 trades)" if not ok[0] else \
        "REJETEE" if not all(ok) else \
        "PASSE, MAIS FRAGILE (perd a 0.25 % de frais)" if f2["R"] <= 0 else \
        "PASSE, SOLIDE" if res["bas_corrige"] > 0 else "PASSE, A CONFIRMER"
    net = np.array([resultat(t, b.F0)[0] for t in pris]) if pris else np.zeros(1)
    raisons = pd.Series([t["ventes"][-1][3] for t in pris], dtype=object)
    L = ["", "=" * 40, f"{nom} - {titre}", f"VERDICT : {res['verdict']}", f"Parametres : {p}",
         f"Signaux : {len(cands)} | refuses par le portefeuille : {refus}", b.ligne(m),
         f"Capital : {v[-1] - 1:+.0%} au total | trades a +15 % ou plus : {(net >= .15).sum()} | "
         f"meilleur {net.max():+.0%} | pire {net.min():+.0%}",
         f"Hasard : {moyh:+.3f} R en moyenne", "Frais 0.25 % : " + b.ligne(f2),
         "Frais 0.80 % : " + b.ligne(mesures(pris, 0.008)[0]),
         "Fins de trade : " + ", ".join(f"{NOMS_SORTIE[k]} {x}" for k, x in raisons.value_counts().items()),
         "Par groupe : " + ", ".join(f"{g} {mesures([t for t in pris if t['groupe'] == g], b.F0)[0]['R']:+.2f} R"
                                     for g in (2, 3)),
         "Par annee : " + ", ".join(f"{a} {mesures([t for t in pris if pd.Timestamp(t['t'], unit='s').year == a], b.F0)[0]['R']:+.2f} R"
                                    for a in range(2022, 2026)),
         "Voisines : " + ", ".join(f"{c} {x['R']:+.2f} R ({x['n']})" for c, x in vois)]
    res["lignes"] = L + [f"  [{'OK' if x else 'NON'}] {t}" for t, x in res["conditions"]]
    return res


def lancer(progres=print, donnees=None):
    x = donnees or charger(progres)
    btc = max((t for t in x["tokens"] if t.paire == "BTCUSDT"), key=lambda t: len(t.t))
    fiches = [Fiche(t, x["noms"][t.paire], x["primes"][t.paire], btc) for t in x["tokens"]
              if t.paire != "BTCUSDT" and t.paire in x["primes"]]
    fiches = [f for f in fiches if f.ok.any()]
    grille = btc.t[btc.t >= EVAL]
    besoins = set()
    for nom, (_, p, voisins) in PISTES.items():
        for q in [p] + [{**p, **c} for c in voisins if "oi" not in c]:
            for f in fiches:
                for i in np.flatnonzero(conditions_prix(nom, q, f) & np.isfinite(f.distance(nom))):
                    besoins |= {(f.contrat, int(f.j[i])), (f.contrat, int(f.j[i]) - RECUL_OI[nom])}
    oi = x["oi"]
    oi.charger(besoins, progres)
    if x.get("cache_oi"):
        pd.to_pickle(oi.v, x["cache_oi"])
    couvert = np.mean([np.isfinite(oi.v.get(y, np.nan)) for y in besoins]) if besoins else 0.0
    eligibles = [t for t in x["tokens"] if t.x["eligible"].any()]
    controles = x["direct"] + [
        (f"Positions trouvees pour au moins 80 % des jours utiles (mesure : {couvert:.0%})", couvert >= 0.8),
        (f"Au moins 50 tokens couverts (mesure : {len({f.paire for f in fiches})})",
         len({f.paire for f in fiches}) >= 50)]
    L = [f"CARBURANT - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "Periode : 2022-01-01 a 2025-12-19 (12 derniers mois non utilises)",
         f"Risque : {RISQUE:.0%} par trade, {RISQUE_TOTAL:.0%} cumules, perte max acceptee {MAX_BAISSE:.0%}",
         f"Tokens testes : {len({f.paire for f in fiches})} sur {len({t.paire for t in eligibles})} "
         f"avec contrat | fichiers de positions : {len(besoins)}",
         "Controles des donnees :"] + [f"  [{'OK' if c else 'NON'}] {t}" for t, c in controles]
    if not all(c for _, c in controles):
        raise RuntimeError("Donnees insuffisantes. " + " | ".join(t for t, c in controles if not c))
    res = [tester(n, fiches, oi, grille, progres, 0.76 + 0.08 * k) for k, n in enumerate(PISTES)]
    bons = [r for r in res if r["verdict"].startswith("PASSE")]
    choix = max(bons, key=lambda r: r["z"])["nom"] if bons else None
    L.append(f"Candidate pour le test final (une seule) : {choix or 'AUCUNE'}")
    for r in res:
        L += r.pop("lignes")
    tr = pd.DataFrame([{"piste": t["piste"], "paire": fiches[t["k"]].paire,
                        "entree": pd.Timestamp(t["t"], unit="s"), "sortie": pd.Timestamp(t["fin"], unit="s"),
                        "stop": t["stop"], "raison": NOMS_SORTIE[t["ventes"][-1][3]],
                        "net": resultat(t, b.F0)[0], "R": resultat(t, b.F0)[1]}
                       for r in res for t in r.pop("trades")])
    return {"texte": "\n".join(L), "res": res, "choix": choix, "trades": tr, "controles": controles}
