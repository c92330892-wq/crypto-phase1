"""
LA METHODE DU CLIENT, en bougies de 15 min avec contexte 1 h. Regles decrites par lui et
figees le 20/12/2026 avant tout resultat. Le FUD n'est pas testable sur le passe.

M1 REBOND : -15 % en 3 jours + divergence RSI (1 h) + FVG baissier ouvert au-dessus.
M2 REPLI  : +3 % sur 24 h + FVG haussier (1 h) reste ouvert plus bas ; achat quand le prix
            y revient et repart. Refus si RSI > 70 ou si le prix est au plus haut de la
            semaine precedente (a 1 % pres).
Sorties   : +3 % (ordre pose), ou cloture 15 min sous la structure (dernier creux, bas du
            FVG), ou 24 h ecoulees.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import backtest as b
import donnees as d

VERSION = "methode-v1"
M15, H1, JOUR = 900, 3600, 86400
DEBUT = pd.Timestamp("2022-01-01", tz="UTC").timestamp()
NEUF = pd.Timestamp("2025-12-20", tz="UTC").timestamp()       # 12 derniers mois
FIN = pd.Timestamp("2026-12-20", tz="UTC").timestamp()
PERIODES = {"2022-2025": (DEBUT, NEUF), "12 derniers mois": (NEUF, FIN)}
JOUR_15, JOUR_1H = 96, 24
FRAIS = 0.0010
# Par ordre au marche : demi-spread + autant de glissement. Spreads medians mesures en
# phase 1 (aller-retour 0.05 / 0.10 / 0.17 %). Un objectif atteint est un ordre pose : frais seuls.
MARCHE = {1: 0.0005, 2: 0.0010, 3: 0.0017}
MISE, PLACES = 0.10, 10                                       # 10 % du capital, 10 trades max
FVG_MIN = 0.003
DIST_MIN, DIST_MAX = 0.003, 0.10
TIRAGES = 40
CAS = {
    "M1": ("Rebond apres une grosse chute", {"seuil": 0.15, "cible": 0.03, "ut": "1h", "duree": 96},
           [{"seuil": 0.10}, {"seuil": 0.20}, {"cible": 0.02}, {"cible": 0.04}, {"ut": "15m"}, {"duree": 192}]),
    "M2": ("Repli dans une hausse", {"seuil": 0.03, "cible": 0.03, "ut": "1h", "duree": 96},
           [{"seuil": 0.02}, {"seuil": 0.05}, {"cible": 0.02}, {"cible": 0.04}, {"ut": "15m"}, {"duree": 192}]),
}


# ---------------------------------------------------------------- donnees
def volumes_jour(p):
    """{jour : groupe}, d'apres le volume median des 30 jours precedents."""
    L, t = [], int((DEBUT - 40 * JOUR) * 1000)
    while True:
        x = d.telecharger(d.BINANCE, "/api/v3/klines", {"symbol": p, "interval": "1d", "startTime": t,
                                                        "endTime": int(FIN * 1000) - 1, "limit": 1000})
        L += [(int(k[0] // 86400000), float(k[7])) for k in x]
        if len(x) < 1000:
            break
        t = x[-1][0] + 1
    if len(L) < 40:
        return {}
    s = pd.Series(dict(L))
    m = s.rolling(30).median().shift(1)
    g = np.where(m >= 50e6, 1, np.where(m >= 10e6, 2, np.where(m >= 2e6, 3, 0)))
    return {j: int(x) for j, x in zip(s.index, g) if x}


def charger_15m(p, groupes):
    """Seulement les mois ou le token est assez echange, et le mois d'avant."""
    mois = {pd.Timestamp(j * JOUR, unit="s").to_period("M") for j in groupes}
    mois = sorted({str(m) for x in mois for m in (x - 1, x)})
    morceaux = []
    for m in mois:
        if not "2021-12" <= m <= "2026-11":
            continue
        try:
            morceaux.append(d.lire_archive(p, "15m", m))
        except d.ErreurSource as e:
            if "404" not in str(e) and "403" not in str(e):
                raise
    if any(m >= "2026-11" for m in mois):                     # mois en cours : API
        L, t = [], int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
        while True:
            x = d.telecharger(d.BINANCE, "/api/v3/klines", {"symbol": p, "interval": "15m",
                              "startTime": t, "endTime": int(FIN * 1000) - 1, "limit": 1000}, pause=0.04)
            L += [(k[0] / 1000, k[1], k[2], k[3], k[4], k[7]) for k in x]
            if len(x) < 1000:
                break
            t = x[-1][0] + 1
        if L:
            morceaux.append(pd.DataFrame(L, columns=["t", "o", "h", "l", "c", "vq"]).astype(float))
    if not morceaux:
        return []
    x = pd.concat(morceaux).drop_duplicates("t").sort_values("t")
    x = x[(x[["o", "h", "l", "c"]] > 0).all(axis=1) & (x["t"] < FIN)].reset_index(drop=True)
    coupe = (x["t"].diff() > 6 * H1).cumsum()
    return [g.reset_index(drop=True) for _, g in x.groupby(coupe) if len(g) > 10 * JOUR_15]


# ---------------------------------------------------------------- preparation
def rsi(c, n=14):
    dc = pd.Series(c).diff()
    f = lambda x: x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    a, z = f(dc.clip(lower=0)), f(-dc.clip(upper=0))
    return (100 * a / (a + z)).to_numpy()


class Serie:
    def __init__(self, x, groupes):
        self.t, self.o, self.h, self.l, self.c = (x[k].to_numpy(dtype=float) for k in "tohlc")
        n = len(self.t)
        g = x.assign(k=(x["t"] // H1).astype(int)).groupby("k").agg(
            o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("o", "size"))
        g = g[g["n"] == 4]
        self.Hfin = g.index.to_numpy() * float(H1) + H1        # instant de cloture de l'heure
        self.Hh, self.Hl, self.Hc = (g[k].to_numpy() for k in ("h", "l", "c"))
        self.Hrsi = rsi(self.Hc)
        self.clot = self.t + M15
        self.k = np.searchsorted(self.Hfin, self.clot, side="right") - 1     # derniere heure cloturee
        with np.errstate(all="ignore"):
            self.r24 = self.c / self._avant(self.c, JOUR_15) - 1
            self.r72 = self.c / self._avant(self.c, 3 * JOUR_15) - 1
        jour = (self.t // JOUR).astype(int)
        self.g = np.array([groupes.get(j, 0) for j in range(jour[0], jour[-1] + 1)])[jour - jour[0]]
        # plus haut de la semaine calendaire precedente (lundi a dimanche)
        sem = (jour + 3) // 7
        s = pd.Series(self.h).groupby(sem).max()
        self.phs = pd.Series(sem - 1).map(s).to_numpy(dtype=float)
        # creux de 1 h : plus bas que les 2 heures avant et apres ; connus 2 heures plus tard
        L = self.Hl
        p = np.zeros(len(L), bool)
        if len(L) > 5:
            p[2:-2] = (L[2:-2] < L[1:-3]) & (L[2:-2] < L[:-4]) & (L[2:-2] <= L[3:-1]) & (L[2:-2] <= L[4:])
        self.creux = np.flatnonzero(p)
        self.n = n

    @staticmethod
    def _avant(x, n):
        return np.r_[np.full(min(n, len(x)), np.nan), x[:-n]] if len(x) > n else np.full(len(x), np.nan)

    def fvg(self, ut):
        """(connu a partir de la bougie 15 min i, bas, haut, sens). Trou d'au moins 0,3 %."""
        if ut == "1h":
            h, l, fin = self.Hh, self.Hl, self.Hfin
        else:
            h, l, fin = self.h, self.l, self.clot
        contigu = np.r_[False, False, (fin[2:] - fin[:-2]) == 2 * (H1 if ut == "1h" else M15)]
        sortie = {}
        a, z = np.r_[np.nan, np.nan, h[:-2]], np.r_[np.nan, np.nan, l[:-2]]
        with np.errstate(invalid="ignore"):
            hausse = np.flatnonzero(contigu & (l / a - 1 >= FVG_MIN))
            baisse = np.flatnonzero(contigu & (z / h - 1 >= FVG_MIN))
        i = np.searchsorted(self.clot, fin)                     # bougie 15 min qui cloture en meme temps
        sortie["hausse"] = [(int(i[j]), a[j], l[j]) for j in hausse if i[j] < self.n]
        sortie["baisse"] = [(int(i[j]), h[j], z[j]) for j in baisse if i[j] < self.n]
        return sortie

    def dernier_creux(self, i, prix):
        """Dernier creux 1 h confirme a la cloture de i et place sous le prix."""
        q = np.searchsorted(self.creux, self.k[i] - 2, side="right")
        for j in self.creux[max(0, q - 6):q][::-1]:
            if self.Hl[j] <= prix * (1 - DIST_MIN):
                return self.Hl[j]
        return np.nan


# ---------------------------------------------------------------- signaux
def signaux_m2(s, p):
    r, vus = [], set()
    for i0, bas, haut in s.fvg(p["ut"])["hausse"]:
        a, z = i0 + 1, min(i0 + 1 + JOUR_15, s.n - 1)
        touche = np.flatnonzero(s.l[a:z] <= haut)
        if not len(touche):
            continue
        j = a + touche[0]
        for i in range(j, min(j + 8, s.n - 1)):                 # le prix repart dans les 2 h
            if s.c[i] < bas:
                break
            if s.c[i] > s.o[i]:
                ok = s.r24[i] >= p["seuil"] and s.g[i] > 0 and s.k[i] >= 0 and s.Hrsi[s.k[i]] <= 70 \
                    and not abs(s.c[i] / s.phs[i] - 1) <= 0.01
                if ok and i not in vus:
                    vus.add(i)
                    c = [x for x in (bas, s.dernier_creux(i, s.c[i]))
                         if np.isfinite(x) and x <= s.c[i] * (1 - DIST_MIN)]
                    if c:
                        r.append((i, max(c)))
                break
    return r


def signaux_m1(s, p):
    baisses = s.fvg(p["ut"])["baisse"]
    debut = np.array([x[0] for x in baisses])
    r = []
    for q in range(1, len(s.creux)):
        k2 = s.creux[q]
        if k2 + 2 >= len(s.Hfin):
            continue
        i = int(np.searchsorted(s.clot, s.Hfin[k2 + 2]))         # creux confirme
        if i >= s.n - 1 or not s.r72[i] <= -p["seuil"] or s.g[i] == 0:
            continue
        div = False
        for k1 in s.creux[max(0, q - 12):q]:
            if 4 <= k2 - k1 <= 48 and s.Hl[k2] < s.Hl[k1] and s.Hrsi[k2] > s.Hrsi[k1] and s.Hrsi[k1] < 35:
                div = True
        if not div or s.c[i] <= s.Hl[k2]:
            continue
        ouvert = False
        for x in baisses[np.searchsorted(debut, i - 3 * JOUR_15):np.searchsorted(debut, i, side="right")]:
            if x[1] >= s.c[i] * 1.01 and s.h[x[0] + 1:i + 1].max(initial=0) < x[2]:
                ouvert = True
                break
        if ouvert:
            r.append((i, s.Hl[k2]))
    return r


def sortir(s, i, dist, p):
    """Achat a l'ouverture de i. Objectif = ordre pose. Structure cassee = cloture sous le
    niveau, vente a l'ouverture suivante. Renvoie (brut, bougie de sortie, type)."""
    e = s.o[i]
    z = min(i + p["duree"], s.n - 1)
    h, c = s.h[i:z], s.c[i:z]
    a = np.flatnonzero(h >= e * (1 + p["cible"]))
    k = np.flatnonzero(c < e * (1 - dist))
    ja, jk = a[0] if len(a) else 10 ** 9, k[0] if len(k) else 10 ** 9
    if ja <= jk and ja < 10 ** 9:
        return max(p["cible"], s.o[i + ja] / e - 1 if ja else 0.0), i + ja, "objectif"
    if jk < 10 ** 9:
        return s.o[i + jk + 1] / e - 1, i + jk + 1, "structure"
    return s.o[z] / e - 1, z, "duree"


def net(brut, typ, g, frais=FRAIS):
    entree = frais + MARCHE[g]
    sortie = frais + (0 if typ == "objectif" else MARCHE[g])
    return (1 + brut) * (1 - sortie) / (1 + entree) - 1


def tirer(s, entrees, dist, p, g):
    """Memes stop, objectif, duree et couts ; seule l'heure d'achat change."""
    r = [sortir(s, int(q), dist, p) for q in entrees]
    return np.array([net(x[0], x[2], g) for x in r], dtype="float32")


def trades_de(s, cas, p, nom, controles=False, graine=0):
    r, libre = [], -1
    for i, niveau in sorted((signaux_m1 if cas == "M1" else signaux_m2)(s, p)):
        e = i + 1
        if e <= libre or e >= s.n - 2 or s.clot[i] < DEBUT:
            continue
        dist = 1 - niveau / s.o[e]
        if not DIST_MIN <= dist <= DIST_MAX or s.t[e] + p["duree"] * M15 > FIN:
            continue
        x, j, typ = sortir(s, e, dist, p)
        libre = j
        t = {"paire": nom, "t": s.t[e], "fin": s.t[j], "g": int(s.g[i]), "dist": dist, "brut": x,
             "type": typ}
        if controles:
            rng = np.random.default_rng([graine, e])
            # seulement APRES le signal : avant, on saurait deja que la chute ou la hausse arrive
            a, z = max(3 * JOUR_15, e + 1), min(s.n - p["duree"] - 2, e + 14 * JOUR_15)
            t["hasard"] = t["simple"] = None
            if z - a > 50:
                # 1. n'importe quand dans les 14 jours qui suivent, meme token
                t["hasard"] = tirer(s, rng.integers(a, z, TIRAGES), dist, p, t["g"])
                # 2. meme contexte, sans FVG ni RSI : la premiere bougie, au moins 4 h plus tard,
                # ou la chute (ou la hausse) depasse le seuil. Un seul achat, choisi sans voir la suite.
                cond = s.r72[a + 15:z - 1] <= -p["seuil"] if cas == "M1" else s.r24[a + 15:z - 1] >= p["seuil"]
                ok = np.flatnonzero(cond)
                if len(ok):
                    t["simple"] = tirer(s, [a + 16 + ok[0]], dist, p, t["g"])
        r.append(t)
    return r


def traiter(nom, morceaux, groupes, graine):
    sortie = {}
    for x in morceaux:
        s = Serie(x, groupes)
        for cas, (_, p, voisins) in CAS.items():
            sortie.setdefault((cas, -1), []).extend(trades_de(s, cas, p, nom, True, graine))
            for v, ch in enumerate(voisins):
                sortie.setdefault((cas, v), []).extend(trades_de(s, cas, {**p, **ch}, nom))
    return sortie


# ---------------------------------------------------------------- mesures
def portefeuille(tr):
    """10 % du capital par trade, 10 positions au plus, une par token."""
    ouverts, pris = [], []
    for t in sorted(tr, key=lambda x: (x["t"], x["paire"])):
        ouverts = [x for x in ouverts if x["fin"] > t["t"]]
        if len(ouverts) < PLACES and all(x["paire"] != t["paire"] for x in ouverts):
            ouverts.append(t)
            pris.append(t)
    return pris


def mesures(tr, frais=FRAIS):
    if not tr:
        return {"n": 0, "net": 0.0, "gagnants": 0.0, "pf": 0.0, "gm": 0.0, "pm": 0.0}, np.zeros(0)
    x = np.array([net(t["brut"], t["type"], t["g"], frais) for t in tr])
    perte = -x[x < 0].sum()
    return {"n": len(x), "net": x.mean(), "gagnants": (x > 0).mean(), "pf": x[x > 0].sum() / perte if perte else 0.0,
            "gm": x[x > 0].mean() if (x > 0).any() else 0.0, "pm": x[x <= 0].mean() if (x <= 0).any() else 0.0}, x


def bas_marge(tr, x):
    sem = (np.array([t["t"] for t in tr]) // (7 * JOUR)).astype(int)
    _, inv = np.unique(sem, return_inverse=True)
    so, nb = np.bincount(inv, x), np.bincount(inv)
    q = np.random.default_rng(1).integers(0, len(nb), (5000, len(nb)))
    return float(np.percentile(so[q].sum(1) / nb[q].sum(1), 5))


def rang(tr, x, cle):
    """Part des tirages que la methode bat, sur les memes trades."""
    ok = [k for k, t in enumerate(tr) if t.get(cle) is not None]
    if len(ok) < 30:
        return 0.0, 0.0
    m = np.array([tr[k][cle] for k in ok]).mean(0)
    # l'incertitude entre tirages est tres faible : on compare aussi par semaines entieres
    ecart = x[ok] - np.array([np.mean(tr[k][cle]) for k in ok])
    sem = (np.array([tr[k]["t"] for k in ok]) // (7 * JOUR)).astype(int)
    _, inv = np.unique(sem, return_inverse=True)
    so, nb = np.bincount(inv, ecart), np.bincount(inv)
    q = np.random.default_rng(3).integers(0, len(nb), (5000, len(nb)))
    return float(m.mean()), float((so[q].sum(1) / nb[q].sum(1) > 0).mean())


def courbe(tr):
    """Capital aux sorties de trades ; les pertes latentes ne sont pas comptees."""
    v = 1.0
    r = []
    for t in sorted(tr, key=lambda x: x["fin"]):
        v *= 1 + MISE * net(t["brut"], t["type"], t["g"])
        r.append((t["fin"], v))
    return np.array(r) if r else np.array([[DEBUT, 1.0]])


def ligne(m):
    return (f"{m['n']} trades | gagnants {m['gagnants']:.0%} ({m['gm']:+.2%} / {m['pm']:+.2%}) | "
            f"net moyen {m['net']:+.3%} | PF {m['pf']:.2f}")


def juger(cas, T):
    titre, p, voisins = CAS[cas]
    tous = T.get((cas, -1), [])
    pris = portefeuille(tous)
    m, x = mesures(pris)
    per = {n: [t for t in pris if a <= t["t"] < z] for n, (a, z) in PERIODES.items()}
    mp = {n: mesures(t)[0] for n, t in per.items()}
    vois = [(ch, mesures(portefeuille(T.get((cas, v), [])))[0]) for v, ch in enumerate(voisins)]
    bons = sum(q["net"] > 0 for _, q in vois)
    bas = bas_marge(pris, x) if len(pris) > 1 else float("-inf")
    mh, rh = rang(pris, x, "hasard")
    ms, rs = rang(pris, x, "simple")
    cb = courbe(pris)
    baisse = b.baisse_max(np.r_[1.0, cb[:, 1]])
    cond = [(f"Au moins 100 trades (mesure : {m['n']})", m["n"] >= 100),
            (f"Profit factor >= 1.3 (mesure : {m['pf']:.2f})", m["pf"] >= 1.3),
            (f"Perte max <= 35% (mesure : {baisse:.1%})", baisse <= 0.35),
            (f"Bas de la marge a 90 % > 0 (mesure : {bas:+.3%})", bas > 0),
            (f"Bat des achats au hasard avec 95 % de confiance (mesure : {rh:.0%})", rh >= 0.95),
            (f"Au moins 4 variantes voisines sur 6 positives (mesure : {bons})", bons >= 4),
            ("Positive sur 2022-2025 et sur les 12 derniers mois (mesure : "
             + " / ".join(f"{q['net']:+.2%}" for q in mp.values()) + ")", all(q["net"] > 0 for q in mp.values()))]
    ok = [c for _, c in cond]
    v = "NON CONCLUANT (moins de 100 trades)" if not ok[0] else "PASSE, A CONFIRMER EN DIRECT" if all(ok) else "REJETEE"
    brut = np.mean([t["brut"] for t in pris]) if pris else 0.0
    types = pd.Series([t["type"] for t in pris], dtype=object).value_counts()
    duree = np.median([(t["fin"] - t["t"]) / H1 for t in pris]) if pris else 0
    L = ["", "=" * 40, f"{cas} - {titre}", f"VERDICT : {v}", f"Parametres : {p}",
         f"Signaux : {len(tous)} | " + ligne(m),
         f"Avant tout cout : {brut:+.3%} par trade | duree mediane {duree:.1f} h | stop moyen a "
         f"{np.mean([t['dist'] for t in pris]) if pris else 0:.1%}",
         f"Capital (10 % par trade) : {cb[-1, 1] - 1:+.0%}",
         "Sorties : " + ", ".join(f"{k} {q}" for k, q in types.items()),
         f"Achats au hasard, meme token, dans les 14 jours suivants : {mh:+.3%}",
         f"Meme contexte, sans FVG ni RSI : {ms:+.3%} (la methode fait mieux avec {rs:.0%} de confiance)"]
    L += [f"{n} : {ligne(q)}" for n, q in mp.items()]
    an = {}
    for t, y in zip(pris, x):
        an.setdefault(pd.Timestamp(t["t"], unit="s").year, []).append(y)
    L += ["Par annee : " + ", ".join(f"{a} {np.mean(y):+.2%} ({len(y)})" for a, y in sorted(an.items())),
          "Par groupe : " + ", ".join(f"{g} {mesures([t for t in pris if t['g'] == g])[0]['net']:+.2%} "
                                      f"({sum(t['g'] == g for t in pris)})" for g in (1, 2, 3)),
          "Frais 0.25 % : " + ligne(mesures(pris, 0.0025)[0]), "Frais nuls, spread compris : " + ligne(mesures(pris, 0.0)[0]),
          "Voisines : " + ", ".join(f"{c} {q['net']:+.2%} ({q['n']})" for c, q in vois)]
    L += [f"  [{'OK' if c else 'NON'}] {t}" for t, c in cond]
    return {"nom": cas, "titre": titre, "verdict": v, "conditions": cond, "courbe": cb[:, 1], "dates": cb[:, 0],
            "lignes": L, "trades": pris}


def lancer(progres=print, source=None):
    """source : {paire : (groupes, morceaux)} pour les tests."""
    T, echecs, lus = {}, [], 0

    def ajouter(r):
        for k, v in r.items():
            T.setdefault(k, []).extend(v)
    if source is not None:
        for q, (p, (g, m)) in enumerate(source.items()):
            ajouter(traiter(p, m, g, q))
            lus += 1
        total = len(source)
    else:
        progres(0.01, "Liste des tokens")
        d.INTERVALLE[d.ARCHIVE_FICHIERS] = 0.02
        paires, api = b.lister_paires()
        paires = [p for p in paires if p in api]
        groupes = {}
        with ThreadPoolExecutor(12) as ex:
            fut = {ex.submit(volumes_jour, p): p for p in paires}
            for n, f in enumerate(as_completed(fut), 1):
                try:
                    g = f.result()
                    if any(j * JOUR >= DEBUT for j in g):
                        groupes[fut[f]] = g
                except Exception as e:
                    echecs.append(f"{fut[f]} ({e})"[:80])
                if n % 20 == 0:
                    progres(0.01 + 0.09 * n / len(fut), f"Volumes : {n} tokens sur {len(fut)}")
        total = len(groupes)

        def un(q, p):
            return traiter(p, charger_15m(p, groupes[p]), groupes[p], q)
        with ThreadPoolExecutor(8) as ex:
            fut = {ex.submit(un, q, p): p for q, p in enumerate(sorted(groupes))}
            for n, f in enumerate(as_completed(fut), 1):
                try:
                    ajouter(f.result())
                    lus += 1
                except Exception as e:
                    echecs.append(f"{fut[f]} ({type(e).__name__} {e})"[:90])
                progres(0.10 + 0.88 * n / len(fut), f"Bougies de 15 minutes : {n} tokens sur {len(fut)}")
        if len(echecs) > 0.03 * max(len(paires), 1):
            raise RuntimeError(f"ARRET : {len(echecs)} tokens en echec. Exemples : {echecs[:3]}")
    progres(0.99, "Verdict")
    res = [juger(c, T) for c in CAS]
    L = [f"METHODE DU CLIENT - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "Bougies de 15 min, contexte 1 h. 2022 au 19/12/2026. FUD non teste.",
         f"Tokens : {lus} sur {total} | echecs : {len(echecs)} | frais {FRAIS:.2%} par ordre, spread et glissement en plus"]
    for r in res:
        L += r.pop("lignes")
    if echecs:
        L += ["", "Echecs : " + ", ".join(echecs[:8])]
    tr = pd.DataFrame([{"cas": r["nom"], "token": t["paire"][:-4], "entree": pd.Timestamp(t["t"], unit="s"),
                        "sortie": pd.Timestamp(t["fin"], unit="s"), "raison": t["type"], "stop": t["dist"],
                        "net": net(t["brut"], t["type"], t["g"])} for r in res for t in r.pop("trades")])
    bons = [r["nom"] for r in res if r["verdict"].startswith("PASSE")]
    return {"texte": "\n".join(L), "res": res, "choix": " et ".join(bons) or None, "trades": tr, "controles": []}
