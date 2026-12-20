"""
ETAPE 2 - ZONES ET SORTIES. Plan fige le 20/12/2026, avant tout resultat.

A. Zones : quand le prix touche un niveau, repart-il dans l'autre sens plus souvent
   que lorsqu'il touche un niveau FACTICE place a une distance comparable ?
B. Sorties : neuf facons de sortir, comparees sur exactement les memes achats.
C. Indicateurs de l'etape 1 encore nets a 10 jours : gain apres frais.
Decouverte 2020-2023, confirmation 2024 au 19/12/2025. 12 derniers mois intouches.
"""
import numpy as np
import pandas as pd

import backtest as b
import etude1 as E

VERSION = "etude2-v1"
COUPE = int(E.DEBUT_CONF // E.JOUR)
PAS_ZONE, PAS_ACHAT = 3, 10          # un point tous les 3 jours, un achat tous les 10 jours
FENETRE = 60                         # jours d'historique pour tracer les niveaux
ATTENTE, REACTION = 60, 60           # bougies de 4 h : 10 j pour toucher, 10 j pour reagir
DEMI = 0.5                           # reaction = une demi-ATR d'un cote ou de l'autre
T_DEC, T_CONF = 3.1, 2.0             # 3.1 tient compte des 14 tests de zones
OUTILS = {"sr": "Supports et resistances", "volume": "Volume par prix", "vwap": "VWAP ancre",
          "pivots": "Points pivots (semaine)", "bollinger": "Bandes de Bollinger 20/2",
          "keltner": "Bandes de Keltner 20/2", "fibo": "Fibonacci 38/50/62"}
PLANS = {"ref": "Garder 10 jours, stop 2 ATR", "petit": "Petit objectif : +1 ATR / -1 ATR",
         "moyen": "Objectif large : +4 ATR / -2 ATR", "zones": "Stop sous support, vente a la resistance",
         "partiel": "Moitie a la resistance, reste avec Chandelier", "supertrend": "Supertrend 10/3",
         "chandelier": "Chandelier 22/3", "sar": "SAR parabolique 0.02/0.2", "kijun": "Kijun 26"}
DUREE_LONGUE = 30
GAIN_RISQUE_MIN = 1.5                # plan zones : pas de trade si l'objectif est trop proche


# ------------------------------------------------------------ niveaux
def sommets_creux(h, l, k=5):
    """Niveaux pivots : plus haut (ou plus bas) des 5 jours avant et apres."""
    n, w = len(h), 2 * k + 1
    if n < w:
        return np.zeros(n, bool), np.zeros(n, bool)
    vh = np.lib.stride_tricks.sliding_window_view(h, w)
    vl = np.lib.stride_tricks.sliding_window_view(l, w)
    a, z = np.zeros(n, bool), np.zeros(n, bool)
    a[k:n - k] = h[k:n - k] >= vh.max(1)
    z[k:n - k] = l[k:n - k] <= vl.min(1)
    return a, z


def profil_volume(h, l, v, cases=40):
    """Centres des cases ou il s'est nettement plus echange que chez leurs voisines."""
    bas, haut = np.log(l.min()), np.log(h.max())
    if haut - bas < 1e-6:
        return np.zeros(0)
    bords = np.linspace(bas, haut, cases + 1)
    a, z = np.log(l)[:, None], np.log(h)[:, None]
    part = np.clip(np.minimum(z, bords[1:]) - np.maximum(a, bords[:-1]), 0, None)
    p = (part / np.maximum(z - a, 1e-9) * v[:, None]).sum(0)
    p = np.convolve(p, [0.25, 0.5, 0.25], "same")
    pic = np.r_[False, (p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]), False] & (p > p.mean())
    return np.exp((bords[:-1] + bords[1:]) / 2)[pic]


def niveaux(x, ind, d, sc):
    """Tous les niveaux connus a la cloture du jour d (position dans le tableau)."""
    a = max(0, d - FENETRE + 1)
    h, l, c, v = (x[k][a:d + 1] for k in ("h", "l", "c", "v"))
    r = {}
    g = max(0, d - 120)
    fin = d - 5 + 1                                        # pivot confirme 5 jours apres
    r["sr"] = np.r_[x["h"][g:fin][sc[0][g:fin]], x["l"][g:fin][sc[1][g:fin]]]
    r["volume"] = profil_volume(h, l, v)
    tp = (h + l + c) / 3
    y = []
    for k in (int(np.argmin(l)), int(np.argmax(h))):
        s = v[k:].sum()
        if s > 0 and len(h) - k >= 5:
            y.append((tp[k:] * v[k:]).sum() / s)
    r["vwap"] = np.array(y)
    j = x["jour"][d]
    lundi = j - (j + 3) % 7                                # 01/01/1970 etait un jeudi
    s = slice(max(0, d - (j - lundi) - 7), max(0, d - (j - lundi)))
    if s.stop - s.start == 7:
        H, B, C = x["h"][s].max(), x["l"][s].min(), x["c"][s][-1]
        P = (H + B + C) / 3
        r["pivots"] = np.array([P, 2 * P - B, 2 * P - H, P + H - B, P - H + B])
    else:
        r["pivots"] = np.zeros(0)
    r["bollinger"] = np.array([ind["bh"][d], ind["bb"][d]])
    r["keltner"] = np.array([ind["kh"][d], ind["kb"][d]])
    H, B = h.max(), l.min()
    r["fibo"] = B + (H - B) * np.array([0.382, 0.5, 0.618])
    return r


def proche(niv, prix, atr):
    """Niveau le plus proche au-dessus et au-dessous, ni colle au prix ni hors de portee."""
    niv = niv[np.isfinite(niv) & (niv > 0)]
    e = niv - prix
    haut, bas = niv[(e >= 0.5 * atr) & (e <= 4 * atr)], niv[(e <= -0.5 * atr) & (e >= -4 * atr)]
    return (haut.min() if len(haut) else np.nan), (bas.max() if len(bas) else np.nan)


def supports_calcules(x):
    """Indicateurs de prix necessaires aux bandes et aux stops suiveurs."""
    h, l, c = (pd.Series(x[k]) for k in "hlc")
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = lambda n: E.lissage(tr, n)
    m, e, em = c.rolling(20).mean(), c.rolling(20).std(ddof=0), c.ewm(span=20, adjust=False, min_periods=20).mean()
    r = {"atr": atr(14), "bh": m + 2 * e, "bb": m - 2 * e, "kh": em + 2 * atr(10), "kb": em - 2 * atr(10),
         "chandelier": h.rolling(22).max() - 3 * atr(22), "kijun": (h.rolling(26).max() + l.rolling(26).min()) / 2}
    r = {k: v.to_numpy(dtype=float) for k, v in r.items()}
    H, L_, C, A = x["h"], x["l"], x["c"], atr(10).to_numpy()
    n = len(C)
    st, sar = np.full(n, np.nan), np.full(n, np.nan)
    bas = haut = np.nan
    hausse = True
    for i in range(n):                                     # Supertrend
        if not np.isfinite(A[i]):
            continue
        mil = (H[i] + L_[i]) / 2
        nb, nh = mil - 3 * A[i], mil + 3 * A[i]
        cp = C[i - 1] if i else C[i]
        bas = nb if not np.isfinite(bas) or nb > bas or cp < bas else bas
        haut = nh if not np.isfinite(haut) or nh < haut or cp > haut else haut
        hausse = C[i] >= bas if hausse else C[i] > haut
        st[i] = bas if hausse else np.nan                  # ligne utile a l'achat seulement
    if n > 2:                                              # SAR parabolique
        up, ep, af, s = True, H[0], 0.02, L_[0]
        for i in range(1, n):
            s = s + af * (ep - s)
            if up:
                s = min(s, L_[i - 1], L_[max(0, i - 2)])
                if L_[i] < s:
                    up, s, ep, af = False, ep, L_[i], 0.02
                elif H[i] > ep:
                    ep, af = H[i], min(0.2, af + 0.02)
            else:
                s = max(s, H[i - 1], H[max(0, i - 2)])
                if H[i] > s:
                    up, s, ep, af = True, ep, H[i], 0.02
                elif L_[i] < ep:
                    ep, af = L_[i], min(0.2, af + 0.02)
            sar[i] = s if up else np.nan
    r["supertrend"], r["sar"] = st, sar
    return r


# ------------------------------------------------------------ A. reaction
def reaction(H4, L4, C4, niv, dessus, u):
    """1 = le prix repart dans l'autre sens, 0 = il traverse, nan = jamais touche.
    Tableaux : une ligne par cas, les bougies de 4 h qui suivent en colonnes."""
    touche = (H4[:, :ATTENTE] >= niv[:, None]) if dessus else (L4[:, :ATTENTE] <= niv[:, None])
    q = np.where(touche.any(1), touche.argmax(1), -1)
    col = np.arange(H4.shape[1])[None, :]
    apres = (col > q[:, None]) & (col <= q[:, None] + REACTION)
    haut, bas = niv + u, niv - u
    c0 = C4[np.arange(len(q)), np.maximum(q, 0)]
    with np.errstate(invalid="ignore"):
        a = apres & (H4 >= haut[:, None])
        z = apres & (L4 <= bas[:, None])
    ja, jz = np.where(a.any(1), a.argmax(1), 999), np.where(z.any(1), z.argmax(1), 999)
    monte = np.where(ja < jz, 1.0, np.where(jz < ja, 0.0, 0.5))
    monte = np.where(c0 >= haut, 1.0, np.where(c0 <= bas, 0.0, monte))
    r = 1 - monte if dessus else monte
    return np.where((q < 0) | ~np.isfinite(niv), np.nan, r)


# ------------------------------------------------------------ B. sorties
def sortir(plan, x, ind, i, sup, res, n_max):
    """Achat a l'ouverture du jour i. Stop et objectif touches le meme jour : stop.
    Renvoie (rendement brut, jour de sortie, stop touche) ou None si le trade est refuse."""
    o, h, l, c = x["o"], x["h"], x["l"], x["c"]
    p, atr, n = o[i], ind["atr"][i - 1], len(c)
    d2 = float(np.clip(2 * atr / p, 0.05, 0.25))
    stop, cible, part, ligne, duree = p * (1 - d2), np.inf, 1.0, None, 10
    if plan == "petit":
        stop, cible = p - atr, p + atr
    elif plan == "moyen":
        cible, duree = p * (1 + 2 * d2), DUREE_LONGUE
    elif plan in ("zones", "partiel"):
        if not (np.isfinite(sup) and np.isfinite(res)):
            return None
        stop, cible = sup - 0.25 * atr, res - 0.1 * atr       # sous le support, avant la resistance
        if not (0.02 * p <= p - stop <= 0.25 * p) or cible - p < GAIN_RISQUE_MIN * (p - stop):
            return None
        duree = DUREE_LONGUE
        if plan == "partiel":
            part, ligne = 0.5, ind["chandelier"]
    elif plan != "ref":
        ligne, duree = ind[plan], DUREE_LONGUE
        y = ligne[i - 1]
        if np.isfinite(y) and 0.02 * p <= p - y <= 0.25 * p:
            stop = y
    reste, gagne = 1.0, 0.0
    fin = min(i + duree, n_max)
    for j in range(i, min(fin, n)):
        if l[j] <= stop:
            return gagne + reste * (min(stop, o[j]) / p - 1), j, True
        if h[j] >= cible:
            gagne += min(part, reste) * (max(cible, o[j]) / p - 1)
            reste -= part
            cible = np.inf
            if reste <= 1e-9:
                return gagne, j, False
        if ligne is not None and np.isfinite(ligne[j]) and ligne[j] < c[j] and (part == 1.0 or reste < 1.0):
            stop = max(stop, ligne[j])
    if fin < n:
        return gagne + reste * (o[fin] / p - 1), fin, False
    return gagne + reste * (c[n - 1] * 0.98 / p - 1), n - 1, False


# ------------------------------------------------------------ par token
def traiter(tok, k, rng):
    xj = E.journalier(tok)
    if len(xj) <= E.AGE_MIN + 15 or (np.diff(xj.index) != 1).sum() > 5:
        return None
    xj = xj.reindex(range(xj.index[0], xj.index[-1] + 1))
    xj[["o", "h", "l", "c"]] = xj[["o", "h", "l", "c"]].ffill()
    x = {q: xj[q].fillna(0).to_numpy(dtype=float) for q in "ohlcv"}
    x["g"], x["jour"] = xj["g"].fillna(0).to_numpy(dtype=int), xj.index.to_numpy()
    n, ind, sc = len(xj), supports_calcules(x), sommets_creux(x["h"], x["l"])
    dernier = int(b.COUPURE // E.JOUR) - 1
    retire = x["jour"][-1] < dernier - 2
    pts = [d for d in range(E.AGE_MIN, n - 2) if x["g"][d] > 0 and (x["jour"][d] + k) % PAS_ZONE == 0
           and np.isfinite(ind["atr"][d])]
    zones, trades = [], []
    if not pts:
        return zones, trades
    niv = [niveaux(x, ind, d, sc) for d in pts]
    D, prix, atr = np.array(pts), x["c"][pts], ind["atr"][pts]
    # bougies de 4 h qui suivent chaque cloture
    t0 = (x["jour"][D] + 1) * E.JOUR
    q0 = np.searchsorted(tok.t, t0)
    T = ATTENTE + REACTION
    idx = q0[:, None] + np.arange(T)[None, :]
    plein = idx[:, -1] < len(tok.t)
    s = np.minimum(idx, len(tok.t) - 1)
    H4, L4, C4 = tok.h[s], tok.l[s], tok.c[s]
    u = DEMI * atr
    for nom in OUTILS:
        paires = np.array([proche(y[nom], p, a) for y, p, a in zip(niv, prix, atr)])
        for dessus in (True, False):
            z = paires[:, 0 if dessus else 1]
            # factice : meme jour, meme token, distance changee de 10 a 35 % en plus ou en moins
            f = 1 + rng.choice([-1, 1], len(z)) * rng.uniform(0.10, 0.35, len(z))
            faux = prix + (z - prix) * f
            ok = plein & np.isfinite(z)
            if ok.any():
                zones.append(pd.DataFrame({
                    "jour": x["jour"][D][ok], "outil": nom, "dessus": dessus,
                    "vrai": reaction(H4[ok], L4[ok], C4[ok], z[ok], dessus, u[ok]),
                    "faux": reaction(H4[ok], L4[ok], C4[ok], faux[ok], dessus, u[ok])}))
    limite = n if retire else n - 1
    for q, d in enumerate(pts):
        if (x["jour"][d] + k) % (PAS_ZONE * PAS_ACHAT // 3) or x["jour"][d] + DUREE_LONGUE + 2 > dernier:
            continue
        res, sup = proche(niv[q]["sr"], prix[q], atr[q])
        for plan in PLANS:
            y = sortir(plan, x, ind, d + 1, sup, res, limite if not retire else 10 ** 9)
            if y:
                trades.append((x["jour"][d], k, plan, x["g"][d], y[0], x["jour"][y[1]] - x["jour"][d + 1] + 1, y[2]))
    return zones, trades


def resume_zone(z):
    """Part des touches ou le prix repart, vraie zone contre niveau factice."""
    v, f = z[z["vrai"].notna()], z[z["faux"].notna()]
    s = v.groupby("jour")["vrai"].mean() - f.groupby("jour")["faux"].mean()
    return len(v), v["vrai"].mean() * 100, f["faux"].mean() * 100, E.stat_t(s)


def lancer(progres=print, donnees=None):
    if donnees is None:
        def suite(*a):
            m = a[0].split(" ")[2].split("/") if "/" in a[0] else (0, 1)
            progres(0.02 + 0.48 * int(m[0]) / int(m[1]), a[0])
        info = b.charger(suite)
        if len(info["echecs"]) > 0.02 * info["paires"]:
            raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance.")
        donnees = info["tokens"]
    rng, Z, T = np.random.default_rng(11), [], []
    for k, tok in enumerate(donnees):
        if (tok.groupe > 0).any():
            r = traiter(tok, k, rng)
            if r:
                Z += r[0]
                T += r[1]
        if k % 10 == 0:
            progres(0.50 + 0.35 * k / len(donnees), f"Zones et sorties : {k} tokens sur {len(donnees)}")
    Z = pd.concat(Z, ignore_index=True)
    T = pd.DataFrame(T, columns=["jour", "token", "plan", "groupe", "brut", "duree", "stop"])
    per = {"2020-2023": (0, COUPE - 32), "2024-2025": (COUPE, 10 ** 9)}
    L = [f"ETAPE 2 - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "Zones et sorties, aucune strategie. 12 derniers mois non utilises.", "",
         "A. ZONES : % des touches ou le prix repart dans l'autre sens, vraie zone contre factice",
         f"(t >= {T_DEC} puis >= {T_CONF}, et vraie zone meilleure)"]
    lz = []
    for nom, titre in OUTILS.items():
        for dessus in (True, False):
            z = Z[(Z["outil"] == nom) & (Z["dessus"] == dessus)]
            m = [resume_zone(z[(z["jour"] >= a) & (z["jour"] < f)]) for a, f in per.values()]
            v = "ZONE REELLE" if m[0][3] >= T_DEC and m[1][3] >= T_CONF else \
                "NON CONFIRMEE" if m[0][3] >= T_DEC else "PAS MIEUX QU'UN NIVEAU AU HASARD"
            sens = "resistance" if dessus else "support"
            lz.append({"Outil": titre, "Sens": sens, "Verdict": v,
                       "Ecart 2020-2023": m[0][1] - m[0][2], "Ecart 2024-2025": m[1][1] - m[1][2]})
            L.append(f"{titre}, {sens} : {v} | " + " | ".join(
                f"{p} {x[1]:.1f} contre {x[2]:.1f} (t {x[3]:+.1f}, {x[0]} touches)" for p, x in zip(per, m)))
    # --- B
    progres(0.87, "Comparaison des sorties")
    cout = T["groupe"].map(b.COUT).astype(float) + b.F0
    T["net"] = T["brut"] - 2 * cout - T["stop"] * T["groupe"].map(b.COUT_STOP).astype(float)
    ref = T[T["plan"] == "ref"].set_index(["jour", "token"])["net"]
    T["ecart"] = T["net"] - ref.reindex(pd.MultiIndex.from_frame(T[["jour", "token"]])).to_numpy()
    L += ["", "B. SORTIES, sur les memes achats pris sans selection (net de frais 0.10 %)",
          "ecart = difference avec la reference sur les memes trades"]
    lp = []
    for plan, titre in PLANS.items():
        e = []
        for p, (a, f) in per.items():
            y = T[(T["plan"] == plan) & (T["jour"] >= a) & (T["jour"] < f)]
            g = y["net"]
            perte = -g[g < 0].sum()
            e.append({"n": len(y), "net": g.mean(), "gagnants": (g > 0).mean(), "pf": g[g > 0].sum() / perte if perte else 0.0,
                      "duree": y["duree"].mean(), "g15": (g >= .15).mean(), "ecart": y["ecart"].mean(),
                      "t": E.stat_t(y.groupby("jour")["ecart"].mean()), "gm": g[g > 0].mean(), "pm": g[g <= 0].mean()})
        v = "REFERENCE" if plan == "ref" else "MEILLEURE" if e[0]["ecart"] > 0 and e[0]["t"] >= 2.8 and \
            e[1]["ecart"] > 0 and e[1]["t"] >= T_CONF else "PAS NETTEMENT MEILLEURE"
        lp.append({"Sortie": titre, "Verdict": v, "Net 2020-2023": e[0]["net"] * 100, "Net 2024-2025": e[1]["net"] * 100,
                   "Gagnants": e[1]["gagnants"] * 100, "Duree (j)": e[1]["duree"]})
        L.append(f"{titre} : {v}")
        for p, m in zip(per, e):
            L.append(f"  {p} : {m['n']} trades | net {m['net']:+.2%} | gagnants {m['gagnants']:.0%} "
                     f"({m['gm']:+.1%} / {m['pm']:+.1%}) | PF {m['pf']:.2f} | {m['duree']:.1f} j | "
                     f"+15 % ou plus : {m['g15']:.1%} | ecart {m['ecart']:+.2%} (t {m['t']:+.1f})")
    # --- C
    progres(0.92, "Indicateurs a 10 jours")
    P = E.panneau(donnees, {}, lambda f, m: progres(0.92, m))
    L += ["", "C. INDICATEURS DE L'ETAPE 1 : net de frais a 3 et 10 jours (decouverte puis confirmation)"]
    for nom in ("atr", "boll_larg", "di", "mfi"):
        m = [E.mesurer(P[(P["jour"] >= a) & (P["jour"] < f)], nom) for a, f in per.values()]
        L.append(f"{E.INDICATEURS[nom]} : " + " | ".join(
            f"{H} j valeurs basses {m[0][H]['bas_net']:+.2%} puis {m[1][H]['bas_net']:+.2%}, "
            f"hautes {m[0][H]['haut_net']:+.2%} puis {m[1][H]['haut_net']:+.2%}" for H in (3, 10)))
    reelles = [f"{x['Outil']} ({x['Sens']})" for x in lz if x["Verdict"] == "ZONE REELLE"]
    meilleures = [x["Sortie"] for x in lp if x["Verdict"] == "MEILLEURE"]
    L[2:2] = [f"Zones reelles : {', '.join(reelles) or 'AUCUNE'}",
              f"Sorties nettement meilleures que la reference : {', '.join(meilleures) or 'AUCUNE'}"]
    return {"texte": "\n".join(L), "zones": pd.DataFrame(lz), "sorties": pd.DataFrame(lp),
            "reelles": reelles, "meilleures": meilleures}
