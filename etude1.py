"""
ETAPE 1 - MESURER. Plan fige le 20/12/2026, avant tout resultat.

Aucune strategie ici. Pour chaque indicateur, calcule chaque jour sur tous les tokens
assez liquides : que fait le prix ensuite ?
  - rendement 1, 3 et 10 jours apres ;
  - plus forte hausse et plus forte baisse atteintes en 10 jours, par tranches de 5 % ;
  - laquelle des deux arrive en premier.
Decouverte : 2020-2023. Confirmation : 2024 au 19/12/2025. 12 derniers mois intouches.
Achat suppose a l'ouverture du lendemain. Reglages standards des manuels, aucun ajuste.
"""
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import backtest as b
import carburant as K

VERSION = "etude1-v1"
JOUR = 86400
HORIZONS = (1, 3, 10)
BORNES = (5, 10, 15, 20, 25, 30)
TRANCHES = ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", ">30"]
DEBUT_CONF = pd.Timestamp("2024-01-01", tz="UTC").timestamp()
AGE_MIN = 120
MIN_TOKENS = 20                    # par jour, pour comparer les tokens entre eux
BLOC = 28                          # jours : unite de mesure de l'incertitude
T_DECOUVERTE, T_CONFIRMATION = 3.5, 2.0   # 3.5 tient compte des 45 mesures essayees

INDICATEURS = {
    "rsi": "RSI 14", "macd": "MACD 12/26/9", "boll_pos": "Bollinger 20/2 : position",
    "boll_larg": "Bollinger 20/2 : largeur", "adx": "ADX 14 : force", "di": "ADX 14 : direction",
    "atr": "ATR 14", "stoch": "Stochastique 14/3", "cci": "CCI 20", "mfi": "MFI 14",
    "obv": "OBV 20 jours", "ichimoku": "Ichimoku : ecart au nuage", "mm50": "Moyenne mobile 50",
    "volume": "Volume relatif 20 jours", "prime": "Prime des contrats, 3 jours"}


def journalier(tok):
    """Bougies de 4 h -> jours UTC complets (6 bougies)."""
    j = (tok.t // JOUR).astype(int)
    g = pd.DataFrame({"j": j, "o": tok.o, "h": tok.h, "l": tok.l, "c": tok.c,
                      "v": tok.x["vol24"].to_numpy(dtype=float), "g": tok.groupe}).groupby("j")
    x = g.agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"),
              v=("v", "last"), g=("g", "last"), n=("o", "size"))
    return x[x["n"] == 6].drop(columns="n")       # vol24 de la derniere bougie = volume du jour


def lissage(x, n):
    return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()     # lissage de Wilder


def indicateurs(x):
    """Tout est connu a la cloture du jour. Valeurs comparables d'un token a l'autre."""
    c, h, l, v = x["c"], x["h"], x["l"], x["v"]
    r = pd.DataFrame(index=x.index)
    dc = c.diff()
    hausse, baisse = lissage(dc.clip(lower=0), 14), lissage(-dc.clip(upper=0), 14)
    r["rsi"] = 100 * hausse / (hausse + baisse)
    macd = c.ewm(span=12, adjust=False, min_periods=26).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    r["macd"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    m, e = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    r["boll_pos"], r["boll_larg"] = (c - m + 2 * e) / (4 * e), 4 * e / m
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = lissage(tr, 14)
    up, dn = h.diff(), -l.diff()
    dip = 100 * lissage(up.where((up > dn) & (up > 0), 0.0), 14) / atr
    dim = 100 * lissage(dn.where((dn > up) & (dn > 0), 0.0), 14) / atr
    r["adx"] = lissage(100 * (dip - dim).abs() / (dip + dim), 14)
    r["di"], r["atr"] = dip - dim, atr / c
    bas, haut = l.rolling(14).min(), h.rolling(14).max()
    r["stoch"] = (100 * (c - bas) / (haut - bas)).rolling(3).mean()
    tp = (h + l + c) / 3
    mt = tp.rolling(20).mean()
    ecart = tp.rolling(20).apply(lambda a: np.abs(a - a.mean()).mean(), raw=True)
    r["cci"] = (tp - mt) / (0.015 * ecart)
    flux, dt = tp * v, tp.diff()
    pos, neg = flux.where(dt > 0, 0.0).rolling(14).sum(), flux.where(dt < 0, 0.0).rolling(14).sum()
    r["mfi"] = 100 * pos / (pos + neg)
    r["obv"] = (np.sign(dc) * v).rolling(20).sum() / v.rolling(20).sum()
    milieu = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    nuage = ((milieu(9) + milieu(26)) / 2 + milieu(52)) / 2
    r["ichimoku"] = c / nuage.shift(26) - 1
    r["mm50"] = c / c.rolling(50).mean() - 1
    r["volume"] = v / v.rolling(20).mean().shift(1)
    return r


def suites(x, fin_periode):
    """Ce qui arrive APRES : achat a l'ouverture du lendemain."""
    n, o, h, l, c = len(x), *(x[k].to_numpy() for k in "ohlc")
    retire = x.index[-1] < fin_periode - 2          # token retire de la cote avant la fin
    entree = np.r_[o[1:], np.nan]
    r = {}
    for H in HORIZONS:
        s = np.full(n, np.nan)
        s[:max(0, n - 1 - H)] = o[1 + H:]
        if retire:
            s[max(0, n - 1 - H):n - 1] = c[-1] * 0.98
        r[f"r{H}"] = s / entree - 1
    P = 10
    hh = np.r_[h[1:], np.full(P, np.nan)]
    ll = np.r_[l[1:], np.full(P, np.nan)]
    vh = np.lib.stride_tricks.sliding_window_view(hh, P)[:n]
    vl = np.lib.stride_tricks.sliding_window_view(ll, P)[:n]
    complet = np.isfinite(vh).all(1) | retire
    with np.errstate(all="ignore"):
        eh, el = vh / entree[:, None] - 1, vl / entree[:, None] - 1
        ok = complet & np.isfinite(entree)
        r["hausse"] = np.where(ok, np.nanmax(np.where(np.isfinite(eh), eh, -1), axis=1), np.nan)
        r["baisse"] = np.where(ok, -np.nanmin(np.where(np.isfinite(el), el, 1), axis=1), np.nan)
        for q in BORNES:
            a, z = eh >= q / 100, el <= -q / 100
            ja = np.where(a.any(1), a.argmax(1), 99)
            jz = np.where(z.any(1), z.argmax(1), 99)     # meme jour : on compte la baisse
            r[f"p{q}"] = np.where(~ok | ((ja == 99) & (jz == 99)), np.nan, (ja < jz).astype(float))
    return pd.DataFrame(r, index=x.index)


def panneau(tokens, primes, progres):
    fin, morceaux = int(b.COUPURE // JOUR) - 1, []
    for k, tok in enumerate(tokens):
        x = journalier(tok)
        if len(x) <= AGE_MIN or (np.diff(x.index) != 1).sum() > 5:
            continue
        x = x.reindex(range(x.index[0], x.index[-1] + 1))
        x[["o", "h", "l", "c"]] = x[["o", "h", "l", "c"]].ffill()
        x["v"], x["g"] = x["v"].fillna(0.0), x["g"].fillna(0)
        y = pd.concat([indicateurs(x), suites(x, fin)], axis=1)
        p = primes.get(tok.paire)
        y["prime"] = np.nan
        if p is not None:
            q = pd.Series(p, index=np.arange(len(p)) + K.J0).rolling(3).mean()
            y["prime"] = q.reindex(y.index).to_numpy()
        y["groupe"], y["token"], y["jour"] = x["g"].to_numpy(), k, x.index
        garde = (np.arange(len(y)) >= AGE_MIN) & (x["g"] > 0).to_numpy()
        y = y[garde].replace([np.inf, -np.inf], np.nan)
        if len(y):
            morceaux.append(y.astype({q: "float32" for q in y.columns if q not in ("token", "jour")}))
        if k % 50 == 0:
            progres(0.80 + 0.08 * k / len(tokens), f"Calcul des indicateurs ({k} tokens)")
    P = pd.concat(morceaux, ignore_index=True)
    return P[P.groupby("jour")["token"].transform("size") >= MIN_TOKENS].reset_index(drop=True)


def stat_t(serie):
    """t de Student sur des moyennes de 28 jours : les jours voisins ne sont pas independants."""
    s = serie.dropna()
    if len(s) < 3 * BLOC:
        return 0.0
    m = s.groupby((s.index - s.index[0]) // BLOC).mean()
    return float(m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))) if len(m) > 2 and m.std() > 0 else 0.0


def mesurer(P, nom):
    """Lien entre le classement des tokens selon l'indicateur et leur rendement ensuite."""
    d = P[["jour", "groupe", nom] + [f"r{H}" for H in HORIZONS]].dropna(subset=[nom])
    nb = d.groupby("jour")[nom].transform("size")
    d = d[nb >= MIN_TOKENS]
    rang = d.groupby("jour")[nom].rank(pct=True)
    cout = 2 * (b.F0 + d["groupe"].map(b.COUT).astype(float))
    res = {}
    for H in HORIZONS:
        y = d[f"r{H}"]
        ok = y.notna()
        ry = y[ok].groupby(d.loc[ok, "jour"]).rank(pct=True)
        a = rang[ok] - rang[ok].groupby(d.loc[ok, "jour"]).transform("mean")
        z = ry - ry.groupby(d.loc[ok, "jour"]).transform("mean")
        g = d.loc[ok, "jour"]
        ic = (a * z).groupby(g).sum() / np.sqrt((a * a).groupby(g).sum() * (z * z).groupby(g).sum())
        exces = y[ok] - y[ok].groupby(g).transform("mean")
        haut, bas = rang[ok] > 0.8, rang[ok] <= 0.2
        res[H] = {"ic": float(ic.mean()), "t": stat_t(ic),
                  "haut": float(exces[haut].mean()), "bas": float(exces[bas].mean()),
                  "haut_net": float((y[ok] - cout[ok])[haut].mean()),
                  "bas_net": float((y[ok] - cout[ok])[bas].mean())}
    return res


def tranches(x):
    """Repartition en % : hausses puis baisses, et part ou la hausse arrive d'abord."""
    x = x[x["hausse"].notna()]
    if not len(x):
        return np.zeros(7), np.zeros(7), np.zeros(6)
    b_ = np.r_[-np.inf, np.array(BORNES) / 100, np.inf]
    h = np.histogram(x["hausse"], b_)[0] / len(x) * 100
    l = np.histogram(x["baisse"], b_)[0] / len(x) * 100
    return h, l, np.array([x[f"p{q}"].mean() * 100 for q in BORNES])


def charger_primes(tokens, progres):
    noms = K.contrats()
    cache = os.path.join(tempfile.gettempdir(), "prime_carburant.pkl")
    primes = pd.read_pickle(cache) if os.path.exists(cache) else {}
    reste = sorted({t.paire for t in tokens if t.paire in noms and (t.groupe > 0).any()} - set(primes))
    echecs = 0
    with ThreadPoolExecutor(12) as ex:
        fut = {ex.submit(K.lire_prime, noms[p]): p for p in reste}
        for n, f in enumerate(as_completed(fut), 1):
            try:
                primes[fut[f]] = f.result()
            except Exception:
                echecs += 1
            if n % 5 == 0 or n == len(fut):
                progres(0.45 + 0.35 * n / len(fut), f"Prime des contrats : {n} sur {len(fut)}")
    if echecs > 0.02 * max(len(reste), 1):
        raise RuntimeError(f"ARRET : {echecs} contrats non telecharges. Relance le test.")
    pd.to_pickle(primes, cache)
    return primes


def verdict(dec, conf):
    """Meilleur horizon en decouverte, puis verification sur la confirmation."""
    H = max(HORIZONS, key=lambda q: abs(dec[q]["t"]))
    t1, t2 = dec[H]["t"], conf[H]["t"]
    if abs(t1) < T_DECOUVERTE:
        return "SANS EFFET CLAIR", H, ""
    if t1 * t2 <= 0 or abs(t2) < T_CONFIRMATION:
        return "NON CONFIRME", H, ""
    cote = "haut" if t1 > 0 else "bas"
    net = min(dec[H][cote + "_net"], conf[H][cote + "_net"])
    return ("UTILE A L'ACHAT" if net > 0 else "INFORMATIF (ne couvre pas les frais)"), H, cote


def lancer(progres=print, donnees=None):
    if donnees:
        tokens, primes = donnees
    else:
        def suite(*a):
            m = a[0].split(" ")[2].split("/") if "/" in a[0] else (0, 1)
            progres(0.02 + 0.43 * int(m[0]) / int(m[1]), a[0])
        info = b.charger(suite)
        if len(info["echecs"]) > 0.02 * info["paires"]:
            raise RuntimeError(f"ARRET : {len(info['echecs'])} paires non telechargees. Relance.")
        tokens = info["tokens"]
        primes = charger_primes(tokens, progres)
    P = panneau(tokens, primes, progres)
    del tokens
    coupe = int(DEBUT_CONF // JOUR)
    per = {"2020-2023": P[P["jour"] < coupe - 11], "2024-2025": P[P["jour"] >= coupe]}
    L = [f"ETAPE 1 - {VERSION} - calcule le {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC",
         "Mesures seulement, aucune strategie. 12 derniers mois non utilises."]
    for n, x in per.items():
        L.append(f"{n} : {len(x)} observations, {x['token'].nunique()} tokens, {x['jour'].nunique()} jours")
    base, detail, lignes = {}, [], []
    f = lambda v: " ".join(f"{a:.0f}" for a in v)
    L += ["", "TOUS LES TOKENS, en 10 jours (% des cas par tranche)", "Tranches : " + " | ".join(TRANCHES)]
    for n, x in per.items():
        base[n] = tranches(x)
        h, l, d1 = base[n]
        L += [f"{n} hausse : {f(h)}", f"{n} baisse : {f(l)}",
              f"{n} hausse en premier a 5/10/15/20/25/30 % : {f(d1)}",
              f"{n} rendement moyen 1/3/10 j : " + " ".join(f"{x[f'r{H}'].mean():+.2%}" for H in HORIZONS)]
        detail += [{"indicateur": "tous", "valeur": "toutes", "periode": n, "tranche": t,
                    "hausse": a, "baisse": z} for t, a, z in zip(TRANCHES, h, l)]
    L += ["", f"INDICATEURS : t = solidite du lien (decouverte >= {T_DECOUVERTE}, confirmation >= "
              f"{T_CONFIRMATION}, meme signe)"]
    for k, (nom, titre) in enumerate(INDICATEURS.items()):
        progres(0.88 + 0.12 * k / len(INDICATEURS), f"Mesure : {titre}")
        m = {n: mesurer(x, nom) for n, x in per.items()}
        dec, conf = m.values()
        v, H, cote = verdict(dec, conf)
        L += ["", f"{titre} : {v}",
              "  t decouverte 1/3/10 j : " + " ".join(f"{dec[q]['t']:+.1f}" for q in HORIZONS)
              + " | confirmation : " + " ".join(f"{conf[q]['t']:+.1f}" for q in HORIZONS),
              f"  a {H} j, valeurs hautes : " + " puis ".join(f"{x[H]['haut']:+.2%}" for x in (dec, conf))
              + " | valeurs basses : " + " puis ".join(f"{x[H]['bas']:+.2%}" for x in (dec, conf))
              + " (ecart a la moyenne)",
              "  net de frais, hautes : " + " puis ".join(f"{x[H]['haut_net']:+.2%}" for x in (dec, conf))
              + " | basses : " + " puis ".join(f"{x[H]['bas_net']:+.2%}" for x in (dec, conf))]
        for n, x in per.items():
            y = x[x[nom].notna()]
            r = y.groupby("jour")[nom].rank(pct=True)
            for lib, sel in (("hautes", r > 0.8), ("basses", r <= 0.2)):
                h, l, d1 = tranches(y[sel])
                L.append(f"  {n} {lib} : hausse {f(h)} | baisse {f(l)} | hausse d'abord {f(d1)}")
                detail += [{"indicateur": titre, "valeur": lib, "periode": n, "tranche": t,
                            "hausse": a, "baisse": z} for t, a, z in zip(TRANCHES, h, l)]
        lignes.append({"Indicateur": titre, "Verdict": v, "Horizon (j)": H,
                       "t 2020-2023": round(dec[H]["t"], 1), "t 2024-2025": round(conf[H]["t"], 1),
                       "Cote favorable": {"haut": "valeurs hautes", "bas": "valeurs basses", "": "-"}[cote]})
    utiles = [x["Indicateur"] for x in lignes if x["Verdict"].startswith("UTILE")]
    infos = [x["Indicateur"] for x in lignes if x["Verdict"].startswith("INFORMATIF")]
    i = 2 + len(per)
    L[i:i] = [f"Utiles a l'achat : {', '.join(utiles) or 'AUCUN'}",
              f"Informatifs : {', '.join(infos) or 'AUCUN'}"]
    return {"texte": "\n".join(L), "lignes": pd.DataFrame(lignes), "detail": pd.DataFrame(detail),
            "utiles": utiles, "informatifs": infos}
