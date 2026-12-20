"""
PHASE 1 - DONNEES : acces, couverture, groupes.

Ce fichier est le moteur. Il ne passe aucun ordre, ne demande aucune cle
d'exchange et ne calcule aucun signal d'achat.

Il repond a 4 questions :
  1. Quelles sources gratuites repondent depuis CET hebergement ?
  2. Sur le top 500, combien de tokens sont reellement utilisables ?
  3. Comment se repartissent-ils en groupes 1, 2 et 3 ?
  4. Les tokens disparus sont-ils recuperables pour un backtest honnete ?

Utilisation : par app.py (Streamlit), ou seul dans une cellule Google Colab.
"""
import io
import re
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests

VERSION = "phase1-v2-frais-0.10"

# =====================================================================
# REGLAGES - ecrits AVANT d'avoir vu les resultats. Ne pas les modifier
# pour "faire passer" la phase : tout changement doit etre declare.
# =====================================================================
TAILLE_TOP = 500
AGE_MIN_JOURS = 120          # en dessous : token "trop recent"
ECART_PRIX_MAX = 0.10        # au-dela : meme sigle mais autre token
VOLATILITE_STABLE = 0.004    # variation quotidienne typique d'un token a prix fixe
BOUGIES = 200                # bougies telechargees par token et par duree

# (volume 24h minimum en $, spread maximum, profondeur minimum en $ a 1 %)
# mesures sur la plateforme ou l'achat aurait lieu, pas sur le marche mondial
SEUILS = {
    1: (2_000_000, 0.0010, 100_000),
    2: (250_000, 0.0030, 20_000),
    3: (50_000, 0.0080, 5_000),
}

# Frais par ordre (achat OU vente) : hypothese fixee par le client le 20/12/2026.
# Tarifs standard releves sur le web, decembre 2026, pour memoire :
# Bitvavo 0.25 %, OKX 0.35 % (0.10 % avec X-Perps active), Kraken 0.80 %.
FRAIS = {"Bitvavo": 0.0010, "OKX Europe": 0.0010, "Kraken": 0.0010}

# Conditions de reussite de la phase 1
MIN_GROUPE_1 = 15
MIN_GROUPES_2_3 = 30
MIN_BOUGIES_OK = 0.95
MIN_DISPARUS = 50
DUREE_MAX_S = 600

BINANCE = "https://data-api.binance.vision"
ARCHIVE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
ARCHIVE_FICHIERS = "https://data.binance.vision"
OKX = "https://eea.okx.com"
KRAKEN = "https://api.kraken.com"
BITVAVO = "https://api.bitvavo.com"
COINGECKO = "https://api.coingecko.com"
COINPAPRIKA = "https://api.coinpaprika.com"

COTATIONS = ("USDC", "EUR", "USD")
DUREES = {"4h": 4 * 3600, "1d": 24 * 3600}


# =====================================================================
# ACCES RESEAU : une vitesse maximale par site, reessais limites
# =====================================================================
class ErreurSource(Exception):
    pass


_verrou = threading.Lock()
_prochain = {}
_local = threading.local()
INTERVALLE = {BINANCE: 0.05, ARCHIVE: 0.05, ARCHIVE_FICHIERS: 0.1, OKX: 0.11,
              KRAKEN: 1.1, BITVAVO: 0.1, COINGECKO: 13.0, COINPAPRIKA: 1.0}


def _attendre(site, pause):
    with _verrou:
        t = max(time.time(), _prochain.get(site, 0.0))
        _prochain[site] = t + pause
    time.sleep(max(0.0, t - time.time()))


def telecharger(site, chemin, params=None, entetes=None, essais=3, pause=None,
                binaire=False):
    """Renvoie le JSON (ou les octets). Leve ErreurSource si ca echoue."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    derniere = "inconnue"
    for n in range(essais):
        _attendre(site, INTERVALLE[site] if pause is None else pause)
        try:
            r = _local.session.get(site + chemin, params=params,
                                   headers=entetes, timeout=20)
        except requests.RequestException as e:
            derniere = type(e).__name__
            time.sleep(1 + n)
            continue
        if r.status_code == 200:
            if binaire:
                return r.content
            try:
                return r.json()
            except ValueError:
                raise ErreurSource("reponse illisible")
        derniere = f"HTTP {r.status_code}"
        if r.status_code in (429, 418) or r.status_code >= 500:
            if n < essais - 1:
                try:
                    attente = float(r.headers.get("Retry-After", 0))
                except ValueError:
                    attente = 0
                attente = attente or (25 if site == COINGECKO else 3 * (n + 1))
                time.sleep(min(attente, 60))
            continue
        break          # 403, 404, 451... : reessayer ne sert a rien
    raise ErreurSource(derniere)


def nombre(x):
    try:
        v = float(x)
        return v if v == v else 0.0
    except (TypeError, ValueError):
        return 0.0


# =====================================================================
# 1. CLASSEMENT DU TOP 500 ET EXCLUSIONS
# =====================================================================
CATEGORIES = {"stablecoins": "stablecoin", "wrapped-tokens": "indexe",
              "liquid-staking-tokens": "indexe", "tokenized-gold": "indexe"}

MOTIFS = [
    ("stablecoin", r"stablecoin|\busd\b|\busd[a-z0-9]?\b|us dollar|\beuro?\b coin|\bdai\b"),
    ("indexe", r"wrapped|bridged|\bstaked\b|restaked|liquid stak|tokenized|xstock"
               r"|(?<!bitcoin )\bgold\b|\bsilver\b|treasury|treasuries|t-bill|money market|liquidity fund"
               r"|\bpegged\b|binance-peg"),
    ("a levier", r"\b[2-5]x\b|leverag|\bbull\b.*token|\bbear\b.*token"),
]
SIGLES_STABLES = {
    "USDT", "USDC", "DAI", "USDE", "FDUSD", "TUSD", "USDD", "PYUSD", "USDS",
    "USDP", "GUSD", "FRAX", "LUSD", "USD1", "USDG", "RLUSD", "EURC", "EURS",
    "EURCV", "EURI", "USD0", "GHO", "CRVUSD", "USDY", "BUIDL", "USDTB",
    "BFUSD", "SUSDE", "SUSDS", "USDF", "USDX", "EURT", "UST", "USTC", "BUSD",
}
SIGLES_INDEXES = {"PAXG", "XAUT", "WBTC", "WETH", "STETH", "WSTETH", "WEETH",
                  "CBBTC", "BETH", "WBETH", "RETH", "JITOSOL", "MSOL", "BNSOL",
                  "TBTC", "LBTC", "CBETH", "KAU", "KAG"}


def motif_exclusion(sigle, nom, identifiant, categories):
    if identifiant in categories:
        return categories[identifiant]
    if sigle in SIGLES_STABLES:
        return "stablecoin"
    if sigle in SIGLES_INDEXES:
        return "indexe"
    for motif, regle in MOTIFS:
        if re.search(regle, nom.lower()):
            return motif
    return ""


def classement(cle_coingecko=""):
    """Top 500 par capitalisation. CoinGecko d'abord, Coinpaprika en secours."""
    notes, categories = [], {}
    entetes = {"x-cg-demo-api-key": cle_coingecko} if cle_coingecko else None
    pause = 0.8 if cle_coingecko else None
    chemin = "/api/v3/coins/markets"
    try:
        lignes = []
        for page in range(1, -(-TAILLE_TOP // 250) + 1):
            lignes += telecharger(COINGECKO, chemin, {
                "vs_currency": "usd", "order": "market_cap_desc",
                "per_page": 250, "page": page}, entetes, pause=pause)
        if len(lignes) < TAILLE_TOP * 0.95:
            raise ErreurSource(f"seulement {len(lignes)} lignes")
        top = [{"id": x["id"], "sigle": (x["symbol"] or "").upper(),
                "nom": x["name"] or "", "prix": nombre(x["current_price"]),
                "capitalisation": nombre(x["market_cap"]),
                "volume_mondial": nombre(x["total_volume"])}
               for x in lignes[:TAILLE_TOP]]
        source = "CoinGecko"
        for cat, motif in CATEGORIES.items():
            try:
                for x in telecharger(COINGECKO, chemin, {
                        "vs_currency": "usd", "category": cat,
                        "per_page": 250, "page": 1}, entetes, essais=2,
                        pause=pause):
                    categories.setdefault(x["id"], motif)
            except ErreurSource as e:
                notes.append(f"Liste CoinGecko '{cat}' indisponible ({e}) : "
                             "tri fait par nom et par volatilite seulement.")
    except ErreurSource as e:
        notes.append(f"CoinGecko indisponible ({e}) : classement Coinpaprika utilise.")
        lignes = telecharger(COINPAPRIKA, "/v1/tickers")
        lignes = sorted((x for x in lignes if x.get("rank")), key=lambda x: x["rank"])
        top = [{"id": x["id"], "sigle": x["symbol"].upper(), "nom": x["name"],
                "prix": nombre(x["quotes"]["USD"]["price"]),
                "capitalisation": nombre(x["quotes"]["USD"]["market_cap"]),
                "volume_mondial": nombre(x["quotes"]["USD"]["volume_24h"])}
               for x in lignes[:TAILLE_TOP]]
        source = "Coinpaprika"
    for rang, t in enumerate(top, 1):
        t["rang"] = rang
        t["exclusion"] = motif_exclusion(t["sigle"], t["nom"], t["id"], categories)
    return {"source": source, "top": top, "notes": notes}


# =====================================================================
# 2. PLATEFORMES D'ACHAT (agreees en Europe) : prix, spread, volume
# =====================================================================
def _ligne(plateforme, paire, base, quote, achat, vente, vol_quote):
    """achat = meilleur prix acheteur (bid), vente = meilleur vendeur (ask)."""
    achat, vente = nombre(achat), nombre(vente)
    if achat <= 0 or vente <= 0 or vente < achat:
        return None
    milieu = (achat + vente) / 2
    return {"plateforme": plateforme, "paire": paire, "base": base.upper(),
            "quote": quote, "milieu": milieu, "spread": (vente - achat) / milieu,
            "volume_quote": nombre(vol_quote)}


def marche_okx():
    r = telecharger(OKX, "/api/v5/market/tickers", {"instType": "SPOT"})
    if r.get("code") != "0":
        raise ErreurSource(r.get("msg") or "reponse refusee")
    sortie = []
    for x in r["data"]:
        base, quote = x["instId"].rsplit("-", 1)
        if quote in COTATIONS:
            sortie.append(_ligne("OKX Europe", x["instId"], base, quote,
                                 x["bidPx"], x["askPx"], x["volCcy24h"]))
    return [s for s in sortie if s]


def marche_kraken():
    alias = {"XBT": "BTC", "XDG": "DOGE"}
    paires = telecharger(KRAKEN, "/0/public/AssetPairs")
    prix = telecharger(KRAKEN, "/0/public/Ticker")
    if not paires.get("result") or not prix.get("result"):
        raise ErreurSource("reponse vide")
    sortie = []
    for cle, p in paires["result"].items():
        x = prix["result"].get(cle)
        if (not x or p.get("status") != "online" or "/" not in p.get("wsname", "")
                or p.get("aclass_base", "currency") != "currency"):
            continue
        base, quote = p["wsname"].split("/")
        if quote in COTATIONS:
            sortie.append(_ligne("Kraken", cle, alias.get(base, base), quote,
                                 x["b"][0], x["a"][0],
                                 nombre(x["v"][1]) * nombre(x["p"][1])))
    return [s for s in sortie if s]


def marche_bitvavo():
    sortie = []
    for x in telecharger(BITVAVO, "/v2/ticker/24h"):
        base, quote = x["market"].rsplit("-", 1)
        if quote in COTATIONS:
            sortie.append(_ligne("Bitvavo", x["market"], base, quote,
                                 x.get("bid"), x.get("ask"), x.get("volumeQuote")))
    return [s for s in sortie if s]


PLATEFORMES = {"Bitvavo": marche_bitvavo, "OKX Europe": marche_okx,
               "Kraken": marche_kraken}


def carnet(plateforme, paire):
    """Carnet d'ordres : (acheteurs, vendeurs) en listes [prix, quantite]."""
    if plateforme == "OKX Europe":
        d = telecharger(OKX, "/api/v5/market/books", {"instId": paire, "sz": 400})["data"][0]
    elif plateforme == "Kraken":
        d = list(telecharger(KRAKEN, "/0/public/Depth",
                             {"pair": paire, "count": 500})["result"].values())[0]
    else:
        d = telecharger(BITVAVO, f"/v2/{paire}/book", {"depth": 1000})
    return ([(float(x[0]), float(x[1])) for x in d["bids"]],
            [(float(x[0]), float(x[1])) for x in d["asks"]])


def profondeur_1pct(acheteurs, vendeurs):
    """Montant echangeable a moins de 1 % du prix, cote le plus faible."""
    if not acheteurs or not vendeurs:
        return 0.0
    milieu = (acheteurs[0][0] + vendeurs[0][0]) / 2
    a = sum(p * q for p, q in acheteurs if p >= milieu * 0.99)
    v = sum(p * q for p, q in vendeurs if p <= milieu * 1.01)
    return min(a, v)


# =====================================================================
# 3. BOUGIES : uniquement des bougies cloturees
# =====================================================================
def marche_binance():
    """Sert de reference de prix et d'historique, PAS de lieu d'achat."""
    r = telecharger(BINANCE, "/api/v3/exchangeInfo", {"showPermissionSets": "false"})
    prix = {x["symbol"]: nombre(x["price"])
            for x in telecharger(BINANCE, "/api/v3/ticker/price")}
    actifs, par_base = set(), {}
    for s in r["symbols"]:
        if s["status"] != "TRADING":
            continue
        actifs.add(s["symbol"])
        if s["quoteAsset"] in ("USDT", "USDC"):
            # USDT en premier : historique plus long et volume plus eleve
            par_base.setdefault(s["baseAsset"], {})[s["quoteAsset"]] = s["symbol"]
    return {"actifs": actifs, "prix": prix,
            "par_base": {b: q.get("USDT") or q["USDC"] for b, q in par_base.items()}}


def bougies(source, paire, duree, maintenant, limite=BOUGIES):
    """Tableau t, o, h, l, c, vq (volume en monnaie de cotation)."""
    pas = DUREES[duree]
    if source == "Binance":
        brut = telecharger(BINANCE, "/api/v3/klines",
                           {"symbol": paire, "interval": duree, "limit": limite})
        lignes = [(x[0] / 1000, x[1], x[2], x[3], x[4], x[7]) for x in brut]
    elif source == "OKX Europe":
        brut = telecharger(OKX, "/api/v5/market/candles",
                           {"instId": paire, "bar": {"4h": "4H", "1d": "1Dutc"}[duree],
                            "limit": limite})["data"]
        lignes = [(float(x[0]) / 1000, x[1], x[2], x[3], x[4], x[7]) for x in brut]
    elif source == "Bitvavo":
        brut = telecharger(BITVAVO, f"/v2/{paire}/candles",
                           {"interval": duree, "limit": limite})
        lignes = [(x[0] / 1000, x[1], x[2], x[3], x[4], float(x[5]) * float(x[4]))
                  for x in brut]
    else:
        r = telecharger(KRAKEN, "/0/public/OHLC", {"pair": paire, "interval": pas // 60})
        if not r.get("result"):
            raise ErreurSource("reponse vide")
        brut = [v for k, v in r["result"].items() if k != "last"][0][-limite:]
        lignes = [(x[0], x[1], x[2], x[3], x[4], float(x[6]) * float(x[5])) for x in brut]
    df = pd.DataFrame(lignes, columns=["t", "o", "h", "l", "c", "vq"]).astype(float)
    df = df.drop_duplicates("t").sort_values("t")
    return df[df["t"] + pas <= maintenant].reset_index(drop=True)


def controle_bougies(df, duree, maintenant):
    """Renvoie '' si tout va bien, sinon la raison du refus."""
    pas = DUREES[duree]
    if df.empty:
        return f"{duree} : aucune bougie"
    attendu = (maintenant // pas) * pas - pas
    if df["t"].iloc[-1] < attendu:
        return f"{duree} : donnees anciennes"
    if (df["t"].diff().dropna() != pas).any():
        return f"{duree} : bougies manquantes"
    prix_ok = (df[["o", "h", "l", "c"]] > 0).all().all()
    if not prix_ok or (df["h"] < df[["o", "c"]].max(axis=1)).any() \
            or (df["l"] > df[["o", "c"]].min(axis=1)).any():
        return f"{duree} : prix incoherents"
    return ""


def premiere_bougie(paire):
    """Date de debut de l'historique Binance d'une paire."""
    r = telecharger(BINANCE, "/api/v3/klines",
                    {"symbol": paire, "interval": "1d", "startTime": 0, "limit": 1})
    return datetime.fromtimestamp(r[0][0] / 1000, timezone.utc).strftime("%Y-%m-%d") if r else ""


# =====================================================================
# 4. TOKENS DISPARUS : archive publique Binance
# =====================================================================
def _lister_archive(prefixe):
    """Liste (dossiers, fichiers) sous un prefixe de l'archive."""
    dossiers, fichiers, marque = [], [], ""
    while True:
        p = {"delimiter": "/", "prefix": prefixe}
        if marque:
            p["marker"] = marque
        racine = ET.fromstring(telecharger(ARCHIVE, "", p, binaire=True))
        ns = racine.tag.split("}")[0] + "}" if racine.tag.startswith("{") else ""
        dossiers += [e.text for e in racine.findall(f"{ns}CommonPrefixes/{ns}Prefix")]
        fichiers += [e.text for e in racine.findall(f"{ns}Contents/{ns}Key")]
        if racine.findtext(f"{ns}IsTruncated") != "true":
            return dossiers, fichiers
        marque = racine.findtext(f"{ns}NextMarker") or (dossiers + fichiers)[-1]


def paires_archive():
    base = "data/spot/monthly/klines/"
    dossiers, _ = _lister_archive(base)
    return [d[len(base):].strip("/") for d in dossiers]


def paires_disparues(archive, actifs):
    """Paires USDT de l'archive qui ne s'echangent plus aujourd'hui."""
    sortie = []
    for p in archive:
        if not p.endswith("USDT") or p in actifs:
            continue
        base = p[:-4]
        if re.search(r"(UP|DOWN|BULL|BEAR)$", base) and base not in ("JUP", "SYRUP"):
            continue
        if base in SIGLES_STABLES | SIGLES_INDEXES | {"EUR", "GBP", "AUD"}:
            continue
        sortie.append(p)
    return sorted(sortie)


def mois_disponibles(paire):
    _, f = _lister_archive(f"data/spot/monthly/klines/{paire}/1d/")
    return sorted(x[-11:-4] for x in f if x.endswith(".zip"))


def lire_archive(paire, duree, mois):
    """Telecharge et lit un fichier mensuel de l'archive."""
    nom = f"{paire}-{duree}-{mois}"
    octets = telecharger(ARCHIVE_FICHIERS,
                         f"/data/spot/monthly/klines/{paire}/{duree}/{nom}.zip",
                         binaire=True)
    with zipfile.ZipFile(io.BytesIO(octets)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)
    df = df[[0, 1, 2, 3, 4, 7]]
    df.columns = ["t", "o", "h", "l", "c", "vq"]
    # l'archive est passee des millisecondes aux microsecondes
    df["t"] = df["t"].where(df["t"] < 1e14, df["t"] / 1000) / 1000
    return df.reset_index(drop=True)


# =====================================================================
# 5. ASSEMBLAGE
# =====================================================================
def groupe_de(volume, spread, profondeur):
    for g in (1, 2, 3):
        v, s, p = SEUILS[g]
        if volume >= v and spread <= s and profondeur >= p:
            return g
    return 0


def euro_en_dollar(offres, top):
    """Taux EUR/USD deduit du prix du BTC, pour ne dependre d'aucun autre site."""
    btc = next((t["prix"] for t in top if t["sigle"] == "BTC"), 0)
    for nom in PLATEFORMES:
        for o in offres:
            if o["plateforme"] == nom and o["base"] == "BTC" and o["quote"] == "EUR" and btc:
                taux = btc / o["milieu"]
                if 0.8 < taux < 1.6:
                    return taux
    return None


def cout_aller_retour(plateforme, spread):
    return 2 * FRAIS[plateforme] + spread


def choisir_offre(token, offres_par_base, taux_eur):
    """Offre la moins chere parmi les offres assez liquides pour un groupe."""
    candidates, sigle_vu = [], False
    for o in offres_par_base.get(token["sigle"], []):
        sigle_vu = True
        taux = taux_eur if o["quote"] == "EUR" else 1.0
        if not taux or token["prix"] <= 0:
            continue
        if abs(o["milieu"] * taux / token["prix"] - 1) > ECART_PRIX_MAX:
            continue
        candidates.append({**o, "taux": taux, "volume": o["volume_quote"] * taux,
                           "cout": cout_aller_retour(o["plateforme"], o["spread"])})
    if not candidates:
        return None, "sigle identique mais prix different" if sigle_vu else \
            "absent des plateformes europeennes testees"

    def niveau(o):      # meilleur groupe possible avant de connaitre le carnet
        return groupe_de(o["volume"], o["spread"], float("inf")) or 9
    return min(candidates, key=lambda o: (niveau(o), o["cout"])), ""


def source_bougies(token, offre, binance):
    """Binance si la paire existe et si le prix correspond, sinon la plateforme."""
    for base, facteur in ((token["sigle"], 1), ("1000" + token["sigle"], 1000),
                          ("1M" + token["sigle"], 1_000_000)):
        paire = binance["par_base"].get(base) if binance else None
        if paire:
            p = binance["prix"].get(paire, 0) / facteur
            if p and abs(p / token["prix"] - 1) <= ECART_PRIX_MAX:
                return "Binance", paire
    return offre["plateforme"], offre["paire"]


def examiner(token, offre, binance, maintenant):
    """Carnet + bougies d'un token. Ne leve jamais d'erreur."""
    s = {"erreur": "", "profondeur": 0.0, "jours": 0, "debut": "", "controle": ""}
    try:
        s["profondeur"] = profondeur_1pct(*carnet(offre["plateforme"], offre["paire"])) \
            * offre["taux"]
    except (ErreurSource, KeyError, IndexError, ValueError, TypeError) as e:
        s["erreur"] = f"carnet illisible ({e})"
        return s
    s["source"], s["paire_source"] = source_bougies(token, offre, binance)
    try:
        jour = bougies(s["source"], s["paire_source"], "1d", maintenant)
        quatre = bougies(s["source"], s["paire_source"], "4h", maintenant)
        s["jours"] = len(jour)
        s["controle"] = controle_bougies(jour, "1d", maintenant) \
            or controle_bougies(quatre, "4h", maintenant)
        if len(jour) >= 30:
            s["volatilite"] = float(jour["c"].pct_change().abs().tail(60).median())
            s["volume_median_30j"] = float(jour["vq"].tail(30).median())
        if s["source"] == "Binance":
            s["debut"] = premiere_bougie(s["paire_source"])
    except (ErreurSource, KeyError, IndexError, ValueError, TypeError) as e:
        s["erreur"] = f"bougies illisibles ({e})"
    return s


def lancer(progres=None, cle_coingecko=""):
    """Execute toute la phase 1. progres(fraction, message) est facultatif."""
    progres = progres or (lambda f, m: None)
    depart = time.time()
    sources, notes = [], []
    resultats = {}

    # --- A. sources principales, en parallele
    taches = {"Classement top 500": lambda: classement(cle_coingecko),
              "Binance (prix et historique)": marche_binance,
              "Archive Binance (tokens disparus)": paires_archive}
    taches.update(PLATEFORMES)
    progres(0.02, "Connexion aux sources (1 a 2 minutes)")

    def chrono(f):
        t = time.time()
        try:
            return f(), "", time.time() - t
        except Exception as e:                       # une source en panne ne bloque pas
            return None, f"{type(e).__name__}: {e}"[:120], time.time() - t

    with ThreadPoolExecutor(6) as ex:
        futurs = {ex.submit(chrono, f): n for n, f in taches.items()}
        for i, f in enumerate(as_completed(futurs), 1):
            n = futurs[f]
            resultats[n], err, duree = f.result()
            sources.append({"Source": n, "Etat": "OK" if not err else "ECHEC",
                            "Secondes": round(duree, 1), "Detail": err})
            progres(0.02 + 0.28 * i / len(futurs), f"{n} : {'OK' if not err else 'echec'}")

    res = {"version": VERSION, "date": datetime.now(timezone.utc), "sources": sources,
           "notes": notes, "tokens": pd.DataFrame(), "disparus": pd.DataFrame(),
           "entonnoir": [], "groupes": {1: 0, 2: 0, 3: 0}, "taux_bougies": 0.0}
    cl = resultats["Classement top 500"]
    offres = [o for p in PLATEFORMES for o in (resultats[p] or [])]
    if not cl or not offres:
        notes.append("Arret : classement ou plateformes d'achat inaccessibles.")
        return conclure(res, depart)
    notes += cl["notes"]
    res["source_classement"] = cl["source"]
    top, binance = cl["top"], resultats["Binance (prix et historique)"]
    taux = euro_en_dollar(offres, top)
    if not taux:
        notes.append("Taux EUR/USD introuvable : paires en euros ignorees.")

    # --- B. ou acheter chaque token ?
    par_base = {}
    for o in offres:
        par_base.setdefault(o["base"], []).append(o)
    a_examiner = []
    for t in top:
        t["refus"] = f"exclu : {t['exclusion']}" if t["exclusion"] else ""
        if not t["refus"]:
            offre, raison = choisir_offre(t, par_base, taux)
            # meme token, en se limitant a OKX (volume et spread seulement)
            okx, _ = choisir_offre(t, {t["sigle"]: [
                o for o in par_base.get(t["sigle"], [])
                if o["plateforme"] == "OKX Europe"]}, taux)
            t["okx_possible"] = bool(okx and groupe_de(
                okx["volume"], okx["spread"], float("inf")))
            t["refus"] = raison
            if offre:
                t.update(plateforme=offre["plateforme"], paire=offre["paire"],
                         volume_24h=offre["volume"], spread=offre["spread"],
                         cout_aller_retour=offre["cout"])
                a_examiner.append((t, offre))

    # --- C. carnet et bougies
    maintenant = time.time()
    with ThreadPoolExecutor(8) as ex:
        futurs = {ex.submit(examiner, t, o, binance, maintenant): t for t, o in a_examiner}
        for i, f in enumerate(as_completed(futurs), 1):
            futurs[f].update(f.result())
            if i % 5 == 0 or i == len(futurs):
                progres(0.30 + 0.50 * i / len(futurs), f"Tokens verifies : {i}/{len(futurs)}")

    # --- D. tri final, dans l'ordre
    liquides = bougies_ok = 0
    for t, _ in a_examiner:
        t["groupe"] = 0
        # La fiabilite se juge sur les tokens liquides : un token sans echange
        # n'a pas de bougie, ce n'est pas une panne de la source.
        if t["erreur"] or groupe_de(t["volume_24h"], t["spread"], t["profondeur"]):
            liquides += 1
            bougies_ok += not t["erreur"] and not t["controle"]
        if t["erreur"]:
            t["refus"] = t["erreur"]
        elif t["controle"]:
            t["refus"] = t["controle"]
        elif t["jours"] < AGE_MIN_JOURS:
            t["refus"] = f"trop recent ({t['jours']} jours)"
        elif t.get("volatilite", 1) < VOLATILITE_STABLE:
            t["refus"] = "exclu : prix quasi fixe"
        else:
            t["groupe"] = groupe_de(t["volume_24h"], t["spread"], t["profondeur"])
            if not t["groupe"]:
                t["refus"] = "liquidite insuffisante"

    df = pd.DataFrame(top)
    for c in ("groupe", "plateforme", "erreur", "controle"):
        if c not in df:
            df[c] = None
    df["groupe"] = df["groupe"].fillna(0).astype(int)
    res["tokens"] = df
    res["groupes"] = {g: int((df["groupe"] == g).sum()) for g in (1, 2, 3)}
    res["taux_bougies"] = bougies_ok / liquides if liquides else 0.0
    trouvables = df["plateforme"].notna()
    exclus = df["refus"].str.startswith("exclu")
    lisibles = trouvables & (df["erreur"].fillna("") == "") & (df["controle"].fillna("") == "")
    assez_vieux = lisibles & ~df["refus"].str.startswith("trop recent")
    res["entonnoir"] = [
        ("Tokens du classement", len(df)),
        ("Apres exclusions (stables, indexes, levier)", int((~df["exclusion"].astype(bool)).sum())),
        ("Trouves sur une plateforme europeenne", int(trouvables.sum())),
        ("Avec carnet et bougies fiables", int(lisibles.sum())),
        ("Assez anciens et sans prix fixe", int((assez_vieux & ~exclus).sum())),
        ("Assez liquides : UTILISABLES", int((df["groupe"] > 0).sum())),
    ]

    # --- E. tokens disparus
    archive = resultats["Archive Binance (tokens disparus)"]
    if archive and binance:
        disparues, lignes = paires_disparues(archive, binance["actifs"]), []
        with ThreadPoolExecutor(8) as ex:
            futurs = {ex.submit(chrono, lambda p=p: mois_disponibles(p)): p for p in disparues}
            for i, f in enumerate(as_completed(futurs), 1):
                mois, err, _ = f.result()
                if mois:
                    lignes.append({"paire": futurs[f], "debut": mois[0], "fin": mois[-1],
                                   "mois": len(mois)})
                if i % 10 == 0 or i == len(futurs):
                    progres(0.80 + 0.17 * i / len(futurs), f"Tokens disparus : {i}/{len(futurs)}")
        d = pd.DataFrame(lignes, columns=["paire", "debut", "fin", "mois"]).sort_values("paire")
        res["disparus"] = d
        # preuve par l'exemple : ouvrir reellement 3 fichiers 4h
        lus, testes = 0, d[d["mois"] >= 4].head(3)
        for _, x in testes.iterrows():
            contenu, err, _ = chrono(lambda x=x: lire_archive(x["paire"], "4h", x["fin"]))
            if contenu is not None and len(contenu):
                lus += 1
            else:
                notes.append(f"Fichier archive {x['paire']} {x['fin']} illisible : {err}")
        res["archive_lus"] = (lus, len(testes))
    progres(1.0, "Termine")
    return conclure(res, depart)


def conclure(res, depart):
    """Applique les conditions ecrites en haut du fichier. Aucune autre."""
    res["duree"] = time.time() - depart
    ok = {s["Source"]: s["Etat"] == "OK" for s in res["sources"]}
    g, d = res["groupes"], res["disparus"]
    recuperables = int((d["mois"] >= 4).sum()) if len(d) else 0
    lus, testes = res.get("archive_lus", (0, 0))
    res["recuperables"] = recuperables
    res["conditions"] = [
        ("Classement + Binance + au moins une plateforme d'achat accessibles",
         ok.get("Classement top 500", False)
         and ok.get("Binance (prix et historique)", False)
         and any(ok.get(p) for p in PLATEFORMES)),
        (f"Bougies fiables pour au moins {MIN_BOUGIES_OK:.0%} des tokens liquides "
         f"(mesure : {res['taux_bougies']:.0%})", res["taux_bougies"] >= MIN_BOUGIES_OK),
        (f"Groupe 1 : au moins {MIN_GROUPE_1} tokens (mesure : {g[1]})", g[1] >= MIN_GROUPE_1),
        (f"Groupes 2+3 : au moins {MIN_GROUPES_2_3} tokens (mesure : {g[2] + g[3]})",
         g[2] + g[3] >= MIN_GROUPES_2_3),
        (f"Au moins {MIN_DISPARUS} tokens disparus recuperables (mesure : {recuperables}, "
         f"fichiers ouverts : {lus}/{testes})",
         recuperables >= MIN_DISPARUS and testes > 0 and lus == testes),
        (f"Duree sous {DUREE_MAX_S // 60} minutes (mesure : {res['duree'] / 60:.1f})",
         res["duree"] <= DUREE_MAX_S),
    ]
    res["go"] = all(c for _, c in res["conditions"])
    return res


def resume(res):
    """Texte court a copier-coller pour analyse."""
    L = [f"PHASE 1 - {res['version']} - {res['date']:%Y-%m-%d %H:%M} UTC",
         f"VERDICT : {'GO' if res['go'] else 'NO-GO'}", "", "Conditions :"]
    L += [f"  [{'OK' if c else 'NON'}] {t}" for t, c in res["conditions"]]
    L += ["", "Sources :"]
    L += [f"  {s['Source']} : {s['Etat']} {s['Secondes']}s {s['Detail']}".rstrip()
          for s in res["sources"]]
    if res["entonnoir"]:
        L += ["", f"Couverture (classement {res['source_classement']}) :"]
        L += [f"  {t} : {n}" for t, n in res["entonnoir"]]
        df = res["tokens"]
        for g in (1, 2, 3):
            x = df[df["groupe"] == g]
            if len(x):
                ancien = int((x["debut"].fillna("").between("2000", "2023-12-31")).sum())
                L.append(f"  Groupe {g} : {len(x)} tokens | cout aller-retour median "
                         f"{x['cout_aller_retour'].median():.2%} | historique avant 2024 : {ancien}")
            else:
                L.append(f"  Groupe {g} : 0 token")
        p = df[df["groupe"] > 0]["plateforme"].value_counts()
        L.append("  Plateformes retenues : " + ", ".join(f"{k} {v}" for k, v in p.items()))
        n = int((df[df["groupe"] > 0]["okx_possible"] == True).sum())  # noqa: E712
        L.append(f"  Utilisables aussi sur OKX (volume et spread) : {n}")
        L.append(f"  Frais supposes par ordre : {FRAIS['OKX Europe']:.2%}")
        r = df[df["groupe"] == 0]["refus"].str.replace(r" \(.*", "", regex=True).value_counts()
        L += ["", "Raisons de refus :"] + [f"  {k} : {v}" for k, v in r.items()]
    if len(res["disparus"]):
        L += ["", f"Paires disparues dans l'archive : {len(res['disparus'])}, "
                  f"dont {res['recuperables']} avec 4 mois ou plus"]
    if res["notes"]:
        L += ["", "Remarques :"] + [f"  {n}" for n in res["notes"]]
    return "\n".join(L)


if __name__ == "__main__":
    def _affiche(f, m):
        print(f"\r{f:4.0%}  {m:<60}", end="", flush=True)

    _res = lancer(_affiche)
    print("\n\n" + resume(_res))
    if len(_res["tokens"]):
        _res["tokens"].to_csv("couverture.csv", index=False)
        _res["disparus"].to_csv("tokens_disparus.csv", index=False)
        print("\nFichiers crees : couverture.csv, tokens_disparus.csv")
