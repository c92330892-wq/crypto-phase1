"""Page de test du projet crypto. Aucun ordre, aucune clé d'exchange."""
import time

import pandas as pd
import streamlit as st

import assemblage
import backtest
import carburant
import donnees as d
import etude1
import etude2
import methode
import pistes
import taches

st.set_page_config(page_title="Tests crypto", page_icon="📊", layout="centered")
st.title("Tests crypto")
st.warning("NON VALIDÉ. Cette page teste des données et des hypothèses. "
           "Elle ne donne aucun signal d'achat.")

try:
    CLE = st.secrets.get("COINGECKO_KEY", "")      # facultatif et gratuit
except Exception:
    CLE = ""


def lancer_h2_h3(progres):
    """Ne garde que de quoi afficher les résultats, pour libérer la mémoire."""
    texte, trades, res, grille, _ = backtest.lancer(progres=progres)
    dates = pd.to_datetime(grille, unit="s")
    courbes = pd.DataFrame({r["nom"]: r["courbe"] * 100 for r in res}, index=dates)
    return {"texte": texte, "trades": trades, "courbes": courbes.resample("1D").last(),
            "verdicts": [(r["nom"], r["verdict"], r["m"]["n"],
                          [(f"Au moins {backtest.MIN_TRADES} trades (mesure : {r['m']['n']})",
                            r["m"]["n"] >= backtest.MIN_TRADES)] + r["conditions"]) for r in res]}


@st.fragment(run_every=2)
def suivi():
    e = taches.en_cours()
    if not e:
        st.rerun()
    st.progress(e["fraction"], f"{e['nom']} · {e['message']}")
    st.caption(f"En cours depuis {(time.time() - e['debut']) / 60:.0f} min. Tu peux "
               "verrouiller le téléphone et revenir plus tard.")


def bouton(nom, libelle, fonction, suivre=True):
    if st.button(libelle, type="primary", width="stretch", disabled=bool(taches.en_cours())):
        taches.lancer(nom, fonction)
        st.rerun()
    if suivre and taches.en_cours():
        suivi()
    if taches.erreur(nom):
        st.error(f"Le test s'est arrêté. {taches.erreur(nom)}")


def a_copier(texte):
    st.subheader("Résumé à copier")
    st.caption("Appuie sur l'icône de copie, puis colle ce texte dans la conversation.")
    st.code(texte, language=None, wrap_lines=True)


def telecharger(libelle, df, nom):
    st.download_button(libelle, df.to_csv(index=False).encode("utf-8-sig"), nom,
                       "text/csv", width="stretch")


def page_donnees():
    st.caption("À relancer une seule fois, mardi 22 décembre vers 15 h 30, pour décider de H1. "
               "Durée : environ 6 minutes.")
    bouton("Phase 1", "Lancer le test des données", lambda p: d.lancer(p, CLE))
    res = taches.resultat("Phase 1")
    if not res:
        st.info("Aucun résultat pour le moment.")
        return
    st.caption(f"Données du {res['date']:%d/%m/%Y à %H:%M} UTC")
    if res["go"]:
        st.success("GO : toutes les conditions de la phase 1 sont remplies.")
    else:
        st.error("NO-GO : au moins une condition n'est pas remplie.")
    for texte, ok in res["conditions"]:
        st.write(("✅ " if ok else "❌ ") + texte)
    a_copier(d.resume(res))
    df = res["tokens"]
    if not len(df):
        return
    st.subheader("Tokens par groupe")
    choix = st.radio("Groupe", ["1", "2", "3", "Refusés"], horizontal=True)
    if choix == "Refusés":
        st.dataframe(df[df["groupe"] == 0][["rang", "sigle", "refus"]],
                     hide_index=True, width="stretch")
    elif not (df["groupe"] == int(choix)).any():
        st.info("Aucun token dans ce groupe.")
    else:
        v = df[df["groupe"] == int(choix)][["sigle", "plateforme", "volume_24h", "spread",
                                            "profondeur", "cout_aller_retour"]].copy()
        v["spread"] *= 100
        v["cout_aller_retour"] *= 100
        nombre = st.column_config.NumberColumn
        st.dataframe(v, hide_index=True, width="stretch", column_config={
            "sigle": "Token", "plateforme": "Plateforme",
            "volume_24h": nombre("Volume 24h ($)", format="compact"),
            "spread": nombre("Spread", format="%.2f %%"),
            "profondeur": nombre("Carnet à 1 % ($)", format="compact"),
            "cout_aller_retour": nombre("Coût aller-retour", format="%.2f %%")})
    telecharger("Télécharger la couverture (CSV)", df, "couverture.csv")
    if len(res["disparus"]):
        telecharger("Télécharger les tokens disparus (CSV)", res["disparus"], "tokens_disparus.csv")


def page_hypotheses():
    st.caption("H2 : rebond après une chute. H3 : hausse exceptionnelle avec volume. "
               "Historique de 2020 à décembre 2025 ; les 12 derniers mois restent réservés.")
    bouton("H2 et H3", "Lancer le test de H2 et H3", lancer_h2_h3)
    res = taches.resultat("H2 et H3")
    if not res:
        st.info("Aucun résultat pour le moment.")
        return
    for nom, verdict, _, conditions in res["verdicts"]:
        st.subheader(nom)
        (st.success if verdict.startswith("PASSE") else st.error)(verdict)
        for texte, ok in conditions:
            st.write(("✅ " if ok else "❌ ") + texte)
        st.caption("Capital, départ = 100")
        st.line_chart(res["courbes"][nom], height=220)
    a_copier(res["texte"])
    telecharger("Télécharger les trades (CSV)", res["trades"], "trades_phase2.csv")


def en_fiches(r):
    fiches = [{"nom": x["nom"], "titre": x["titre"], "verdict": x["verdict"],
               "conditions": x["conditions"], "courbe": pd.Series(
                   x["courbe"] * 100, index=pd.to_datetime(x["dates"], unit="s"),
                   name="Capital").resample("1D").last()} for x in r["res"]]
    return {"texte": r["texte"], "choix": r["choix"], "fiches": fiches,
            "trades": r.get("trades"), "controles": r.get("controles", [])}


def page_pistes():
    st.caption("Six nouvelles pistes : quatre qui suivent la tendance et deux en trades de "
               "1 à 10 jours. Les 12 derniers mois restent réservés.")
    bouton("Nouvelles pistes", "Lancer le test des 6 pistes",
           lambda p: en_fiches(pistes.lancer(progres=p)))
    afficher_pistes(taches.resultat("Nouvelles pistes"))


def page_carburant():
    st.caption("V1 : vendeurs piégés. V2 : ressort comprimé. V3 : après la purge. "
               "Petits et moyens tokens, achats au comptant, risque de 1 % par trade.")
    bouton("V1 à V3", "Lancer le test de V1, V2 et V3",
           lambda p: en_fiches(carburant.lancer(progres=p)))
    res = taches.resultat("V1 à V3")
    afficher_pistes(res)
    if res and len(res["trades"]):
        telecharger("Télécharger les trades (CSV)", res["trades"], "trades_v1_v3.csv")


def afficher_pistes(res):
    if not res:
        st.info("Aucun résultat pour le moment.")
        return
    if res["choix"]:
        st.success(f"Remplit toutes les conditions : {res['choix']}")
    else:
        st.error("Aucune piste ne remplit toutes les conditions.")
    for texte, ok in res["controles"]:
        st.write(("✅ " if ok else "❌ ") + texte)
    a_copier(res["texte"])
    for x in res["fiches"]:
        st.subheader(f"{x['nom']} · {x['titre']}")
        (st.success if x["verdict"].startswith("PASSE") else st.error)(x["verdict"])
        for texte, ok in x["conditions"]:
            st.write(("✅ " if ok else "❌ ") + texte)
        st.caption("Capital, départ = 100")
        st.line_chart(x["courbe"], height=220)


def afficher(res, bon):
    (st.success if bon else st.error)(res["texte"].split("VERDICT : ")[1].split("\n")[0])
    for texte, ok in res["conditions"]:
        st.write(("✅ " if ok else "❌ ") + texte)
    st.caption("Capital, départ = 100")
    st.line_chart(pd.Series(res["courbe"] * 100, index=pd.to_datetime(res["dates"], unit="s"),
                            name="Capital"), height=220)
    a_copier(res["texte"])


def page_a4():
    st.subheader("A4 sur les 12 derniers mois")
    st.warning("Cette période n'a jamais été regardée et ne peut servir qu'une fois comme preuve neuve. "
               "A4 reste non validée, quel que soit le résultat.")
    accord = st.checkbox("J'ai compris, je veux ouvrir cette période")
    if accord or taches.en_cours() or taches.resultat("A4, 12 mois"):
        bouton("A4, 12 mois", "Voir A4 sur les 12 derniers mois",
               lambda p: assemblage.douze_mois(progres=p))
    r12 = taches.resultat("A4, 12 mois")
    if r12:
        afficher(r12, r12["verdict"] == "REUSSI")
        return
    with st.expander("Refaire les étapes d'origine"):
        etapes_a4(not taches.en_cours() or taches.en_cours()["nom"] != "A4, 12 mois")


def etapes_a4(suivre):
    st.caption("A4 : achat au plus haut de 20 jours, sortie sous le plus bas de 10 jours.")
    st.subheader("Étape 1 : assemblage")
    st.write("A4 avec les cinq portes et tes limites de risque, sur 2020-2025.")
    bouton("Assemblage A4", "Lancer l'assemblage",
           lambda p: assemblage.controler(progres=p), suivre=suivre and not bool(taches.en_cours()))
    p3 = taches.resultat("Assemblage A4")
    if p3:
        afficher(p3, p3["go"])
    st.subheader("Étape 2 : test final")
    if not p3 or not p3["go"]:
        st.info("Fermé. Il s'ouvre seulement si l'étape 1 donne GO.")
        return
    st.write("Les 12 mois jamais utilisés. Après ce test, les règles ne changent plus.")
    bouton("Test final A4", "Ouvrir le test final",
           lambda p: assemblage.test_final(p3, progres=p), suivre=False)
    p4 = taches.resultat("Test final A4")
    if p4:
        afficher(p4, p4["verdict"] == "REUSSI")
        if len(p4["trades"]):
            telecharger("Télécharger les trades (CSV)", p4["trades"], "trades_test_final.csv")


def page_methode():
    st.caption("M1 : rebond après une grosse chute. M2 : repli dans une hausse. Bougies de 15 minutes, "
               "gain visé de 3 %, sortie si la structure casse. Le FUD ne peut pas être testé.")
    bouton("Ta méthode", "Tester ma méthode", lambda p: en_fiches(methode.lancer(progres=p)))
    res = taches.resultat("Ta méthode")
    afficher_pistes(res)
    if res and len(res["trades"]):
        telecharger("Télécharger les trades (CSV)", res["trades"], "trades_methode.csv")


def page_etape2():
    st.subheader("Étape 2 : zones et sorties")
    st.write("Les zones font-elles vraiment réagir le prix ? Quelle façon de sortir est la "
             "meilleure, à achats identiques ?")
    bouton("Étude, étape 2", "Lancer l'étape 2", lambda p: etude2.lancer(progres=p))
    res = taches.resultat("Étude, étape 2")
    if not res:
        st.info("Aucun résultat pour le moment.")
        return
    nombre = st.column_config.NumberColumn
    st.markdown("**Zones** : écart avec un niveau factice, en points")
    (st.success if res["reelles"] else st.error)("Zones réelles : " + (", ".join(res["reelles"]) or "aucune"))
    st.dataframe(res["zones"], hide_index=True, width="stretch", column_config={
        k: nombre(k.replace("Ecart", "Écart"), format="%+.1f") for k in ("Ecart 2020-2023", "Ecart 2024-2025")})
    st.markdown("**Sorties** : résultat moyen par trade, après frais")
    st.dataframe(res["sorties"], hide_index=True, width="stretch", column_config={
        "Net 2020-2023": nombre(format="%+.2f %%"), "Net 2024-2025": nombre(format="%+.2f %%"),
        "Gagnants": nombre(format="%.0f %%"), "Duree (j)": nombre("Durée (j)", format="%.1f")})
    a_copier(res["texte"])


def page_etude():
    if st.radio("Étape", ["2. Zones et sorties", "1. Indicateurs"], horizontal=True)[0] == "2":
        page_etape2()
        return
    st.subheader("Étape 1 : mesurer")
    st.write("Quinze mesures techniques, sur tous les tokens assez liquides. "
             "On cherche sur 2020-2023, on vérifie sur 2024-2025.")
    bouton("Étude, étape 1", "Lancer l'étape 1", lambda p: etude1.lancer(progres=p))
    res = taches.resultat("Étude, étape 1")
    if not res:
        st.info("Aucun résultat pour le moment.")
        return
    if res["utiles"]:
        st.success("Utiles à l'achat : " + ", ".join(res["utiles"]))
    else:
        st.error("Aucun indicateur ne suffit seul pour acheter.")
    st.dataframe(res["lignes"], hide_index=True, width="stretch")
    st.subheader("Hausses et baisses en 10 jours")
    x = res["detail"]
    noms = list(x["indicateur"].unique())
    nom = st.selectbox("Indicateur", noms, format_func=lambda n: "Tous les tokens" if n == "tous" else n)
    periode = st.radio("Période", ["2020-2023", "2024-2025"], horizontal=True)
    for valeur in x[x["indicateur"] == nom]["valeur"].unique():
        st.caption("Tous les cas" if valeur == "toutes" else
                   f"20 % des tokens aux valeurs les plus {valeur}")
        y = x[(x["indicateur"] == nom) & (x["valeur"] == valeur) & (x["periode"] == periode)]
        st.dataframe(y[["tranche", "hausse", "baisse"]], hide_index=True, width="stretch",
                     column_config={"tranche": "Tranche (%)",
                                    "hausse": st.column_config.NumberColumn("Hausse", format="%.1f %%"),
                                    "baisse": st.column_config.NumberColumn("Baisse", format="%.1f %%")})
    a_copier(res["texte"])
    telecharger("Télécharger le détail (CSV)", x, "etude_etape1.csv")


PAGES = {"Ta méthode": page_methode, "Étude": page_etude, "V1 à V3": page_carburant, "A4": page_a4, "Nouvelles pistes": page_pistes, "Données (H1)": page_donnees, "H2 et H3": page_hypotheses}
PAGES[st.radio("Test", list(PAGES), horizontal=True)]()
