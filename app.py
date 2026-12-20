"""Phase 1 : page de test des donnees, lisible sur telephone."""
import streamlit as st

import donnees as d

st.set_page_config(page_title="Phase 1 - Données", page_icon="📊", layout="centered")


@st.cache_resource
def memoire():
    """Garde le dernier résultat si le téléphone se déconnecte."""
    return {}


st.title("Phase 1 : données")
st.warning("NON VALIDÉ. Cette page teste les données. Elle ne donne aucun signal d'achat.")
st.caption("Durée prévue : quelques minutes. Garde l'écran allumé et cette page ouverte.")

try:
    cle = st.secrets.get("COINGECKO_KEY", "")      # facultatif et gratuit
except Exception:
    cle = ""

if st.button("Lancer le test", type="primary", width="stretch"):
    barre = st.progress(0.0, "Démarrage")
    memoire()["res"] = d.lancer(lambda f, m: barre.progress(min(f, 1.0), m), cle)
    barre.empty()

res = memoire().get("res")
if not res:
    st.info("Aucun test lancé pour le moment.")
    st.stop()

st.caption(f"Données du {res['date']:%d/%m/%Y à %H:%M} UTC")
if res["go"]:
    st.success("GO : toutes les conditions de la phase 1 sont remplies.")
else:
    st.error("NO-GO : au moins une condition n'est pas remplie.")
for texte, ok in res["conditions"]:
    st.write(("✅ " if ok else "❌ ") + texte)

st.subheader("Résumé à copier")
st.caption("Appuie sur l'icône de copie, puis colle ce texte dans la conversation.")
st.code(d.resume(res), language=None, wrap_lines=True)

st.subheader("Sources")
st.dataframe(res["sources"], hide_index=True, width="stretch")

df = res["tokens"]
if len(df):
    st.subheader("Combien de tokens restent ?")
    for texte, n in res["entonnoir"]:
        st.write(f"**{n}** · {texte}")

    st.subheader("Tokens par groupe")
    choix = st.radio("Groupe", ["1", "2", "3", "Refusés"], horizontal=True)
    if choix == "Refusés":
        st.dataframe(df[df["groupe"] == 0][["rang", "sigle", "refus"]],
                     hide_index=True, width="stretch")
    else:
        v = df[df["groupe"] == int(choix)]
        if v.empty:
            st.info("Aucun token dans ce groupe.")
        else:
            v = v[["sigle", "plateforme", "volume_24h", "spread", "profondeur",
                   "cout_aller_retour"]].copy()
            v["spread"] *= 100
            v["cout_aller_retour"] *= 100
            st.dataframe(v, hide_index=True, width="stretch", column_config={
                "sigle": "Token", "plateforme": "Plateforme",
                "volume_24h": st.column_config.NumberColumn("Volume 24h ($)", format="compact"),
                "spread": st.column_config.NumberColumn("Spread", format="%.2f %%"),
                "profondeur": st.column_config.NumberColumn("Carnet à 1 % ($)", format="compact"),
                "cout_aller_retour": st.column_config.NumberColumn(
                    "Coût aller-retour", format="%.2f %%")})

    st.download_button("Télécharger la couverture (CSV)",
                       df.to_csv(index=False).encode("utf-8-sig"),
                       "couverture.csv", "text/csv", width="stretch")
    if len(res["disparus"]):
        st.download_button("Télécharger les tokens disparus (CSV)",
                           res["disparus"].to_csv(index=False).encode("utf-8-sig"),
                           "tokens_disparus.csv", "text/csv", width="stretch")
