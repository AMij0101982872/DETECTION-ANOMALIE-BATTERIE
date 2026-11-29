"""Étape 8 — Dashboard de supervision : streamlit run dashboard/app.py

Pages : Flotte · Véhicule · Session · Validation (vraies pannes Zhang).
Prérequis : python main.py, les 4 scripts de votes, puis python -m src.models.fusion.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.donnees import (PASTILLES, SEUIL_ZHANG, SEUILS, charger_resultats, evolution_mensuelle,  # noqa: E402
                               filtrer, indicateurs, mesures_session, part_sup_60, raisons,
                               score_vehicules)
from src.config import FIGURES_DIR, RESULTATS_PARQUET  # noqa: E402

COULEURS = alt.Scale(domain=["normal", "à surveiller", "critique"],
                     range=["#2e7d32", "#f9a825", "#c62828"])

st.set_page_config(page_title="Supervision batteries", page_icon="🔋", layout="wide")


@st.cache_data
def donnees():
    return charger_resultats()


if not RESULTATS_PARQUET.exists():
    st.error("Résultats absents : lancer `python -m src.models.fusion` (après les 4 scripts de votes).")
    st.stop()

df = donnees()

# ---------------------------------------------------------------- barre latérale
st.sidebar.title("🔋 Supervision")
page = st.sidebar.radio("Page", ["Flotte", "Véhicule", "Session", "Validation"])
st.sidebar.divider()
d_min, d_max = df["debut"].min().date(), df["debut"].max().date()
periode = st.sidebar.date_input("Période", (d_min, d_max), min_value=d_min, max_value=d_max)
debut, fin = periode if len(periode) == 2 else (periode[0], d_max)
vue = filtrer(df, debut=debut, fin=fin)


def afficher_indicateurs(d):
    k = indicateurs(d)
    c = st.columns(4)
    c[0].metric("Sessions", f"{k['sessions']:,}".replace(",", " "))
    c[1].metric("🔴 Critiques", k["critique"])
    c[2].metric("🟠 À surveiller", k["surveiller"])
    c[3].metric("Véhicules au profil défaillant", k["vehicules_defaillants"],
                help=f"Plus de {SEUIL_ZHANG:.1%} des sessions > 60 mV (critère validé sur Zhang)")


def graphique_historique(d):
    evo = evolution_mensuelle(d).reset_index(names="mois").melt("mois", var_name="niveau",
                                                                value_name="sessions")
    evo = evo[evo["niveau"] != "normal"]
    st.altair_chart(alt.Chart(evo).mark_bar().encode(
        x=alt.X("yearmonth(mois):T", title="mois"), y=alt.Y("sessions:Q", title="sessions en alerte"),
        color=alt.Color("niveau:N", scale=COULEURS), tooltip=["mois:T", "niveau", "sessions"]),
        width="stretch")


# ---------------------------------------------------------------- page Flotte
if page == "Flotte":
    st.title("Vue d'ensemble de la flotte")
    afficher_indicateurs(vue)

    st.subheader("Classement des véhicules")
    st.caption("Part des sessions critiques puis à surveiller sur la période. "
               "Un véhicule qui charge souvent n'est pas pénalisé : on compare des proportions.")
    score = score_vehicules(vue).reset_index()
    st.dataframe(score, hide_index=True, width="stretch", column_config={
        "pct_critique": st.column_config.ProgressColumn("% critique", format="%.1f %%", max_value=100),
        "pct_surveiller": st.column_config.NumberColumn("% à surveiller", format="%.1f %%"),
        "pct_normal": st.column_config.NumberColumn("% normal", format="%.1f %%")})

    st.subheader("Historique des alertes")
    graphique_historique(vue)

# ---------------------------------------------------------------- page Véhicule
elif page == "Véhicule":
    vehicules = sorted(df["vehicle_id"].unique())
    v = st.selectbox("Véhicule", vehicules, index=vehicules.index(9))
    dv = filtrer(vue, vehicules=[v])
    st.title(f"Véhicule {v}")
    afficher_indicateurs(dv)

    st.subheader("Écart de tension max par session")
    base = alt.Chart(dv).encode(x=alt.X("debut:T", title="date"))
    points = base.mark_circle(size=18).encode(
        y=alt.Y("ecart_v_max_mv:Q", title="mV"), color=alt.Color("niveau_cellule:N", scale=COULEURS,
                                                                    title="niveau cellule"),
        tooltip=["session_id", "debut:T", "ecart_v_max_mv", "niveau_cellule"])
    ligne = alt.Chart(pd.DataFrame({"y": [SEUILS["ecart_mv"]]})).mark_rule(strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart(points + ligne, width="stretch")

    st.subheader("Température max par session")
    points = base.mark_circle(size=18).encode(
        y=alt.Y("temp_max:Q", title="°C"), color=alt.Color("niveau_surchauffe:N", scale=COULEURS,
                                                          title="niveau surchauffe"),
        tooltip=["session_id", "debut:T", "temp_max", "niveau_surchauffe"])
    ligne = alt.Chart(pd.DataFrame({"y": [SEUILS["temp"]]})).mark_rule(strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart(points + ligne, width="stretch")

    st.subheader("Sessions en alerte")
    alertes = dv[dv["niveau_alerte"] != "normal"].sort_values("debut", ascending=False)
    st.dataframe(alertes[["session_id", "debut", "duree_min", "temp_max", "ecart_v_max_mv",
                          "nb_votes_surchauffe", "nb_votes_cellule", "niveau_alerte"]],
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------- page Session
elif page == "Session":
    st.title("Détail d'une session")
    seulement_alertes = st.toggle("Seulement les sessions en alerte", value=True)
    choix = vue[vue["niveau_alerte"] != "normal"] if seulement_alertes else vue
    if choix.empty:
        st.info("Aucune session sur cette période.")
        st.stop()
    gravite = choix["niveau_alerte"].map({"critique": 0, "à surveiller": 1, "normal": 2})
    choix = choix.assign(gravite=gravite).sort_values(["gravite", "debut"], ascending=[True, False])
    libelles = {r.session_id: f"{PASTILLES[r.niveau_alerte]} session {r.session_id} — véhicule "
                f"{r.vehicle_id} — {r.debut:%d/%m/%Y %H:%M}" for r in choix.itertuples()}
    sid = st.selectbox("Session", list(libelles), format_func=libelles.get)
    s = df.loc[df["session_id"] == sid].iloc[0]

    st.subheader(f"{PASTILLES[s['niveau_alerte']]} Niveau : {s['niveau_alerte']}")
    c = st.columns(4)
    c[0].metric("Température max", f"{s['temp_max']} °C")
    c[1].metric("Écart de tension max", f"{s['ecart_v_max_mv']} mV")
    c[2].metric("Votes surchauffe", f"{s['nb_votes_surchauffe']} / 4")
    c[3].metric("Votes cellule", f"{s['nb_votes_cellule']} / 3")

    st.markdown("**Pourquoi cette alerte ?**")
    for r in raisons(s) or ["Aucune approche n'a voté."]:
        st.markdown(f"- {r}")

    m = mesures_session(s["vehicle_id"], s["debut"], s["fin"])
    st.caption(f"{len(m)} mesures, du {s['debut']:%d/%m/%Y %H:%M} au {s['fin']:%H:%M}")
    for col, titre, seuil in [("temp_max", "Température max (°C)", SEUILS["temp"]),
                              ("ecart_mv", "Écart de tension (mV)", SEUILS["ecart_mv"])]:
        courbe = alt.Chart(m).mark_line().encode(x=alt.X("time:T", title="heure"),
                                                 y=alt.Y(f"{col}:Q", title=titre))
        ligne = alt.Chart(pd.DataFrame({"y": [seuil]})).mark_rule(color="orange", strokeDash=[6, 4]).encode(y="y:Q")
        st.altair_chart(courbe + ligne, width="stretch")

# ---------------------------------------------------------------- page Validation
else:
    st.title("Validation sur de vraies pannes (Zhang et al., 2023)")
    st.markdown(
        "Les BAIC n'ont **aucune étiquette de panne**. L'indicateur cellule a donc été validé sur un "
        "autre jeu de données : 347 véhicules, dont **55 en panne confirmée**. Indicateur fixé à "
        "l'avance : **part des sessions dont l'écart dépasse 60 mV**. Seuil choisi par F2 : "
        f"**{SEUIL_ZHANG:.1%}**.")
    part = part_sup_60(vue).sort_values(ascending=False).reset_index()
    part["profil"] = part["part_sup_60"].map(lambda p: "🔴 ressemble à un défaillant"
                                             if p >= SEUIL_ZHANG else "🟢 normal")
    barres = alt.Chart(part).mark_bar().encode(
        x=alt.X("vehicle_id:N", sort="-y", title="véhicule BAIC"),
        y=alt.Y("part_sup_60:Q", axis=alt.Axis(format="%"), title="sessions > 60 mV"),
        color=alt.condition(alt.datum.part_sup_60 >= SEUIL_ZHANG, alt.value("#c62828"), alt.value("#90a4ae")))
    seuil = alt.Chart(pd.DataFrame({"y": [SEUIL_ZHANG]})).mark_rule(strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart(barres + seuil, width="stretch")
    st.dataframe(part.head(5), hide_index=True, column_config={
        "part_sup_60": st.column_config.NumberColumn("sessions > 60 mV", format="percent")})

    st.subheader("Figures de la validation")
    for nom, legende in [("zhang_courbes_roc.png", "Courbes ROC par marque"),
                         ("zhang_choix_seuil.png", "Choix du seuil par F2"),
                         ("zhang_baic_position.png", "Position des BAIC")]:
        chemin = FIGURES_DIR / nom
        if chemin.exists():
            st.image(str(chemin), caption=legende)
        else:
            st.caption(f"Figure {nom} absente (lancer le notebook 06).")