import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="VaR et ES – régression quantile ML", layout="wide")


# ---------------------------------------------------------------------------
# 1. Charger les fichiers exportés par le notebook (aucun modèle n'est ré-entraîné ici)
# ---------------------------------------------------------------------------
@st.cache_data
def charger():
    pred = pd.read_csv("predictions_test.csv", parse_dates=["date"])
    res = pd.read_csv("resultats_test.csv")
    demain = pd.read_csv("prevision_demain.csv")
    return pred, res, demain


pred, res, demain = charger()

NIVEAUX = {"1 %": 0.01, "5 %": 0.05, "95 %": 0.95}
COLONNE_Q = {0.01: "q01", 0.05: "q05", 0.95: "q95"}
COLONNE_ES = {0.01: "es01", 0.05: "es05"}
PERIODES = {
    "Tout le Test": (None, None),
    "Crise 2008 (sept. 2008 – mars 2009)": ("2008-09-01", "2009-03-31"),
    "Covid (févr. – mai 2020)": ("2020-02-15", "2020-05-31"),
}


def kupiec_pvalue(n, x, p):
    # Test de Kupiec : x violations sur n jours, taux attendu p (khi-deux à 1 ddl)
    def xlogy(a, b):
        return 0.0 if a == 0 else a * math.log(b)
    lr = -2 * (xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - x / n) - xlogy(x, x / n))
    return math.erfc(math.sqrt(max(lr, 0) / 2))


# ---------------------------------------------------------------------------
# 2. Barre latérale : choix du modèle, du niveau et de la période
# ---------------------------------------------------------------------------
st.sidebar.header("Paramètres")
avec_cqr = st.sidebar.checkbox("Afficher aussi les versions CQR", value=False)
modeles = [m for m in pred["model"].unique() if avec_cqr or "CQR" not in m]
modele = st.sidebar.selectbox("Modèle", modeles,
                              index=modeles.index("2. GARCH-t") if "2. GARCH-t" in modeles else 0)
niveau = st.sidebar.radio("Niveau du quantile", list(NIVEAUX), index=1)
tau = NIVEAUX[niveau]
periode = st.sidebar.selectbox("Période", list(PERIODES))

st.sidebar.markdown("---")
st.sidebar.caption("Quantile 1 % et 5 % : VaR d'une position longue (pertes). "
                   "Quantile 95 % : risque d'une position courte (hausses).")

# ---------------------------------------------------------------------------
# 3. En-tête et prévision du lendemain (modèle final)
# ---------------------------------------------------------------------------
st.title("Prévision de la VaR et de l'Expected Shortfall")
st.caption("Rendement journalier du portefeuille de marché (Fama-French, en %). "
           "Comparaison de 4 générations de modèles de régression quantile.")

d = demain.iloc[0]
st.subheader(f"Prévision pour le {d['date']} – modèle final : LightGBM + CQR")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Quantile 1 % (VaR 1 %)", f"{d['Quantile 0.01']:.2f} %")
c2.metric("ES 1 %", f"{d['ES 0.01']:.2f} %")
c3.metric("Quantile 5 % (VaR 5 %)", f"{d['Quantile 0.05']:.2f} %")
c4.metric("ES 5 %", f"{d['ES 0.05']:.2f} %")
c5.metric("Quantile 95 %", f"{d['Quantile 0.95']:.2f} %")
st.caption(f"Lecture : il y a 1 % de chances que le rendement passe sous {d['Quantile 0.01']:.2f} % ; "
           f"si c'est le cas, la perte moyenne attendue est de {d['ES 0.01']:.2f} %.")

# ---------------------------------------------------------------------------
# 4. Graphique : rendements, quantile prévu et violations du modèle choisi
# ---------------------------------------------------------------------------
df = pred[pred["model"] == modele].copy()
debut, fin = PERIODES[periode]
if debut:
    df = df[(df["date"] >= debut) & (df["date"] <= fin)]

q = df[COLONNE_Q[tau]]
violation = (df["rendement"] < q) if tau < 0.5 else (df["rendement"] > q)

st.subheader(f"{modele} – quantile {niveau} ({periode})")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["date"], y=df["rendement"], mode="lines", name="Rendement",
                         line=dict(color="lightgray", width=1)))
fig.add_trace(go.Scatter(x=df["date"], y=q, mode="lines", name=f"Quantile {niveau} prévu",
                         line=dict(color="royalblue", width=1.5)))
if tau in COLONNE_ES:
    fig.add_trace(go.Scatter(x=df["date"], y=df[COLONNE_ES[tau]], mode="lines", name=f"ES {niveau}",
                             line=dict(color="orange", width=1, dash="dot")))
fig.add_trace(go.Scatter(x=df.loc[violation, "date"], y=df.loc[violation, "rendement"], mode="markers",
                         name="Violation", marker=dict(color="red", size=5)))
if periode == "Tout le Test":
    for d0, d1 in [("2008-09-01", "2009-03-31"), ("2020-02-15", "2020-05-31")]:
        fig.add_vrect(x0=d0, x1=d1, fillcolor="red", opacity=0.08, line_width=0)
fig.update_layout(height=450, yaxis_title="Rendement (%)", legend=dict(orientation="h", y=1.08),
                  margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig)

# ---------------------------------------------------------------------------
# 5. Indicateurs du modèle choisi sur la période choisie
# ---------------------------------------------------------------------------
n, x = len(df), int(violation.sum())
attendu = tau if tau < 0.5 else 1 - tau
p_kupiec = kupiec_pvalue(n, x, attendu) if n > 0 else float("nan")
e = df["rendement"] - q
pinball = (e.clip(lower=0) * tau + (-e).clip(lower=0) * (1 - tau)).mean()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Jours", n)
m2.metric("Violations", f"{x} ({100 * x / max(n, 1):.2f} %)", f"attendu : {100 * attendu:.0f} %",
          delta_color="off")
m3.metric("p-value de Kupiec", f"{p_kupiec:.3f}", "OK (> 0,05)" if p_kupiec > 0.05 else "rejeté (< 0,05)",
          delta_color="normal" if p_kupiec > 0.05 else "inverse")
m4.metric("Pinball loss moyenne", f"{pinball:.4f}")

# ---------------------------------------------------------------------------
# 6. Tableau de comparaison de tous les modèles (sur tout le Test)
# ---------------------------------------------------------------------------
st.subheader(f"Comparaison des modèles sur tout le Test – quantile {niveau}")
tableau = res[res["quantile"] == tau].copy()
if not avec_cqr:
    tableau = tableau[~tableau["model"].str.contains("CQR")]
colonnes = ["model", "Pinball", "Violations (%)", "Attendu (%)", "p Kupiec", "p Christoffersen"]
if tau in COLONNE_ES:
    colonnes.append("FZ0")
tableau = tableau[colonnes].sort_values("Pinball").set_index("model").round(4)
st.dataframe(tableau.style.highlight_min(subset=["Pinball"], color="#c6efce"))
st.caption("Pinball et FZ0 : plus petit = meilleur. Violations : proche de l'attendu. "
           "p-values de Kupiec et de Christoffersen : > 0,05 = le modèle passe le test.")

with st.expander("Comment lire ces résultats ?"):
    st.markdown(
        "- **Quantile 1 % (VaR 1 %)** : seuil sous lequel le rendement tombe avec 1 % de chances.\n"
        "- **Expected Shortfall** : perte moyenne les jours où le rendement passe sous la VaR.\n"
        "- **Violation** : jour où le rendement réel passe sous la VaR (ou au-dessus du quantile 95 %).\n"
        "- **Test de Kupiec** : le nombre de violations est-il compatible avec le taux attendu ?\n"
        "- **Test de Christoffersen** : les violations sont-elles dispersées dans le temps (non groupées) ?\n"
        "- **CQR** : correction qui ramène le taux de violation au niveau attendu."
    )
