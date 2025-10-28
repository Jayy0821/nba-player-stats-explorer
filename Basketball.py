# ------------------------------------------------------------
# NBA Player Stats Explorer — Streamlit (FR)
# ------------------------------------------------------------
# Fonctionnalités :
# - Thème sombre/clair (sidebar)
# - Filtres par année, équipe, poste + filtres "qualité" (G, MP)
# - Métriques avancées : TS%, 3PAr, FTr (calcul auto si possible)
# - Onglets : Aperçu / Leaderboards / Distributions / Relations /
#             Profils d'équipe / Par poste / Corrélations / Similarité joueurs
# - Téléchargement CSV
# - Similarité joueurs (optionnelle) via scikit-learn
# ------------------------------------------------------------

import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Modules optionnels
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

# -------------------------
# Config de la page
# -------------------------
st.set_page_config(page_title="NBA Player Stats Explorer", layout="wide")
st.title("Explorateur de stats NBA — Basketball-Reference")

st.markdown(
    """
Cette app fait du **web scraping** des statistiques par match des joueurs NBA sur **Basketball-Reference** et permet de filtrer / explorer facilement.

**Librairies** : pandas, streamlit, seaborn, matplotlib *(scikit-learn optionnel)*  
**Source des données** : https://www.basketball-reference.com/
    """
)

# -------------------------
# Sidebar : Filtres & Thème
# -------------------------
st.sidebar.header("Filtres")

current_year = dt.date.today().year
years = list(reversed(range(1950, current_year + 1)))
selected_year = st.sidebar.selectbox(
    "Saison (année de fin)", years, index=years.index(min(2024, current_year))
)

# --- Thème ---
st.sidebar.subheader("Apparence")
theme_mode = st.sidebar.selectbox("Thème", ["Sombre", "Clair"], index=0)

def apply_theme(mode: str):
    if mode == "Sombre":
        plt.style.use("dark_background")
        sns.set_theme(style="darkgrid", palette="rocket", rc={
            "axes.facecolor": "#0e1117",
            "figure.facecolor": "#0e1117",
            "axes.edgecolor": "#3a3a3a",
            "grid.color": "#2a2a2a",
        })
        return "rocket", "mako"   # PALETTE, CMAP
    else:
        plt.style.use("default")
        sns.set_theme(style="whitegrid", palette="tab10")
        return "tab10", "vlag"

PALETTE, CMAP = apply_theme(theme_mode)

st.sidebar.subheader("Qualité de l'échantillon")
min_g = st.sidebar.slider("Minimum de matchs (G)", 0, 82, 15)
min_mp = st.sidebar.slider("Minimum de minutes par match (MP)", 0, 48, 10)

# -------------------------
# Chargement des données (cache)
# -------------------------
@st.cache_data(show_spinner="Chargement des données...")
def load_data(year: int) -> pd.DataFrame:
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}_per_game.html"
    try:
        tables = pd.read_html(url, header=0)
    except Exception as e:
        st.error(
            "Impossible de lire les tableaux HTML. "
            "Assurez-vous que le paquet 'lxml' est installé (pip install lxml).\n\n"
            + str(e)
        )
        return pd.DataFrame()

    if not tables:
        st.warning("Aucun tableau trouvé sur la page.")
        return pd.DataFrame()

    df = tables[0].copy()

    # Supprimer les en-têtes répétés dans le corps (certaines lignes 'Age' = 'Age')
    if "Age" in df.columns:
        df = df[df["Age"].astype(str) != "Age"].copy()

    # Supprimer la colonne de rang si présente
    if "Rk" in df.columns:
        df = df.drop(columns=["Rk"])

    # Normaliser les noms possibles
    rename_map = {}
    if "Team" in df.columns and "Tm" not in df.columns:
        rename_map["Team"] = "Tm"
    if "Position" in df.columns and "Pos" not in df.columns:
        rename_map["Position"] = "Pos"
    if rename_map:
        df = df.rename(columns=rename_map)

    # Convertir colonnes numériques quand c'est possible
    non_numeric = {"Player", "Pos", "Tm"}
    for col in df.columns:
        if col not in non_numeric:
            df[col] = pd.to_numeric(df[col], errors="ignore")

    df = df.fillna(0).reset_index(drop=True)

    # Métriques avancées simples si colonnes disponibles
    if {"FGA", "FTA", "PTS"}.issubset(df.columns):
        denom = 2 * (df["FGA"].astype(float) + 0.44 * df["FTA"].astype(float))
        df["TS%"] = np.where(denom > 0, df["PTS"].astype(float) / denom, np.nan)

    if {"3PA", "FGA"}.issubset(df.columns):
        df["3PAr"] = np.where(
            df["FGA"].astype(float) > 0,
            df["3PA"].astype(float) / df["FGA"].astype(float),
            np.nan
        )

    if {"FTA", "FGA"}.issubset(df.columns):
        df["FTr"] = np.where(
            df["FGA"].astype(float) > 0,
            df["FTA"].astype(float) / df["FGA"].astype(float),
            np.nan
        )

    return df

playerstats = load_data(selected_year)
if playerstats.empty:
    st.stop()

# -------------------------
# Filtres dynamiques (équipes / postes)
# -------------------------
team_col = "Tm" if "Tm" in playerstats.columns else None
pos_col = "Pos" if "Pos" in playerstats.columns else None

if team_col:
    sorted_unique_team = sorted(playerstats[team_col].astype(str).unique())
    selected_team = st.sidebar.multiselect("Équipe(s)", sorted_unique_team, default=sorted_unique_team)
else:
    selected_team = None
    st.warning("Colonne d'équipe introuvable (attendu: 'Tm' ou 'Team').")

if pos_col:
    avail_pos = sorted(playerstats[pos_col].astype(str).unique())
    default_pos = [p for p in ["C", "PF", "SF", "PG", "SG"] if p in avail_pos] or avail_pos
    selected_pos = st.sidebar.multiselect("Poste(s)", avail_pos, default=default_pos)
else:
    selected_pos = None
    st.warning("Colonne de poste introuvable (attendu: 'Pos' ou 'Position').")

mask = pd.Series(True, index=playerstats.index)
if team_col and selected_team is not None:
    mask &= playerstats[team_col].isin(selected_team)
if pos_col and selected_pos is not None:
    mask &= playerstats[pos_col].isin(selected_pos)
mask &= (playerstats.get("G", 0) >= min_g)
mask &= (playerstats.get("MP", 0) >= min_mp)

df_filtered = playerstats.loc[mask].copy()

# -------------------------
# Onglets
# -------------------------
TAB_LABELS = [
    "Aperçu",
    "Leaderboards",
    "Distributions",
    "Relations",
    "Profils équipes",
    "Par poste",
    "Corrélations",
    "Similarité joueurs",
]
(
    tab_overview,
    tab_leaders,
    tab_dists,
    tab_rel,
    tab_team,
    tab_pos,
    tab_corr,
    tab_sim,
) = st.tabs(TAB_LABELS)

# -------------------------
# Aperçu
# -------------------------
with tab_overview:
    st.subheader("Table des joueurs filtrés")
    st.caption(f"Dimensions : {df_filtered.shape[0]} lignes × {df_filtered.shape[1]} colonnes")
    st.dataframe(df_filtered, use_container_width=True)

    # Téléchargement CSV
    csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Télécharger (CSV)",
        data=csv_bytes,
        file_name=f"nba_per_game_{selected_year}.csv",
        mime="text/csv",
    )

# -------------------------
# Leaderboards
# -------------------------
with tab_leaders:
    st.subheader("🏆 Top joueurs")
    top_n = st.slider("Afficher Top N", 3, 25, 10, key="topn")

    def top_bar(df: pd.DataFrame, metric: str, title: str):
        if metric not in df.columns:
            st.info(f"Colonne absente: {metric}")
            return
        df_show = df.sort_values(metric, ascending=False).head(top_n)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=df_show, x=metric, y="Player", ax=ax, palette=PALETTE)
        ax.set_title(title)
        st.pyplot(fig)
        plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        top_bar(df_filtered, "PTS", "Top marqueurs (PTS)")
        top_bar(df_filtered, "AST", "Top passeurs (AST)")
    with c2:
        top_bar(df_filtered, "TRB", "Top rebondeurs (TRB)")
        if "TS%" in df_filtered.columns:
            top_bar(df_filtered, "TS%", "Meilleure efficacité (TS%)")
        else:
            st.info("TS% non disponible pour cette saison.")

# -------------------------
# Distributions
# -------------------------
with tab_dists:
    st.subheader("📊 Distributions")
    numeric_cols = [c for c in df_filtered.columns if pd.api.types.is_numeric_dtype(df_filtered[c])]
    if numeric_cols:
        default_metric = "PTS" if "PTS" in numeric_cols else numeric_cols[0]
        metric = st.selectbox("Distribution de :", numeric_cols, index=numeric_cols.index(default_metric))
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df_filtered[metric], bins=24, kde=True, ax=ax)
        ax.set_title(f"Distribution de {metric}")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Aucune colonne numérique disponible.")

# -------------------------
# Relations (scatter + régression)
# -------------------------
with tab_rel:
    st.subheader("🔎 Relations entre variables")
    cand = [c for c in ["FGA","3PA","FTA","MP","AST","TRB","PTS","3P%","FT%","eFG%","TS%"] if c in df_filtered.columns]
    if len(cand) >= 2:
        c1, c2 = st.columns(2)
        with c1:
            x = st.selectbox("Axe X", cand, index=min(3, len(cand)-1))
        with c2:
            y = st.selectbox("Axe Y", cand, index=min(6, len(cand)-1))

        df_plot = df_filtered[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        if df_plot.empty:
            st.info("Pas de données numériques suffisantes pour ce duo.")
        else:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.regplot(data=df_plot, x=x, y=y, scatter_kws={"alpha":0.6}, line_kws={"linewidth":1}, ax=ax)
            ax.set_title(f"{y} en fonction de {x}")
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Pas assez de colonnes candidates.")

# -------------------------
# Profils d'équipe
# -------------------------
with tab_team:
    st.subheader("🏟️ Profils d'équipe (moyennes)")

    if team_col and not df_filtered.empty:
        candidate_metrics = ["3PAr", "FTr", "eFG%", "TS%", "PTS", "AST", "TRB", "TOV", "MP"]
        metrics_team = [m for m in candidate_metrics if m in df_filtered.columns]

        if metrics_team:
            grouped = df_filtered.groupby(team_col)[metrics_team].mean(numeric_only=True)

            if "TS%" in grouped.columns:
                team_stats = grouped.sort_values("TS%", ascending=False)
            else:
                team_stats = grouped.sort_values(metrics_team[0], ascending=False)

            st.dataframe(team_stats, use_container_width=True)

            team_pick = st.selectbox("Comparer une équipe", sorted(team_stats.index))

            pick_metrics = [m for m in ["3PAr", "FTr", "eFG%", "TS%"] if m in team_stats.columns]
            if pick_metrics:
                fig, ax = plt.subplots(figsize=(7, 4))
                vals = team_stats.loc[team_pick, pick_metrics]
                colors = sns.color_palette(PALETTE, len(vals))
                ax.bar(range(len(vals)), vals.values, tick_label=vals.index, color=colors)
                ax.set_title(f"Profil de tir — {team_pick}")
                ax.set_ylabel("Valeur moyenne")
                ax.set_xlabel("")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Pas de métriques de tir suffisantes pour afficher le mini bar chart (3PAr/FTr/eFG%/TS%).")
        else:
            st.info("Aucune métrique disponible pour l’agrégation par équipe.")
    else:
        st.info("Colonne d'équipe absente ou aucun enregistrement après filtres.")

# -------------------------
# Par poste
# -------------------------
with tab_pos:
    st.subheader("🧩 Comparaison par poste")
    if pos_col and not df_filtered.empty:
        metrics_pos = [m for m in ["PTS","AST","TRB","MP","TS%","3PAr","FTr"] if m in df_filtered.columns]
        if metrics_pos:
            per_pos = (
                df_filtered.groupby(pos_col)[metrics_pos]
                .mean(numeric_only=True)
                .sort_values("PTS" if "PTS" in metrics_pos else metrics_pos[0], ascending=False)
            )
            st.dataframe(per_pos, use_container_width=True)

            show_bar = [m for m in ["PTS","AST","TRB"] if m in per_pos.columns]
            if show_bar:
                fig, ax = plt.subplots(figsize=(8, 4))
                colors = sns.color_palette(PALETTE, len(show_bar))
                per_pos[show_bar].plot(kind="bar", ax=ax, color=colors)
                ax.set_title("Production moyenne par poste")
                ax.set_ylabel("Par match")
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info("Pas assez de métriques disponibles pour l’analyse par poste.")
    else:
        st.info("Colonne 'Pos' absente ou pas de données.")

# -------------------------
# Corrélations
# -------------------------
with tab_corr:
    st.subheader("📈 Corrélations")
    num = df_filtered.select_dtypes(include=[np.number])
    if num.shape[1] >= 2:
        corr = num.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, cmap=CMAP, center=0, ax=ax)
        ax.set_title("Matrice de corrélation (numérique)")
        st.pyplot(fig)
        plt.close(fig)

        # Top paires corrélées/décorrélées
        corrs = (
            corr.stack()
            .reset_index()
            .rename(columns={"level_0":"A", "level_1":"B", 0:"corr"})
        )
        corrs = corrs[corrs["A"] < corrs["B"]].sort_values("corr", ascending=False)
        c1, c2 = st.columns(2)
        with c1:
            st.write("Top corrélations positives :")
            st.dataframe(corrs.head(10))
        with c2:
            st.write("Top corrélations négatives :")
            st.dataframe(corrs.tail(10))
    else:
        st.info("Pas assez de colonnes numériques.")

# -------------------------
# Similarité joueurs
# -------------------------
with tab_sim:
    st.subheader("🔍 Joueurs similaires (cosine)")
    if not SKLEARN_OK:
        st.info("Module scikit-learn non installé. Pour activer : `pip install scikit-learn`.")
    else:
        if "Player" not in df_filtered.columns:
            st.info("Colonne 'Player' absente.")
        else:
            cand_cols = [
                c for c in ["PTS","AST","TRB","STL","BLK","TOV","MP","FGA","3PA","FTA","TS%","eFG%"]
                if c in df_filtered.columns
            ]
            if len(cand_cols) < 3:
                st.info("Pas assez de colonnes pour calculer la similarité (min 3).")
            else:
                players = sorted(df_filtered["Player"].unique())
                if players:
                    player_ref = st.selectbox("Joueur de référence", players)
                    # Construire le DataFrame des features
                    cols_keep = ["Player"]
                    if team_col: cols_keep.append(team_col)
                    if pos_col: cols_keep.append(pos_col)
                    dfv = df_filtered[cols_keep + cand_cols].copy()
                    if team_col:
                        dfv = dfv.rename(columns={team_col: "Tm"})
                    if pos_col:
                        dfv = dfv.rename(columns={pos_col: "Pos"})

                    X = dfv[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
                    scaler = StandardScaler()
                    Xs = scaler.fit_transform(X)
                    sim = cosine_similarity(Xs)

                    idxs = dfv.index[dfv["Player"] == player_ref]
                    if len(idxs) == 0:
                        st.info("Joueur non trouvé dans l'échantillon filtré.")
                    else:
                        idx = idxs[0]
                        dfv["similarity"] = sim[idx]
                        result_cols = [c for c in ["Player","Tm","Pos"] if c in dfv.columns] + cand_cols + ["similarity"]
                        similars = (
                            dfv[dfv.index != idx]
                            .sort_values("similarity", ascending=False)
                            .head(10)[result_cols]
                        )
                        st.dataframe(similars, use_container_width=True)
                else:
                    st.info("Aucun joueur dans l’échantillon filtré.")

# -------------------------
# Notes d'utilisation
# -------------------------
st.info(
    """
**Conseils** :
- Exécuter l'app : `python -m streamlit run Chemin/vers/Basketball.py`  
- Si un message mentionne **lxml**, installez : `pip install lxml`.  
- `@st.cache_data` est utilisé pour le cache (remplace `st.cache`).  
- scikit-learn est **optionnel** pour la similarité joueurs : `pip install scikit-learn`.
    """
)
