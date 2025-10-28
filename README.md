# 🏀 NBA Player Stats Explorer

## 🎯 Objectif du projet
**NBA Player Stats Explorer** est une application interactive développée en **Python** avec **Streamlit**.  
Elle permet d’explorer et de visualiser les statistiques des joueurs NBA saison par saison, à partir des données de **Basketball-Reference.com**.

L’objectif est de fournir une interface simple et intuitive pour :
- Filtrer les joueurs selon l’année, l’équipe, le poste ou les minutes jouées.
- Visualiser les classements, distributions, corrélations et moyennes par poste ou par équipe.
- Calculer la similarité entre joueurs grâce à des métriques statistiques.

---

## ⚙️ Fonctionnalités principales

### 🔍 Filtres interactifs
- Sélection de l’année (1950 à aujourd’hui)
- Filtres par équipe, poste, nombre de matchs, minutes par match
- Choix du thème clair ou sombre

### 📊 Visualisations incluses
- **Leaderboards** : top marqueurs, passeurs, rebondeurs, efficacité au tir
- **Distributions** : histogrammes interactifs sur n’importe quelle statistique
- **Profils d’équipes** : moyennes de performance et graphiques comparatifs
- **Par poste** : moyennes par position (C, PF, SF, SG, PG)
- **Corrélations** : matrice des relations entre variables statistiques
- **Similarité joueurs** *(optionnelle)* : comparaison de profils avec *scikit-learn*

### 💾 Téléchargement
- Export CSV des données filtrées

---

## 🧩 Technologies utilisées
| Catégorie | Bibliothèque |
|------------|---------------|
| Interface | **Streamlit** |
| Traitement des données | **Pandas**, **NumPy** |
| Visualisation | **Seaborn**, **Matplotlib** |
| Web scraping | **pandas.read_html** (avec **lxml**) |
| Analyse optionnelle | **scikit-learn** |

---

## 🚀 Installation et exécution

### 1️⃣ Cloner le projet
```bash
git clone https://github.com/Jayy0821/nba-player-stats-explorer.git
cd nba-player-stats-explorer

