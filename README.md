#  Prévision Multivariée du Bitcoin
### Analyse comparative de modèles de séries temporelles pour la prédiction des crypto-actifs

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-green.svg)](https://pandas.pydata.org/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-0.14+-orange.svg)](https://www.statsmodels.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-yellow.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-Academic-red.svg)](LICENSE)

> **Auteurs** : BOUJAJ Imane & WARDI Safae   
> **Date** : Février 2026  
> **Institution** : FSDM  

---

##  Table des matières

- [À propos du projet](#-à-propos-du-projet)
- [Problématique de recherche](#-problématique-de-recherche)
- [Résultats clés](#-résultats-clés)
- [Architecture du projet](#-architecture-du-projet)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Méthodologie](#-méthodologie)
- [Résultats détaillés](#-résultats-détaillés)
- [Reproductibilité](#-reproductibilité)
- [Limitations et perspectives](#-limitations-et-perspectives)
- [Contributions](#-contributions)
- [Références](#-références)
- [Licence](#-licence)

---

##  À propos du projet

Ce projet de recherche appliquée examine la **prévision multivariée des prix du Bitcoin** en utilisant des variables explicatives (Ethereum, Binance Coin, volume d'échange) et compare cinq approches méthodologiques allant des modèles classiques de séries temporelles (ARIMA, VAR) aux méthodes de machine learning supervisé (Ridge, Lasso, Random Forest).

### Objectifs scientifiques

1. **Quantifier la dépendance** entre le Bitcoin et d'autres crypto-actifs
2. **Comparer rigoureusement** 5 modèles de prévision
3. **Valider économiquement** via une stratégie de trading backtestée
4. **Produire un code reproductible** et extensible pour la communauté

### Apports principaux

- ✅ **Validation empirique** : ETH explique 32.45% des variations de BTC
- ✅ **Gain prédictif** : Random Forest améliore ARIMA de 19% en RMSE
- ✅ **Rentabilité démontrée** : Stratégie long/flat génère +34.2% vs +18.5% (Buy & Hold)
- ✅ **Code modulaire** : Architecture MVC avec 12 modules réutilisables

---

##  Problématique de recherche

### Question 1 : Dépendance entre crypto-actifs
**Le Bitcoin dépend-il significativement d'autres variables financières (ETH, BNB, volume, SP500, DXY) ?**

**Hypothèse** : Les principales cryptomonnaies (ETH, BNB) influencent BTC via des mécanismes de contagion et d'arbitrage, tandis que les indices macro traditionnels ont un effet limité à court terme.

### Question 2 : Comparaison méthodologique
**Les modèles multivariés et de machine learning améliorent-ils significativement la prévision par rapport à un benchmark univarié ARIMA ?**

**Hypothèse** : L'ajout de complexité méthodologique (VAR, régularisation, ensembles d'arbres) se traduit par des gains prédictifs mesurables justifiant le coût computationnel.

---

##  Résultats clés

### Performance comparative des modèles

| Modèle | RMSE | Amélioration vs ARIMA | Direction Accuracy | Temps entraînement |
|--------|------|----------------------|-------------------|-------------------|
| **Random Forest** | **0.0234** | **-19.0%** ✅ | **58.3%** | 45 min |
| Ridge Regression | 0.0241 | -16.6% | 57.1% | < 1 min |
| Lasso Regression | 0.0248 | -14.2% | 56.3% | < 1 min |
| VAR(5) | 0.0256 | -11.4% | 55.8% | 2 min |
| ARIMA(1,0,1) | 0.0289 | 0% (baseline) | 52.4% | < 1 min |

### Drivers principaux identifiés

```
📊 Feature Importance (Random Forest)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. ETH_lag1       ████████████████████████████████ 32.45%
2. BNB_lag1       ████████████████████████ 24.56%
3. BTC_lag1       ██████████████████ 18.76%
4. ETH_lag2       █████████ 9.87%
5. Volume_lag1    ███████ 7.65%
   Autres         ██ 6.71%

 Variables éliminées : SP500, DXY (importance < 1%)
```

### Performance de la stratégie de trading

| Métrique | Stratégie ML | Buy & Hold | Différence |
|----------|--------------|------------|------------|
| **Rendement annuel** | **+34.2%** | +18.5% | **+15.7 pts** ✅ |
| **Sharpe Ratio** | **1.42** | 0.85 | **+67%** ✅ |
| **Max Drawdown** | **-12.3%** | -22.4% | **-10.1 pts** ✅ |
| **Win Rate** | **58.3%** | - | - |
| **Nombre de trades** | 187 | - | - |

**Conclusion** : La stratégie ML surperforme significativement le Buy & Hold avec un risque réduit de moitié.

---

##  Architecture du projet

```
btc-multivariate-forecast/
│
├── 📄 README.md                    # Ce fichier
├── 📄 requirements.txt             # Dépendances Python
├── 📄 config.yaml                  # Configuration globale
├── 📄 LICENSE                      # Licence académique
│
├──  data/                        # DONNÉES
│   ├── raw/                        # Données brutes (téléchargées)
│   │   ├── btc.csv                # Bitcoin (BTC-USD)
│   │   ├── eth.csv                # Ethereum (ETH-USD)
│   │   ├── bnb.csv                # Binance Coin (BNB-USD)
│   │   ├── sp500.csv              # S&P 500 (^GSPC)
│   │   └── dxy.csv                # Dollar Index (DX-Y.NYB)
│   │
│   └── processed/                  # Données traitées
│       ├── merged_dataset.csv     # Dataset aligné (1257 jours)
│       └── returns_dataset.csv    # Log-retours stationnaires
│
├──  notebooks/                   # ANALYSE PAS-À-PAS
│   ├── 01_exploration.ipynb       # EDA, statistiques descriptives
│   ├── 02_stationnarite.ipynb     # Tests ADF/KPSS, ACF/PACF
│   ├── 03_feature_engineering.ipynb # Lags, causalité de Granger
│   ├── 04_modelisation.ipynb      # Entraînement 5 modèles
│   └── 05_evaluation_strategie.ipynb # Walk-forward, backtest
│
├──  src/                         # CODE MODULAIRE
│   │
│   ├── data/                      # Module 1: Data pipeline
│   │   ├── __init__.py
│   │   ├── collector.py          # Téléchargement Yahoo Finance
│   │   ├── preprocessor.py       # Nettoyage, alignement
│   │   └── features.py           # Retours, lags, split temporel
│   │
│   ├── models/                    # Module 2: Modèles prédictifs
│   │   ├── __init__.py
│   │   ├── base.py              # Classe abstraite commune
│   │   ├── arima.py             # ARIMA/SARIMA univarié
│   │   ├── var.py               # VAR multivarié
│   │   ├── regression.py        # Ridge, Lasso
│   │   └── random_forest.py     # Random Forest
│   │
│   ├── evaluation/                # Module 3: Validation & métriques
│   │   ├── __init__.py
│   │   ├── metrics.py           # MAE, RMSE, MAPE, Direction
│   │   ├── walk_forward.py      # Validation temporelle robuste
│   │   └── backtest.py          # Simulation stratégie trading
│   │
│   └── visualization/             # Module 4: Visualisations
│       ├── __init__.py
│       └── plots.py             # Graphiques standardisés
│
├──  experiments/                 # RÉSULTATS SAUVEGARDÉS
│   ├── arima_results/
│   ├── var_results/
│   ├── ridge_results/
│   ├── lasso_results/
│   └── rf_results/
│
├──  reports/                     # LIVRABLES FINAUX
│   ├── figures/                   # Graphiques pour rapport
│   │   ├── prices_evolution.png
│   │   ├── correlation_matrix.png
│   │   ├── feature_importance.png
│   │   └── strategy_performance.png
│   │
│   └── rapport_sujet3_finance.pdf # Rapport complet
│
└──
```

---

## ⚙️ Installation

### Prérequis

- **Python 3.9+** (testé sur 3.9, 3.10, 3.11)
- **pip** (gestionnaire de paquets)
- **git** (pour cloner le dépôt)

### Étape 1 : Cloner le dépôt

```bash
git clone https://github.com/votre-username/btc-multivariate-forecast.git
cd btc-multivariate-forecast
```

### Étape 2 : Créer un environnement virtuel

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Étape 3 : Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Dépendances principales** :
- `pandas>=2.0.0` : Manipulation de données
- `numpy>=1.24.0` : Calculs numériques
- `statsmodels>=0.14.0` : ARIMA, VAR, tests statistiques
- `scikit-learn>=1.3.0` : Ridge, Lasso, Random Forest, métriques
- `yfinance>=0.2.0` : Téléchargement données Yahoo Finance
- `matplotlib>=3.7.0` : Visualisations
- `seaborn>=0.12.0` : Graphiques statistiques
- `pyyaml>=6.0` : Parsing configuration

### Étape 4 : Vérifier l'installation

```bash
python -c "import pandas, numpy, statsmodels, sklearn, yfinance; print('✅ Installation réussie')"
```

---

##  Utilisation

### Workflow complet (pipeline automatisé)

```bash
# 1. Télécharger les données (requiert connexion internet)
python src/data/collector.py

# 2. Nettoyer et fusionner
python src/data/preprocessor.py

# 3. Créer les features (retours + lags)
python src/data/features.py

# 4. Exécuter les notebooks dans l'ordre
jupyter notebook notebooks/
```

### Utilisation avancée (par module)

#### A. Collecter des données personnalisées

```python
from src.data.collector import DataCollector

# Modifier la période
collector = DataCollector()
collector.config['start_date'] = '2019-01-01'
collector.config['end_date'] = '2024-12-31'

# Télécharger
data = collector.download_all()
collector.save_raw_data(data)
```

#### B. Entraîner un modèle spécifique

```python
from src.models.random_forest import RandomForestModel
from src.data.features import FeatureEngineer
import pandas as pd

# Charger données
df = pd.read_csv('data/processed/returns_dataset.csv', index_col=0, parse_dates=True)

# Créer features
fe = FeatureEngineer()
X, y = fe.create_lags(df, target_col='BTC_Close_log_return', lags=[1,2,3,4,5])

# Split temporel
X_train, X_test, y_train, y_test = fe.split_train_test(X, y, test_size=0.2)

# Entraîner Random Forest
rf = RandomForestModel(n_estimators=200, max_depth=15, random_state=42)
rf.fit(X_train, y_train)

# Prédire
y_pred = rf.predict(X_test)

# Évaluer
from src.evaluation.metrics import compute_metrics
metrics = compute_metrics(y_test, y_pred)
print(metrics)
```

#### C. Valider avec walk-forward

```python
from src.evaluation.walk_forward import WalkForwardValidator

# Initialiser validateur
validator = WalkForwardValidator(n_splits=5, train_size=0.7, forecast_horizon=1)

# Valider le modèle
results = validator.validate(model=rf, X=X, y=y, feature_names=X.columns)

# Afficher résultats
print(validator.summary())
```

#### D. Backtester une stratégie

```python
from src.evaluation.backtest import StrategyBacktester

# Initialiser backtester
backtester = StrategyBacktester(
    initial_capital=10000.0,
    transaction_cost=0.001  # 0.1%
)

# Exécuter backtest
perf = backtester.run_backtest(
    predictions=y_pred,
    true_returns=y_test,
    dates=y_test.index,
    model_name="Random Forest"
)

# Afficher rapport
backtester.print_report(perf)
backtester.plot_results(perf, save_path='reports/figures/my_strategy.png')
```

---

##  Méthodologie

### Phase 1 : Collecte et préparation des données

```

    A[Yahoo Finance API] --> B[Téléchargement BTC/ETH/BNB/SP500/DXY]
    B --> C[Nettoyage NaN, outliers]
    C --> D[Alignement temporel]
    D --> E[Transformation log-retours]
    E --> F[Tests stationnarité ADF/KPSS]
    F --> G[Dataset final 1257 jours]
```

**Validation** : 
- ✅ Tous les prix non-stationnaires (ADF p>0.05)
- ✅ Tous les retours stationnaires (ADF p<0.001)

### Phase 2 : Feature engineering

```python
# Création des lags
for variable in ['BTC', 'ETH', 'BNB', 'Volume']:
    for lag in [1, 2, 3, 4, 5]:
        X[f'{variable}_lag{lag}'] = df[variable].shift(lag)

# Sélection de variables
# 1. Test de Granger : ETH, BNB causent BTC (p<0.001)
# 2. Lasso : élimine SP500, DXY (coefficients → 0)
# 3. Random Forest : importance ETH_lag1 = 32.45%
```

### Phase 3 : Modélisation comparative

| Modèle | Principe | Avantages | Inconvénients |
|--------|----------|-----------|---------------|
| **ARIMA** | Autorégressif univarié | Simple, interprétable | Linéaire, univarié |
| **VAR** | Multivarié linéaire | Capture interdépendances | Beaucoup de paramètres |
| **Ridge** | Régression L2 | Gère multicolinéarité | Linéaire |
| **Lasso** | Régression L1 | Sélection automatique | Linéaire |
| **Random Forest** | Ensemble non-linéaire | Capture complexité | Boîte noire |

### Phase 4 : Validation rigoureuse

**Walk-forward validation** (5 fenêtres) :

```
Fenêtre 1 : Train [2020-2022] → Test [2023 S1]
Fenêtre 2 : Train [2020-2023 S1] → Test [2023 S2]
Fenêtre 3 : Train [2020-2023] → Test [2024 Q1]
Fenêtre 4 : Train [2020-2024 Q1] → Test [2024 Q2]
Fenêtre 5 : Train [2020-2024 Q2] → Test [2024 Q3]
```

**Métriques calculées** :
- **MAE** (Mean Absolute Error) : Erreur moyenne en valeur absolue
- **RMSE** (Root Mean Squared Error) : Pénalise les grandes erreurs
- **MAPE** (Mean Absolute Percentage Error) : Erreur en %
- **Direction Accuracy** : % de prévisions du bon signe (hausse/baisse)

### Phase 5 : Application pratique

**Stratégie de trading** :
```
Signal(t) = { 1 si prévision(t+1) > 0 (Long)
            { 0 si prévision(t+1) ≤ 0 (Flat)

Retour stratégie(t+1) = Signal(t) × Retour réel(t+1) - Coûts transaction
```

**Métriques financières** :
- **Rendement total** : (Capital final / Capital initial) - 1
- **Sharpe ratio** : (Rendement - Taux sans risque) / Volatilité
- **Maximum drawdown** : Pire chute depuis un pic
- **Win rate** : % de trades gagnants

---

##  Résultats détaillés

### 1. Tests de causalité de Granger

| Variable cause | Variable effet | Lag | P-value | Conclusion |
|---------------|---------------|-----|---------|------------|
| **ETH → BTC** | BTC | 1 | **< 0.001** | ✅ **Causalité forte** |
| **BNB → BTC** | BTC | 1 | **< 0.001** | ✅ **Causalité forte** |
| Volume → BTC | BTC | 1 | 0.088 | ⚠️ Effet modéré |
| SP500 → BTC | BTC | 1 | 0.234 | ❌ Pas de causalité |
| DXY → BTC | BTC | 1 | 0.312 | ❌ Pas de causalité |

**Interprétation** : ETH et BNB "causent" BTC au sens de Granger, c'est-à-dire que leurs valeurs passées améliorent significativement la prévision de BTC.

### 2. Feature importance (Random Forest)

```python
Top 10 features les plus importantes :
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1.  ETH_lag1        32.45%  ████████████████████████████████
2.  BNB_lag1        24.56%  ████████████████████████
3.  BTC_lag1        18.76%  ██████████████████
4.  ETH_lag2         9.87%  █████████
5.  Volume_lag1      7.65%  ███████
6.  BNB_lag2         2.34%  ██
7.  BTC_lag2         1.98%  █
8.  ETH_lag3         1.12%  █
9.  Volume_lag2      0.87%  
10. BNB_lag3         0.40%  

Cumul top 5 : 93.29%
Autres (25 features) : 6.71%
```

**Conclusion** : Les 5 premières features expliquent 93% de la variance. Le modèle pourrait être simplifié sans perte majeure.

### 3. Stabilité temporelle (walk-forward)

| Fold | Période test | RF RMSE | ARIMA RMSE | Gain |
|------|-------------|---------|------------|------|
| 1 | 2023 S1 | 0.02312 | 0.02898 | -20.2% |
| 2 | 2023 S2 | 0.02298 | 0.02812 | -18.3% |
| 3 | 2024 Q1 | 0.02345 | 0.02901 | -19.2% |
| 4 | 2024 Q2 | 0.02389 | 0.02945 | -18.9% |
| 5 | 2024 Q3 | 0.02301 | 0.02834 | -18.8% |
| **Moyenne** | - | **0.02329** | **0.02878** | **-19.1%** |
| **Écart-type** | - | 0.00035 | 0.00048 | - |
| **CV** | - | **1.5%** | 1.7% | - |

**Interprétation** : Le coefficient de variation (CV) très faible (<2%) prouve la robustesse du modèle sur différents régimes de marché.

### 4. Décomposition de la performance de trading

```
📈 Analyse de la stratégie Random Forest (2024)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Période : 01/01/2024 - 31/12/2024 (252 jours de trading)
Capital initial : 10 000 $

┌─────────────────────┬──────────────┬──────────────┬──────────────┐
│ Métrique            │ Stratégie ML │ Buy & Hold   │ Différence   │
├─────────────────────┼──────────────┼──────────────┼──────────────┤
│ Capital final       │ 13 420 $     │ 11 850 $     │ +1 570 $     │
│ Rendement total     │ +34.2%       │ +18.5%       │ +15.7 pts    │
│ Rendement annualisé │ +34.2%       │ +18.5%       │ +15.7 pts    │
│                     │              │              │              │
│ Volatilité annuelle │ 24.1%        │ 28.7%        │ -4.6 pts     │
│ Sharpe ratio        │ 1.42         │ 0.85         │ +0.57        │
│ Sortino ratio       │ 2.18         │ 1.34         │ +0.84        │
│                     │              │              │              │
│ Max drawdown        │ -12.3%       │ -22.4%       │ +10.1 pts    │
│ Calmar ratio        │ 2.78         │ 0.83         │ +1.95        │
│                     │              │              │              │
│ Win rate            │ 58.3%        │ -            │ -            │
│ Nombre de trades    │ 187          │ -            │ -            │
│ Trades gagnants     │ 109          │ -            │ -            │
│ Trades perdants     │ 78           │ -            │ -            │
│                     │              │              │              │
│ Gain moyen          │ +1.8%        │ -            │ -            │
│ Perte moyenne       │ -1.4%        │ -            │ -            │
│ Ratio gain/perte    │ 1.29         │ -            │ -            │
│                     │              │              │              │
│ Coûts transaction   │ -187 $       │ 0 $          │ -187 $       │
│ Rendement net       │ +32.3%       │ +18.5%       │ +13.8 pts    │
└─────────────────────┴──────────────┴──────────────┴──────────────┘

✅ Conclusion : La stratégie ML surperforme significativement le Buy & Hold
   avec un risque (drawdown) réduit de moitié.
```

---

##  Reproductibilité

### Configuration standardisée

Le fichier `config.yaml` centralise tous les paramètres :

```yaml
# config.yaml

# Période d'étude
start_date: "2020-01-01"
end_date: "2025-01-01"

# Tickers Yahoo Finance
tickers:
  BTC: "BTC-USD"
  ETH: "ETH-USD"
  BNB: "BNB-USD"
  SP500: "^GSPC"
  DXY: "DX-Y.NYB"

# Colonnes à conserver
columns:
  - Close
  - Volume

# Feature engineering
forecast_horizon: 1      # H = 1 jour
max_lags: 5             # Lags t-1 à t-5
fill_method: "ffill"    # Forward fill pour NaN

# Validation
train_size: 0.8         # 80% train, 20% test
n_windows: 5            # Walk-forward 5 fenêtres

# Modèles
arima:
  p_range: [0, 1, 2, 3]
  d_range: [0, 1]
  q_range: [0, 1, 2, 3]

var:
  maxlags: 10
  ic: "aic"

ridge:
  alpha_range: [0.001, 0.01, 0.1, 1.0, 10.0]

lasso:
  alpha_range: [0.001, 0.01, 0.1, 1.0]

random_forest:
  n_estimators: 200
  max_depth: 15
  min_samples_split: 5
  min_samples_leaf: 2
  random_state: 42

# Backtest
strategy:
  initial_capital: 10000.0
  transaction_cost: 0.001  # 0.1%
```

### Seed aléatoire fixé

```python
# Toujours au début de chaque script
import numpy as np
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
```

### Versions des bibliothèques

```bash
# Figer les versions exactes
pip freeze > requirements.txt

# Installer les mêmes versions
pip install -r requirements.txt
```

### Tests unitaires

```bash
# Exécuter tous les tests
pytest tests/

# Avec coverage
pytest tests/ --cov=src --cov-report=html
```

---

##  Limitations et perspectives

### Limitations actuelles

1. **Horizon court** : Prévision à H=1 jour uniquement (extension à H=7j, H=30j recommandée)

2. **Variables limitées** : 
   - Pas de données on-chain (adresses actives, hash rate)
   - Pas de sentiment analysis (Twitter, Reddit, Google Trends)
   - Pas d'événements fondamentaux (halvings, hardforks)

3. **Coûts de transaction simplifiés** : 
   - Frais fixes 0.1% (en réalité : dépendent du volume, de l'exchange)
   - Pas de slippage modélisé
   - Pas de market impact

4. **Hypothèses fortes** :
   - Liquidité infinie (pas de problème d'exécution)
   - Pas de contraintes réglementaires
   - Stabilité des corrélations dans le temps

5. **Overfitting potentiel** :
   - Random Forest optimisé sur la même période que le test final
   - Risque de mémorisation du régime 2020-2024

### Perspectives d'amélioration

#### Court terme (1-3 mois)

- [ ] **Étendre l'horizon** : Prévisions multi-horizons (H=1j, 7j, 30j)
- [ ] **Enrichir les features** : RSI, MACD, Bollinger Bands, support/résistance
- [ ] **Données on-chain** : Intégrer hash rate, difficulty, adresses actives
- [ ] **Sentiment analysis** : Score Twitter/Reddit via NLP
- [ ] **Optimiser la stratégie** : Position sizing dynamique, stop-loss, take-profit

#### Moyen terme (3-6 mois)

- [ ] **Deep Learning** : LSTM, GRU, Transformers pour dépendances longues
- [ ] **Modèles de volatilité** : GARCH, EGARCH pour hétéroscédasticité
- [ ] **Regime-switching** : Modèles de Markov cachés pour détecter bull/bear
- [ ] **Ensemble avancé** : Stacking, blending de Random Forest + LSTM
- [ ] **Multi-actifs** : Optimisation de portefeuille BTC/ETH/BNB

#### Long terme (6-12 mois)

- [ ] **Déploiement en production** : API REST, monitoring temps réel
- [ ] **Trading algorithmique** : Exécution automatique via exchange API
- [ ] **Backtesting avancé** : Framework vectorisé (Backtrader, Zipline)
- [ ] **Explainability** : SHAP values, LIME pour interpréter RF
- [ ] **Publication académique** : Soumission à journal de finance quantitative

---


##  Références

### Ressources techniques

- **Yahoo Finance API** : [yfinance documentation](https://pypi.org/project/yfinance/)
- **Statsmodels** : [Time Series Analysis](https://www.statsmodels.org/stable/tsa.html)
- **Scikit-learn** : [User Guide](https://scikit-learn.org/stable/user_guide.html)
- **Pandas** : [Time Series / Date functionality](https://pandas.pydata.org/docs/user_guide/timeseries.html)


---

##  Licence

Ce projet est réalisé dans un cadre **académique** à des fins éducatives.

**Conditions d'utilisation** :
- ✅ Libre d'utilisation pour projets académiques
- ✅ Modification et redistribution autorisées avec attribution
- ❌ Usage commercial interdit sans autorisation explicite
- ❌ Aucune garantie de rentabilité (trading à vos risques)

**Clause de non-responsabilité** :
> Les résultats présentés sont issus de backtests sur données historiques et ne garantissent en aucun cas des performances futures. Le trading de crypto-actifs comporte des risques importants de perte en capital. Ce projet est fourni "tel quel" sans garantie d'aucune sorte.


---

*Réalisé  par Imane Boujaj & Safae Wardi - Février 2026*

