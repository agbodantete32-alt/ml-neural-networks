# 🧠 Projets Machine Learning - Réseaux de Neurones

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Collection de projets académiques sur les **réseaux de neurones**, de l'implémentation from scratch à l'application d'architectures Transformer sur données financières.

> 📚 **Contexte** : Projets réalisés dans le cadre du cours CS109A (Data Science) - Harvard inspired - 2026

---

## 📋 Table des matières

- [Vue d'ensemble](#-vue-densemble)
- [Projets](#-projets)
  - [Notebook 1 : Fondamentaux des FFNN](#notebook-1--fondamentaux-des-ffnn)
  - [Notebook 2 : Régularisation et Optimisation](#notebook-2--régularisation-et-optimisation)
  - [Notebook 3 : TFT sur Données Financières (Bonus)](#notebook-3--tft-sur-données-financières-bonus)
- [Technologies utilisées](#-technologies-utilisées)
- [Installation et utilisation](#-installation-et-utilisation)
- [Résultats clés](#-résultats-clés)
- [Compétences développées](#-compétences-développées)
- [Contact](#-contact)

---

## 🎯 Vue d'ensemble

Ce repository contient **3 notebooks Jupyter** progressifs explorant les réseaux de neurones :

| Notebook | Focus | Difficulté | Résultat clé |
|----------|-------|------------|--------------|
| **1** | Implémentation from scratch | ⭐⭐ | Amélioration 77.5% avec backprop |
| **2** | Régularisation & Optimisation | ⭐⭐⭐ | Réduction 90% écart train/test |
| **3** | TFT sur séries temporelles | ⭐⭐⭐⭐ | 24 features + analyse comparative |

**Progression pédagogique** :
```
NumPy (basics) → TensorFlow/Keras (framework) → PyTorch (avancé)
Tabular data → Tabular with regularization → Time series
```

---

## 📂 Projets

### Notebook 1 : Fondamentaux des FFNN

**Implémentation from scratch et validation avec TensorFlow/Keras**

#### 🎯 Objectifs
- Comprendre les mécanismes internes des réseaux de neurones
- Implémenter la propagation avant (forward pass) en NumPy pur
- Valider l'implémentation avec TensorFlow/Keras
- Observer l'effet de la backpropagation sur la performance

#### 📊 Dataset
- **California Housing** (scikit-learn)
- 200 exemples, 1 feature (MedInc)
- Tâche : Régression (prédire prix des maisons)

#### 🔑 Highlights
- ✅ Fonction `myFFNN()` générale (N neurones)
- ✅ Validation parfaite NumPy vs Keras (différence < 10^-6)
- ✅ **Amélioration de 77.5%** de la loss avec backpropagation
- ✅ Analyse de l'impact du nombre de neurones (1 → 20)

#### 💻 Code
```python
# Exemple : Forward pass avec 2 neurones
def myFFNN(X, W1, Wo):
    l1 = np.append(X, np.ones((len(X), 1)), axis=1)
    a1 = np.dot(W1, l1.T)
    h1 = np.maximum(0, a1)  # ReLU
    H = np.append(h1.T, np.ones((len(X), 1)), axis=1).T
    return np.dot(Wo, H).T
```

#### 📈 Résultats
| Configuration | Loss | Commentaire |
|---------------|------|-------------|
| Poids manuels | 3.13 | Baseline sans optimisation |
| Après backprop | 0.69 | **-77.5%** |

---

### Notebook 2 : Régularisation et Optimisation

**Techniques avancées pour éviter l'overfitting et améliorer la convergence**

#### 🎯 Objectifs
- Identifier et comprendre l'underfitting et l'overfitting
- Appliquer la régularisation L2 pour améliorer la généralisation
- Explorer l'impact des hyperparamètres SGD (learning rate, momentum)

#### 📊 Dataset
- **California Housing** (complet)
- 20,640 exemples, 8 features
- Train/Test split : 80/20
- Normalisation + gestion outliers

#### 🔑 Highlights
- ✅ Démonstration des 3 régimes : underfit / good fit / overfit
- ✅ **Régularisation L2** : Réduction de 90% de l'écart train/test
- ✅ **Learning rate** : Impact critique démontré (0.001 vs 0.01 vs 0.1)
- ✅ **Momentum** : Amélioration de 11% de la performance

#### 📈 Résultats

**Comparaison des régimes** :
| Modèle | Architecture | Train Loss | Test Loss | Écart |
|--------|--------------|------------|-----------|-------|
| Underfit | 5 neurons | 0.30 | 0.30 | 0.00 |
| Good Fit | 50+50 | 0.16 | 0.20 | 0.04 |
| Overfit | 100+100+100 | 0.10 | 0.21 | 0.11 |

**Impact de la régularisation L2** :
| Modèle | Train | Test | Écart | Réduction |
|--------|-------|------|-------|-----------|
| Sans L2 | 0.08 | 0.24 | 0.16 | - |
| Avec L2 (λ=0.01) | 0.23 | 0.24 | 0.01 | **-90%** |

**Impact du learning rate** :
- LR = 0.1 (trop grand) → Instabilité, oscillations
- LR = 0.01 (optimal) → Convergence rapide ✅
- LR = 0.001 (trop petit) → Convergence lente

---

### Notebook 3 : TFT sur Données Financières (Bonus)

**Application des Temporal Fusion Transformers aux séries temporelles financières**

#### 🎯 Objectifs
- Appliquer une architecture Transformer aux données boursières
- Feature engineering avancé (analyse technique)
- Comprendre les différences FFNN classiques vs architectures temporelles
- Établir un baseline et comparer les approches

#### 📊 Dataset
- **Apple Inc. (AAPL)** - Yahoo Finance
- **1,247 jours** de données (2020-2024)
- OHLCV (Open, High, Low, Close, Volume)
- Prix : $55 → $257 (+367% sur 5 ans)

#### 🔑 Highlights
- ✅ **24 features construites** (temporelles, dérivées, moyennes mobiles)
- ✅ **171 séquences d'entraînement** (17 jours contexte → 5 jours prédiction)
- ✅ **Baseline établi** : MAE = 2.86 (persistence forecast)
- ✅ **Analyse comparative** approfondie FFNN vs TFT
- ⚠️ Problème technique : Incompatibilité versions pytorch-lightning/pytorch-forecasting

#### 💡 Features créées

**Temporelles** :
- `cat_month`, `cat_year`, `cat_day` : Saisonnalité
- `time_idx` : Index temporel (obligatoire pour TFT)

**Dérivées** :
- `log_open` : Stabilise variance
- `close_open` : Rendement intrajournalier
- `day_up` : Momentum binaire (bull/bear day)

**Moyennes mobiles** :
- `avg_last_5_days` : Trend court-terme
- `avg_last_10_days` : Trend moyen-terme

#### 📈 Configuration TFT
```python
TimeSeriesDataSet(
    max_encoder_length=17,      # 17 jours de contexte
    max_prediction_length=5,    # Prédire 5 jours
    target="Open",              # Prix d'ouverture
    static_categoricals=[...],  # Features statiques
    time_varying_unknown=[...], # Prix (à prédire)
)
```

#### 🔬 Analyse comparative

| Aspect | FFNN | TFT |
|--------|------|-----|
| **Mémoire temporelle** | ❌ | ✅ LSTM |
| **Attention** | ❌ | ✅ Multi-head |
| **Output** | 1 valeur | 7 quantiles |
| **Paramètres** | ~3k | ~98k |
| **Use case** | Données tabulaires | Séries temporelles |

---

## 🛠️ Technologies utilisées

### Langages & Frameworks
- ![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white) **Python 3.8+**
- ![NumPy](https://img.shields.io/badge/NumPy-1.24+-blue?logo=numpy) **NumPy** - Implémentation from scratch
- ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow) **TensorFlow/Keras** - Framework principal
- ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch) **PyTorch** - TFT et séries temporelles

### Librairies spécialisées
- **pytorch-forecasting** - Temporal Fusion Transformer
- **pytorch-lightning** - Training framework
- **yfinance** - Données financières Yahoo Finance
- **scikit-learn** - Preprocessing et datasets

### Visualisation & Analyse
- **Matplotlib** - Graphiques
- **Pandas** - Manipulation de données
- **Jupyter Notebook** - Environnement de développement

---

## 📥 Installation et utilisation

### Prérequis
```bash
Python 3.8 ou supérieur
pip ou conda
```

### Installation

#### 1. Cloner le repository
```bash
git clone https://github.com/[ton-username]/ml-neural-networks.git
cd ml-neural-networks
```

#### 2. Créer un environnement virtuel (recommandé)
```bash
# Option 1 : venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Option 2 : conda
conda create -n ml-projects python=3.8
conda activate ml-projects
```

#### 3. Installer les dépendances

**Pour Notebooks 1 & 2 (TensorFlow)** :
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow jupyter
```

**Pour Notebook 3 (PyTorch + TFT)** :
```bash
pip install torch pytorch-lightning==1.9.5 pytorch-forecasting yfinance
```

### Utilisation

#### Lancer Jupyter Notebook
```bash
jupyter notebook
```

#### Exécuter les notebooks
1. Ouvrir le notebook souhaité (`.ipynb`)
2. Exécuter toutes les cellules : `Cell > Run All`
3. Les résultats et graphiques s'afficheront

#### Structure des fichiers
```
ml-neural-networks/
│
├── README.md
├── requirements.txt
│
├── Notebook_1_Fondamentaux_FFNN.ipynb
├── Notebook_2_Regularisation_Optimisation.ipynb
├── Notebook_3_TFT_Finance_BONUS.ipynb
│
└── data/
    └── apple_stock_preprocessed.csv (généré par Notebook 3)
```

---

## 📊 Résultats clés

### 🏆 Performances

| Notebook | Métrique | Avant | Après | Amélioration |
|----------|----------|-------|-------|--------------|
| **1** | Loss MSE | 3.13 | 0.69 | **-77.5%** |
| **2** | Écart train/test | 0.16 | 0.016 | **-90%** |
| **2** | Performance (momentum) | 0.210 | 0.187 | **+11%** |
| **3** | Features créées | 8 (OHLCV) | 24 | **+200%** |

### 📈 Insights

**Notebook 1** :
- La backpropagation est **essentielle** : amélioration de 77.5%
- Plus de neurones ≠ meilleure performance sans optimisation
- Validation NumPy vs Keras : différence < 10^-6

**Notebook 2** :
- **Pattern d'overfitting** : Train descend, Test stagne
- Régularisation L2 (λ=0.01) réduit l'écart de 90%
- Learning rate est l'hyperparamètre le plus critique
- Momentum (0.9) améliore presque toujours la convergence

**Notebook 3** :
- Séries temporelles nécessitent architectures spécialisées
- Feature engineering = 50% du travail en finance
- Baseline (persistence) : MAE = 2.86 → difficile à battre
- TFT : 32× plus de paramètres que FFNN, mais adapté au contexte temporel

---

## 🎓 Compétences développées

### Techniques
- ✅ **Implémentation from scratch** (NumPy)
- ✅ **Frameworks modernes** (TensorFlow, PyTorch)
- ✅ **Régularisation** (L1, L2, Dropout concepts)
- ✅ **Optimisation** (SGD, Adam, momentum, learning rate)
- ✅ **Feature engineering** (séries temporelles, finance)
- ✅ **Preprocessing** (normalisation, gestion outliers)

### Conceptuelles
- ✅ Backpropagation et descente de gradient
- ✅ Overfitting vs Underfitting
- ✅ Train/Test split et validation
- ✅ Architectures temporelles (LSTM, Attention, Transformer)
- ✅ Quantile regression
- ✅ Analyse technique financière

### Méthodologiques
- ✅ Établir un baseline avant modèle complexe
- ✅ Visualisation des courbes d'apprentissage
- ✅ Justification de chaque choix technique
- ✅ Documentation et communication scientifique
- ✅ Debug et gestion de problèmes techniques

---

## 📚 Références

### Cours et inspirations
- Harvard CS109A - Data Science
- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) - Michael Nielsen
- [Deep Learning Specialization](https://www.deeplearning.ai/) - Andrew Ng

### Papers
- Lim et al. (2021) - [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363)
- Goodfellow et al. (2016) - Deep Learning (MIT Press)

### Bibliothèques
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [pytorch-forecasting](https://pytorch-forecasting.readthedocs.io/)

---

## 🔮 Améliorations futures

### Court terme
- [ ] Résoudre problème compatibilité pytorch-lightning
- [ ] Entraîner TFT complet et comparer avec baseline
- [ ] Ajouter dropout et early stopping

### Moyen terme
- [ ] Tester sur multiple tickers (TSLA, GOOGL, BTC)
- [ ] Implémenter LSTM vanilla pour comparaison
- [ ] Ajouter features : RSI, MACD, Bollinger Bands
- [ ] Backtesting avec stratégie de trading

### Long terme
- [ ] Multi-modal : Prix + News sentiment
- [ ] Reinforcement Learning pour agent de trading
- [ ] Déploiement en production (API)
- [ ] Portfolio optimization

---

## 📄 License

Ce projet est sous licence MIT - voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

## 👤 Contact

**Tete Innocents AGBODAN**

- LinkedIn : [linkedin.com/in/tete-innocents-agbodan](https://www.linkedin.com/in/tete-innocents-agbodan-085b9b313)
- GitHub : [github.com/[tete-innocents-agbodan]](https://github.com/[ton-username])
- Email : agbodantete32@gmail.com

---

## ⭐ Si ce projet t'a plu

N'hésite pas à mettre une étoile ⭐ sur ce repository !

---

## 🙏 Remerciements

- Harvard CS109A pour l'inspiration pédagogique
- Communauté open-source (TensorFlow, PyTorch, scikit-learn)
- Yahoo Finance pour les données financières
- Tous ceux qui contribuent à rendre l'éducation en ML accessible

---

<div align="center">

**Made with ❤️ and lots of ☕**

*Deep Learning is not magic, it's mathematics!*

</div>
