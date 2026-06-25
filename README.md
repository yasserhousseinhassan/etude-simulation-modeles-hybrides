# Étude et Simulation de Modèles Hybrides — Couplage Macro/Microscopique

> **Réalisé par :** Yasser Houssein Hassan
> **Encadré par :** Nathalie Verdière & Valentina Lanza
> **Institution :** Université Le Havre Normandie (ULHN) — Master 1 Mathématiques et Applications
> **Année universitaire :** 2022 / 2023

Ce mémoire de recherche étudie le **couplage hybride** de deux paradigmes de modélisation de la dynamique des populations : l'approche **macroscopique** continue (équations différentielles) et l'approche **microscopique** discrète (modèles à base d'agents). Le cadre est appliqué à l'**épidémiologie mathématique** (propagation de la rougeole en milieu étudiant).

---

## 1. Motivation : deux échelles, deux paradigmes

| | Macroscopique (continu) | Microscopique (agents) |
|---|---|---|
| **Formalisme** | EDO / EDP | Règles de comportement individuel |
| **Échelle** | Grandes populations | Petits groupes, interactions locales |
| **Résolution** | Runge-Kutta, différences finies (rapide) | Simulation événementielle (coûteuse) |
| **Réalisme** | Moyenne de champ, perte de l'individu | Hétérogénéité, événements discrets |
| **Limite** | Inadapté aux ruptures brusques | Calibrage difficile, lourd numériquement |

L'**approche hybride** exploite les forces des deux : la dynamique de fond est intégrée en continu, tandis que des **règles discrètes** réévaluent périodiquement les paramètres du système (ici le taux de transmission), capturant ainsi les changements de comportement individuels.

---

## 2. Cadre théorique d'un modèle hybride abstrait

On définit une classe abstraite de systèmes hybrides articulant un état continu $X(t) \in \mathbb{R}^n$ et un paramètre discret $\lambda_s$, le long d'une chronologie commune $t_0 < t_1 < \dots < t_s < \dots$ :

$$
\begin{cases}
\dot{X}(t) = F\!\left(X(t), \lambda_s\right), & t_s < t \leq t_{s+1} \quad \text{(dynamique continue)}\\[4pt]
\lambda_{s+1} = G\!\left(X(t_{s+1}), \lambda_s\right) & \text{(mise à jour discrète)}
\end{cases}
$$

Deux résultats fondamentaux sont démontrés dans le mémoire :

- **Théorème 1 (existence & unicité).** Sous des hypothèses de continuité, de compacité du domaine et de Lipschitz-continuité de $F$ (théorème de Cauchy-Lipschitz appliqué sur chaque intervalle $]t_s, t_{s+1}]$), le système hybride admet une **unique solution globale**.
- **Théorème 2 (continuité).** La solution globale dépend continûment des conditions initiales (continuité uniforme sur tout intervalle de temps fini), garantissant la **stabilité** du couplage.

---

## 3. Application épidémiologique : le modèle SIR

### 3.1 Partie macroscopique — système SIR

La population (normalisée, $S + I + R = 1$) est répartie en **S**usceptibles, **I**nfectés et **R**établis :

$$
\begin{cases}
\dfrac{dS}{dt} = -\beta\, S\, I \\[6pt]
\dfrac{dI}{dt} = \beta\, S\, I - \gamma\, I \\[6pt]
\dfrac{dR}{dt} = \gamma\, I
\end{cases}
$$

où $\beta$ est le **taux de transmission** et $\gamma$ le **taux de guérison**. Le **nombre de reproduction de base** est :

$$R_0 = \frac{\beta}{\gamma}.$$

### 3.2 Analyse qualitative des équilibres

- **Équilibre sans maladie** $W_1 = (1, 0, 0)$ : stable si $R_0 < 1$, **instable** si $R_0 > 1$.
- **Seuil épidémique** : $S^\ast = \gamma / \beta = 1/R_0$. L'épidémie croît tant que $S > S^\ast$.
- **Stabilité locale** : analyse via les **valeurs propres de la matrice jacobienne**

$$J = \begin{pmatrix} -\beta I & -\beta S \\ \beta I & \beta S - \gamma \end{pmatrix}.$$

En $W_1$, les valeurs propres sont $0$ et $\beta - \gamma$ ; le signe de $\beta - \gamma$ (donc $R_0 - 1$) décide de la propagation.

### 3.3 Partie microscopique — règle comportementale à base d'agents

Le couplage discret réévalue $\beta$ à chaque instant de commutation : lorsque la **prévalence** $I$ dépasse un seuil d'alerte, une fraction (stochastique, hétérogène) des individus adopte des comportements de précaution qui **réduisent** $\beta$ ; en deçà du seuil, le relâchement fait remonter $\beta$ vers sa valeur initiale.

$$\beta_{s+1} = G(I_s, \beta_s) = \begin{cases} \beta_s\,(1 - \rho_s), & I_s > I_{\text{alerte}} \\ \beta_s + 0.1\,(\beta_0 - \beta_s), & \text{sinon} \end{cases}$$

---

## 4. Présentation du code Python

L'implémentation se trouve dans **`modele_hybride_sir.py`** (intégration `scipy.integrate.solve_ivp`, schéma RK45).

### 4.1 Champ de vecteurs SIR (partie continue $F$)

```python
def champ_sir(t, y, beta, gamma):
    S, I, R = y
    dS = -beta * S * I
    dI =  beta * S * I - gamma * I
    dR =  gamma * I
    return [dS, dI, dR]
```

### 4.2 Règle de mise à jour à base d'agents (partie discrète $G$)

```python
def maj_comportementale(beta, I, seuil_alerte=0.05, reduction=0.25, beta0=None, rng=None):
    if I > seuil_alerte:                      # alerte épidémique
        adoption = reduction * (0.8 + 0.4 * rng.random())   # hétérogénéité
        return max(beta * (1.0 - adoption), 1e-6)
    return beta + 0.10 * (beta0 - beta)        # relâchement progressif
```

### 4.3 Boucle de couplage hybride (chronologie commune)

```python
for s in range(n_switch):
    t0, t1 = s * dt_switch, (s + 1) * dt_switch
    sol = solve_ivp(champ_sir, (t0, t1), y, args=(beta, gamma), method="RK45")
    y    = sol.y[:, -1].tolist()                  # état au point de commutation
    beta = maj_comportementale(beta, y[1], beta0=beta0, rng=rng)  # mise à jour λ
```

### 4.4 Exécution

```bash
pip install numpy scipy matplotlib
python modele_hybride_sir.py
```

Le script calcule $R_0$, les points d'équilibre, les valeurs propres de la jacobienne (stabilité de $W_1$), puis compare la **simulation continue pure** à la **simulation hybride**, quantifiant l'**aplatissement de la courbe épidémique** induit par l'adaptation comportementale. Une figure est enregistrée sous `figure_sir_hybride.png`.

### 4.5 Visualisation

![Dynamique SIR continue vs hybride](figure_sir_hybride.png)

*À gauche :* les compartiments $S$, $I$, $R$ du modèle continu, et la courbe des infectés du modèle hybride (pointillés). Le couplage comportemental réduit le pic d'environ 47 %. *À droite :* l'évolution en escalier du taux de transmission $\beta$, piloté par la règle microscopique (chute en phase d'alerte, remontée en phase de relâchement).

---

## 5. Résultat principal

Le couplage microscopique reproduit qualitativement le phénomène observé lors des épidémies réelles : la réaction comportementale de la population (déclenchée par la perception du risque) **abaisse le pic épidémique** et étale l'épidémie dans le temps — exactement la logique du *flatten the curve*. Le modèle hybride capture cette rétroaction que le modèle continu pur, à $\beta$ constant, ne peut représenter.

---

## 6. Structure du dépôt

| Fichier | Description |
|---|---|
| `modele_hybride_sir.py` | Simulation Python du couplage EDO/agents (SIR hybride). |
| `figure_sir_hybride.png` | Figure générée : dynamique SIR continue vs hybride + évolution de β. |
| `main.tex` | Code source LaTeX du mémoire. |
| `Etude_et_simulation_des_modèles_hybrides__1_.pdf` | Mémoire compilé. |
| `*.png`, `*.jpg` | Figures de simulation (SIR, diagrammes de phase, etc.). |
| `README.md` | Le présent document. |

---

## Références

- Kermack, W. O. & McKendrick, A. G. (1927). *A Contribution to the Mathematical Theory of Epidemics*.
- Diekmann, O. & Heesterbeek, J. A. P. (2000). *Mathematical Epidemiology of Infectious Diseases*.
- Hethcote, H. W. (2000). *The Mathematics of Infectious Diseases*. SIAM Review.

---
*Université Le Havre Normandie (ULHN)*
