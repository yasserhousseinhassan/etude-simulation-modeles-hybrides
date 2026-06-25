# Étude et Simulation de Modèles Hybrides

Ce dépôt contient le travail de recherche et les simulations réalisés dans le cadre d'un mémoire de **Master 1 en Mathématiques et Applications (Spécialité : Mathématique et Application)** à l'**Université Le Havre Normandie**. 

Ce projet s'intéresse au couplage de deux approches de modélisation de dynamique des populations : les approches macroscopiques (continues via équations différentielles) et les approches microscopiques (discrètes via des modèles à base d'agents).

## Encadrement et Réalisation
* **Encadré par** : Nathalie Verdiere & Valentina Lanza
* **Réalisé par** : Yasser Houssein Hassan
* **Année universitaire** : 2022/2023

---

## Sommaire et Objectifs du Projet

### 1. Comparaison des Approches de Modélisation
* **Modélisations Continues (Macroscopiques)** : Utiles pour de grandes populations, formalisme mathématique rigoureux (systèmes d'équations différentielles ordinaires - EDO, ou équations aux dérivées partielles - EDP), résolutions numériques rapides (Runge-Kutta, différences finies). Cependant, perte d'informations individuelles et inadaptabilité aux événements discrets/changements brusques.
* **Modélisations à Base d'Agents (Microscopiques)** : Reposent sur des règles de comportement individuel et d'interaction locale. Très réalistes et adaptées aux petits groupes, mais complexes à calibrer et gourmandes en ressources de calcul.
* **Couplage Hybride** : Utiliser les deux échelles en couplant des équations différentielles ordinaires (EDO) à un processus microscopique discret à base d'agents le long d'une chronologie commune.

### 2. Cadre Théorique d'un Modèle Hybride Abstrait
Construction d'une classe abstraite de modèles hybrides :
* Partie continue (macroscopique) : $\dot{X}(t) = F(X(t), \lambda_s)$ pour $t_s < t \leq t_{s+1}$.
* Partie discrète (microscopique) : $\lambda_{s+1} = G(X(t_{s+1}), \lambda_s)$.
* **Théorème 1** : Preuve de l'existence et de l'unicité d'une solution globale sous certaines hypothèses (Cauchy-Lipschitz, compacité, continuité).
* **Théorème 2** : Preuve de la continuité de la solution globale par rapport aux conditions initiales (stabilité/continuité uniforme sur intervalle de temps fini).

### 3. Application à l'Épidémiologie (Propagation de la Rougeole)
* Modélisation de la propagation de la rougeole au sein d'une population d'étudiants.
* **Partie macroscopique** : Modèle compartmentaux **SIR** (Susceptibles - Infectés - Retirés/Guéris).
* Étude qualitative des points d'équilibre :
  * Point d'équilibre trivial sans maladie ($W_1$).
  * Point d'équilibre endémique ($W_2$), dépendant du taux de transmission $\beta$.
  * Analyse de stabilité via la matrice Jacobienne et calcul des valeurs propres.
* **Partie microscopique** : Prise en compte de comportements individuels discrets (modèle à base d'agents) modifiant dynamiquement les paramètres épidémiologiques (comme le taux de transmission $\beta$).

## Structure des Fichiers
* `main.tex` : Le code source LaTeX du mémoire académique.
* `Etude_et_simulation_des_modèles_hybrides__1_.pdf` : Le mémoire final compilé au format PDF.
* Images et diagrammes de simulation (dans le dossier racine, par exemple `ULHN.png`, `UST.png`, `IMG_0062.jpg`, etc.).

---
*Université Le Havre Normandie (ULHN)*
