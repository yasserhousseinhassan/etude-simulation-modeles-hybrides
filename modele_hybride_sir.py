# -*- coding: utf-8 -*-
"""
============================================================================
Étude et simulation de modèles hybrides — Couplage EDO / agents (SIR)
============================================================================

Implémentation d'un modèle hybride couplant :
    - une partie MACROSCOPIQUE continue (système d'EDO de type SIR) ;
    - une partie MICROSCOPIQUE discrète (modèle à base d'agents) qui
      réévalue périodiquement le taux de transmission β en fonction des
      comportements individuels (port du masque, distanciation...).

Structure formelle du modèle hybride (mémoire de M1) :
    Continu :   Ẋ(t) = F(X(t), λ_s)        pour t_s < t ≤ t_{s+1}
    Discret :   λ_{s+1} = G(X(t_{s+1}), λ_s)

Application : propagation de la rougeole dans une population étudiante.

Modèle SIR normalisé (S + I + R = 1) :
    dS/dt = -β S I
    dI/dt =  β S I - γ I
    dR/dt =  γ I

Nombre de reproduction de base :  R0 = β / γ.

Auteur : Yasser Houssein Hassan
Encadrement : Nathalie Verdière & Valentina Lanza (ULHN, 2022/2023)
Dépendances : numpy, scipy, matplotlib
============================================================================
"""

import sys
import numpy as np
from scipy.integrate import solve_ivp

# Sortie console en UTF-8 (symboles mathématiques : β, γ, λ, ∞...)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# matplotlib optionnel (sauvegarde des figures en PNG)
try:
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except ImportError:
    _HAS_PLT = False


# ---------------------------------------------------------------------------
# 1. Partie macroscopique : champ de vecteurs du modèle SIR
# ---------------------------------------------------------------------------
def champ_sir(t, y, beta, gamma):
    r"""F(X, λ) — système différentiel SIR.

    y = (S, I, R) ;  λ = (β)  ;  paramètre fixe γ.
    """
    S, I, R = y
    dS = -beta * S * I
    dI = beta * S * I - gamma * I
    dR = gamma * I
    return [dS, dI, dR]


def nombre_reproduction(beta, gamma):
    r"""Nombre de reproduction de base R0 = β / γ.

    R0 > 1 : l'épidémie se propage ; R0 < 1 : elle s'éteint.
    """
    return beta / gamma


# ---------------------------------------------------------------------------
# 2. Analyse qualitative — points d'équilibre et stabilité
# ---------------------------------------------------------------------------
def points_equilibre(beta, gamma):
    r"""Équilibres du modèle SIR (population normalisée).

    W1 : équilibre sans maladie  (S*, I*, R*) = (1, 0, 0).
    W2 : équilibre endémique, atteint au seuil  S* = γ/β = 1/R0.
    """
    s_star = gamma / beta  # seuil épidémique
    return {
        "W1_sans_maladie": (1.0, 0.0, 0.0),
        "seuil_S*": s_star,
        "endemique_si_R0>1": nombre_reproduction(beta, gamma) > 1,
    }


def jacobienne_sir(S, I, beta, gamma):
    r"""Matrice jacobienne de F évaluée en (S, I) (variables S, I) ;
    ses valeurs propres déterminent la stabilité locale de l'équilibre."""
    J = np.array([
        [-beta * I, -beta * S],
        [beta * I,  beta * S - gamma],
    ])
    return J, np.linalg.eigvals(J)


# ---------------------------------------------------------------------------
# 3. Partie microscopique : règle de mise à jour à base d'agents
# ---------------------------------------------------------------------------
def maj_comportementale(beta, I, seuil_alerte=0.05, reduction=0.25, beta0=None, rng=None):
    r"""λ_{s+1} = G(X(t_{s+1}), λ_s).

    Modèle à base d'agents simplifié : lorsque la prévalence I dépasse un
    seuil d'alerte, une fraction des individus adopte des comportements de
    précaution, ce qui RÉDUIT le taux de transmission β. À l'inverse, sous
    le seuil, le relâchement fait remonter β vers sa valeur initiale β0.
    """
    if rng is None:
        rng = np.random.default_rng()
    if beta0 is None:
        beta0 = beta

    if I > seuil_alerte:
        # adoption stochastique de précautions (hétérogénéité comportementale)
        adoption = reduction * (0.8 + 0.4 * rng.random())
        beta_new = beta * (1.0 - adoption)
    else:
        # relâchement progressif : retour de 10 % vers β0
        beta_new = beta + 0.10 * (beta0 - beta)
    return max(beta_new, 1e-6)


# ---------------------------------------------------------------------------
# 4. Intégration du modèle HYBRIDE le long d'une chronologie commune
# ---------------------------------------------------------------------------
def simuler_hybride(S0=0.99, I0=0.01, R0_init=0.0,
                    beta0=0.6, gamma=0.2,
                    t_final=120.0, dt_switch=5.0, graine=0):
    r"""Intègre le couplage EDO/agents sur [0, t_final].

    À chaque instant de commutation t_s (tous les dt_switch jours), la
    partie discrète recalcule β à partir de l'état courant, puis la partie
    continue est intégrée par Runge-Kutta (RK45) jusqu'à t_{s+1}.

    Retourne (t, S, I, R, beta_t).
    """
    rng = np.random.default_rng(graine)
    n_switch = int(round(t_final / dt_switch))

    t_all, S_all, I_all, R_all, beta_all = [], [], [], [], []
    y = [S0, I0, R0_init]
    beta = beta0

    for s in range(n_switch):
        t0, t1 = s * dt_switch, (s + 1) * dt_switch
        sol = solve_ivp(champ_sir, (t0, t1), y, args=(beta, gamma),
                        method="RK45", dense_output=False,
                        t_eval=np.linspace(t0, t1, 25))
        t_all.append(sol.t)
        S_all.append(sol.y[0]); I_all.append(sol.y[1]); R_all.append(sol.y[2])
        beta_all.append(np.full_like(sol.t, beta))

        y = sol.y[:, -1].tolist()                 # état au point de commutation
        beta = maj_comportementale(beta, y[1],    # règle microscopique
                                   beta0=beta0, rng=rng)

    return (np.concatenate(t_all), np.concatenate(S_all),
            np.concatenate(I_all), np.concatenate(R_all),
            np.concatenate(beta_all))


# ---------------------------------------------------------------------------
# Modèle continu pur (référence, sans couplage)
# ---------------------------------------------------------------------------
def simuler_continu(S0=0.99, I0=0.01, R0_init=0.0, beta=0.6, gamma=0.2, t_final=120.0):
    sol = solve_ivp(champ_sir, (0, t_final), [S0, I0, R0_init],
                    args=(beta, gamma), method="RK45",
                    t_eval=np.linspace(0, t_final, 400))
    return sol.t, sol.y[0], sol.y[1], sol.y[2]


# ---------------------------------------------------------------------------
# Visualisation : dynamique SIR continue vs hybride + évolution de β
# ---------------------------------------------------------------------------
def tracer_resultats(fichier="figure_sir_hybride.png", beta0=0.6, gamma=0.2):
    if not _HAS_PLT:
        print("  (matplotlib absent : graphique ignoré)")
        return
    t, S, I, R = simuler_continu(beta=beta0, gamma=gamma)
    th, Sh, Ih, Rh, bh = simuler_hybride(beta0=beta0, gamma=gamma)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # (a) Compartiments SIR : continu (traits pleins) vs hybride (infectés)
    ax1.plot(t, S, "b-", label="S (continu)")
    ax1.plot(t, I, "r-", label="I (continu)")
    ax1.plot(t, R, "g-", label="R (continu)")
    ax1.plot(th, Ih, "r--", lw=2, label="I (hybride)")
    ax1.fill_between(th, 0, Ih, color="red", alpha=0.08)
    ax1.set_title(f"Dynamique SIR — $R_0$ = {beta0/gamma:.1f}")
    ax1.set_xlabel("Temps (jours)"); ax1.set_ylabel("Proportion de la population")
    ax1.legend(); ax1.grid(alpha=0.3)
    ax1.annotate(f"Pic continu = {I.max():.2f}", xy=(t[I.argmax()], I.max()),
                 xytext=(t[I.argmax()] + 15, I.max()),
                 arrowprops=dict(arrowstyle="->", color="gray"))

    # (b) Évolution du taux de transmission β (rétroaction comportementale)
    ax2.step(th, bh, "purple", where="post", lw=2)
    ax2.axhline(beta0, color="gray", ls=":", label=f"$\\beta_0$ = {beta0}")
    ax2.set_title("Taux de transmission $\\beta$ piloté par les agents")
    ax2.set_xlabel("Temps (jours)"); ax2.set_ylabel("$\\beta(t)$")
    ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(fichier, dpi=130)
    print(f"\n  Figure enregistrée : {fichier}")


# ---------------------------------------------------------------------------
# Démonstration
# ---------------------------------------------------------------------------
def _demonstration():
    beta0, gamma = 0.6, 0.2
    print("=" * 68)
    print("MODÈLE HYBRIDE SIR — couplage EDO / agents")
    print("=" * 68)
    print(f"  β0 = {beta0}, γ = {gamma}")
    print(f"  R0 = β0/γ = {nombre_reproduction(beta0, gamma):.2f}")
    print("\n  Points d'équilibre :")
    for k, v in points_equilibre(beta0, gamma).items():
        print(f"    {k:<22}: {v}")

    J, vp = jacobienne_sir(1.0, 0.0, beta0, gamma)  # stabilité de W1
    print(f"\n  Valeurs propres de la jacobienne en W1 = (1,0,0) : {np.round(vp, 4)}")
    print("  => W1 instable car une valeur propre est positive (R0 > 1).")

    print("\n  --- Simulation continue pure ---")
    t, S, I, R = simuler_continu(beta=beta0, gamma=gamma)
    print(f"    Pic épidémique : I_max = {I.max():.3f} à t = {t[I.argmax()]:.1f} j")
    print(f"    Taille finale de l'épidémie (R∞) = {R[-1]:.3f}")

    print("\n  --- Simulation HYBRIDE (β réévalué par les agents) ---")
    th, Sh, Ih, Rh, bh = simuler_hybride(beta0=beta0, gamma=gamma)
    print(f"    Pic épidémique : I_max = {Ih.max():.3f} à t = {th[Ih.argmax()]:.1f} j")
    print(f"    Taille finale de l'épidémie (R∞) = {Rh[-1]:.3f}")
    print(f"    β final après adaptation comportementale = {bh[-1]:.3f}")
    print("\n  => Le couplage microscopique APLATIT la courbe épidémique :")
    print(f"     réduction du pic = {(1 - Ih.max()/I.max())*100:.1f} %")

    tracer_resultats(beta0=beta0, gamma=gamma)


if __name__ == "__main__":
    _demonstration()
