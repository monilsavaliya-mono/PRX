"""
Reproduction of Figure 4(d) and 4(f) from:
  Horiguchi & Kobayashi, PRX Life 3, 033027 (2025)
  "Optimal Control of Stochastic Reaction Networks with
   Entropic Control Cost and Emergence of Mode-Switching Strategies"

System: Moran process (continuous-time)
  A + B --k1--> 2A     (nA increases by 1)
  A + B --k2--> 2B     (nA decreases by 1)
  propensity: h(nA) = nA * (N - nA) / N  (same for both)

Key ideas:
  1. KL-divergence control cost → HJB linearizes via Cole-Hopf: Z = exp(V)
  2. Linearized HJB (Eq. 37):  0 = beta*U(n)*Z(n) + L_k0 Z(n)
     → becomes a linear system (tridiagonal) → solve for Z
  3. Optimal rates (Eq. 32):   k†_r = k0_r * exp(∇_sr V) = k0_r * Z(n+sr)/Z(n)
  4. Simulate SSA with those optimal rates

Requirements:  numpy, matplotlib, scipy
Install:  pip install numpy matplotlib scipy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize


# ═══════════════════════════════════════════════════════════════════════════
#  STEP 1: Solve the value function Z = exp(V)
# ═══════════════════════════════════════════════════════════════════════════

def solve_Z(N, k1, k2, beta):
    """
    Solve the linearized HJB for the Moran process (Eq. 37 in paper):

        0 = beta * Z(nA) + [L_k0 Z](nA)   for nA in {1, ..., N-1}

    Expanding the generator L_k0:
        [L_k0 Z](nA) = k1*h*(Z(nA+1) - Z(nA)) + k2*h*(Z(nA-1) - Z(nA))

    Rearranging into a linear system A * Z_interior = rhs:
        row nA:  [beta - (k1+k2)*h]*Z(nA) + k1*h*Z(nA+1) + k2*h*Z(nA-1) = 0

    Boundary conditions (absorbing states, U_exit = 0):
        Z(0) = exp(beta * 0) = 1
        Z(N) = exp(beta * 0) = 1

    Parameters
    ----------
    N    : population size (number of individuals)
    k1   : uncontrolled rate for reaction A+B->2A
    k2   : uncontrolled rate for reaction A+B->2B
    beta : Lagrange multiplier (control strength, must be < beta_c)

    Returns
    -------
    Z : array of shape (N+1,), Z[nA] for nA = 0,1,...,N
    """
    n = N - 1  # interior states: nA = 1, ..., N-1

    A   = np.zeros((n, n))
    rhs = np.zeros(n)

    for i, nA in enumerate(range(1, N)):
        h = nA * (N - nA) / N          # propensity h(nA)

        # ── diagonal ──────────────────────────────────────────────────────
        A[i, i] = beta - (k1 + k2) * h

        # ── upper diagonal: coefficient of Z(nA+1) ────────────────────────
        if i < n - 1:
            A[i, i + 1] = k1 * h       # nA+1 is interior
        else:
            rhs[i] -= k1 * h           # nA+1 = N is absorbing → Z(N)=1

        # ── lower diagonal: coefficient of Z(nA-1) ────────────────────────
        if i > 0:
            A[i, i - 1] = k2 * h       # nA-1 is interior
        else:
            rhs[i] -= k2 * h           # nA-1 = 0 is absorbing → Z(0)=1

    # solve tridiagonal system
    Z_interior = np.linalg.solve(A, rhs)

    Z      = np.ones(N + 1)            # Z(0) = Z(N) = 1 (boundary)
    Z[1:N] = Z_interior
    return Z


# ═══════════════════════════════════════════════════════════════════════════
#  STEP 2: Find critical beta_c (value function diverges at beta_c)
# ═══════════════════════════════════════════════════════════════════════════

def compute_beta_c(N, k1, k2):
    """
    beta_c = smallest eigenvalue of M = -Q_non
    where Q_non is the generator restricted to interior states.

    Q_non has:
        diagonal:  -(k1+k2)*h(nA)
        upper:      k1 * h(nA)
        lower:      k2 * h(nA)

    So M = -Q_non has:
        diagonal:  +(k1+k2)*h(nA)
        upper:     -k1 * h(nA)
        lower:     -k2 * h(nA)

    The value function V = log(Z) diverges as beta -> beta_c
    because the linear system becomes singular at beta_c.
    """
    n = N - 1
    M = np.zeros((n, n))

    for i, nA in enumerate(range(1, N)):
        h = nA * (N - nA) / N
        M[i, i] = (k1 + k2) * h
        if i < n - 1:
            M[i, i + 1] = -k1 * h
        if i > 0:
            M[i, i - 1] = -k2 * h

    eigvals = np.real(np.linalg.eigvals(M))
    positive = eigvals[eigvals > 1e-12]
    return float(np.min(positive))


# ═══════════════════════════════════════════════════════════════════════════
#  STEP 3: Gillespie SSA under optimal KL control
# ═══════════════════════════════════════════════════════════════════════════

def ssa_optimal(N, k1, k2, Z, T_max, n0=1):
    """
    Gillespie SSA for Moran process with KL-optimal controlled rates.

    Optimal reaction rates (Eq. 32):
        k†_1(nA) = k1 * exp[V(nA+1) - V(nA)] = k1 * Z(nA+1) / Z(nA)
        k†_2(nA) = k2 * exp[V(nA-1) - V(nA)] = k2 * Z(nA-1) / Z(nA)

    SSA algorithm:
        1. Compute propensities: a_r = k†_r * h(nA)
        2. Total rate: a0 = sum(a_r)
        3. Waiting time: tau ~ Exp(a0)  →  tau = -log(u1) / a0
        4. Select reaction: pick r such that sum(a_{<r}) < u2*a0 <= sum(a_{<=r})
        5. Update state and time

    Parameters
    ----------
    N, k1, k2 : system parameters
    Z         : value function array exp(V), shape (N+1,)
    T_max     : simulation end time
    n0        : initial nA

    Returns
    -------
    times  : array of event times
    states : array of nA values after each event
    """
    t   = 0.0
    nA  = int(n0)
    ts  = [t]
    ns  = [nA]

    while t < T_max and 0 < nA < N:
        h   = nA * (N - nA) / N
        Zn  = max(Z[nA], 1e-300)        # guard against div by zero

        # controlled rates (Eq. 32)
        kr1 = k1 * Z[nA + 1] / Zn
        kr2 = k2 * Z[nA - 1] / Zn

        a1  = kr1 * h
        a2  = kr2 * h
        a0  = a1 + a2

        if a0 < 1e-15:
            break

        # draw waiting time (two independent uniforms)
        u1  = np.random.rand()
        u2  = np.random.rand()
        tau = -np.log(u1) / a0          # exponential waiting time
        t  += tau

        if t > T_max:
            ts.append(T_max)
            ns.append(nA)
            break

        # select reaction
        nA  = (nA + 1) if u2 < a1 / a0 else (nA - 1)
        ts.append(t)
        ns.append(nA)

    return np.array(ts), np.array(ns)


# ═══════════════════════════════════════════════════════════════════════════
#  STEP 4: Plot
# ═══════════════════════════════════════════════════════════════════════════

def main():
    # ── parameters (from paper) ───────────────────────────────────────────
    N      = 100                        # population size
    k2_0   = 1.0                        # uncontrolled k2
    gammas = [1.0, 1.25, 1.5, 1.75]    # selective advantage of A over B
    T_MAX  = 100.0                      # simulation time
    N_BETA = 10                         # number of beta values per panel
    N_TRAJ = 10                         # trajectories per beta (10*10=100 total)

    np.random.seed(42)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.patch.set_facecolor('#f9f9f9')
    cmap = cm.plasma

    for col, gamma in enumerate(gammas):
        k1_0   = gamma * k2_0
        beta_c = compute_beta_c(N, k1_0, k2_0)
        print(f"γ = {gamma:.2f}  |  β_c = {beta_c:.5f}")

        # beta values: equal spacing from near-0 to 0.95*beta_c
        betas = np.linspace(beta_c * 0.02, beta_c * 0.95, N_BETA)
        norm  = Normalize(vmin=0, vmax=beta_c)

        ax_V    = axes[0, col]          # top row:    value function
        ax_traj = axes[1, col]          # bottom row: trajectories
        nA_arr  = np.arange(1, N)       # x-axis for V plot

        for beta in betas:
            color = cmap(norm(beta))

            # ── solve Z and compute V ──────────────────────────────────
            try:
                Z     = solve_Z(N, k1_0, k2_0, beta)
                valid = np.all(np.isfinite(Z)) and np.all(Z[1:N] > 0)
            except np.linalg.LinAlgError:
                valid = False

            if not valid:
                Z = np.ones(N + 1)      # fallback: uncontrolled

            # plot value function V = log(Z)
            if valid:
                V = np.log(Z[1:N])
                ax_V.plot(nA_arr, V, color=color, lw=1.1, alpha=0.85)

            # ── simulate N_TRAJ SSA trajectories ──────────────────────
            for _ in range(N_TRAJ):
                ts, ns = ssa_optimal(N, k1_0, k2_0, Z, T_MAX, n0=1)
                ax_traj.plot(ts, ns, color=color, alpha=0.22, lw=0.55)

        # ── axes formatting ───────────────────────────────────────────
        for ax in [ax_V, ax_traj]:
            ax.set_facecolor('white')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_title(f'$\\gamma = {gamma}$', fontsize=12)

        ax_V.set_xlim([0, N])
        ax_V.set_xlabel('$n_A$', fontsize=10)
        if col == 0:
            ax_V.set_ylabel('$V(n,\\,\\beta)$', fontsize=10)

        ax_traj.set_xlim([0, T_MAX])
        ax_traj.set_ylim([0, N])
        ax_traj.set_xlabel('time', fontsize=10)
        if col == 0:
            ax_traj.set_ylabel('$n_A$', fontsize=10)

        # ── per-panel colorbar ────────────────────────────────────────
        sm   = cm.ScalarMappable(cmap=cmap, norm=norm)
        cbar = fig.colorbar(sm, ax=[ax_V, ax_traj],
                            fraction=0.035, pad=0.03, shrink=0.9)
        cbar.set_label('$\\beta$', fontsize=9)
        cbar.ax.tick_params(labelsize=7)
        cbar.ax.axhline(beta_c * 0.95, color='k', lw=1.2, ls='--')

    # ── row labels ────────────────────────────────────────────────────
    fig.text(0.005, 0.75, '(d)', fontsize=14, fontweight='bold')
    fig.text(0.005, 0.27, '(f)', fontsize=14, fontweight='bold')

    fig.suptitle(
        'Moran Process — KL Optimal Control\n'
        r'Reproduction of Fig. 4(d,f)  |  Horiguchi & Kobayashi, PRX Life 3, 033027 (2025)'
        '\n'
        r'$N=100,\; k_2^0=1.0,\; n_A(0)=1,\; T=100$   |   100 trajectories per panel',
        fontsize=10, y=1.02
    )

    plt.tight_layout(rect=[0.02, 0, 1, 1])
    plt.savefig('moran_prx_fig4.png', dpi=160, bbox_inches='tight')
    print("\nSaved → moran_prx_fig4.png")
    plt.show()


if __name__ == '__main__':
    main()