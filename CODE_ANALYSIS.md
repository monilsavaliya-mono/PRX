# Mathematical Errors in App.js - E(n,u) Calculation

## Issue 1: Wrong interpretation of `u` (CRITICAL)

### Current Code (WRONG):
```javascript
const u = (Math.log(Zp[mid]) - Math.log(Zm[mid])) / (2 * db); // ∂V/∂β
const E = b * u - V0; // conjugate
```

### Problems:
1. `u` is computed as the **numerical derivative** `∂V/∂β`
2. But `u` should represent **expected exit time** `E[T_exit]`
3. These are **dimensionally incompatible**:
   - `∂V/∂β` has dimension [inverse energy] 
   - `E[T_exit]` has dimension [time]

### Theory (from the paper):
The Legendre transform relationship should be:
$$V(n, \beta) = \sup_u \{ \beta \cdot u - E(n, u) \}$$

Where:
- **β** = control cost parameter
- **u** = E[T_exit] = expected exit time (the variable being transformed over)
- **E(n,u)** = minimum cost to achieve expected exit time u
- **V(n,β)** = value function (what you're computing with Thomas algorithm)

## Issue 2: Using finite difference as a proxy for exit time

The code tries to use:
```javascript
u = ∂V/∂β ≈ (V(n, β+db) - V(n, β-db)) / (2·db)
```

This is **wrong** because:
- By envelope theorem: `∂V/∂β = u*`, but **only at optimum**
- This gives the optimal exit time under cost β
- You cannot just swap them dimensionally
- The numerical gradient calculation itself is unstable near βc

## Issue 3: Missing Feynman-Kac validation

The MC code computes:
```javascript
logW.push(beta * exitTime);  // β·T_exit
Z_mc = E[exp(β·T_exit)]
```

This is the **uncontrolled** process. To validate E(n,u):
- You need to estimate E[T_exit] separately
- Then verify: V = β·E[T_exit] - E(n, E[T_exit])

---

## Correct Implementation:

### Step 1: Compute expected exit times via Monte Carlo
```javascript
function estimateExitTimes(N, k1, k2, nSamples) {
  const rng = makeLCG(31337);
  const exitTimes = [];
  
  for (let s = 0; s < nSamples; s++) {
    const { exitTime } = gillespie(N, k1, k2, null, 1e6, n0, rng);
    if (exitTime !== null) exitTimes.push(exitTime);
  }
  
  // Return histogram or quantiles
  return exitTimes.sort((a,b) => a-b);
}
```

### Step 2: Compute V via Thomas (CORRECT - you're doing this)
```javascript
function computeVandE(N, k1, k2, betaC, nMCsamples) {
  const points = [];
  
  for (let i = 2; i <= 48; i++) {
    const beta = (i/50) * betaC * 0.97;
    const Z = solveZ(N, k1, k2, beta);
    if (!Z) continue;
    
    // V is correct
    const V = Math.log(Z[n0]);
    
    // Estimate E[T_exit | uncontrolled] via MC
    const tExits = [];
    const rng = makeLCG(beta * 1000); // seed by beta
    for (let s = 0; s < nMCsamples; s++) {
      const { exitTime } = gillespie(N, k1, k2, null, 1e6, n0, rng);
      if (exitTime) tExits.push(exitTime);
    }
    const u = tExits.reduce((a,b) => a+b) / tExits.length;
    
    // Now compute E(n, u)
    const E = beta * u - V;
    
    points.push({ beta, u, E, V, Eu: E/u });
  }
  
  return points;
}
```

### Step 3: Validate with Feynman-Kac
The relationship you should verify:
$$\log Z(n, \beta) = \log E[e^{\beta \cdot T_{exit}}]_{k_0}$$

Where k_0 are **bare** rates (uncontrolled).

---

## Summary of Fixes Needed:

| Issue | Current | Should Be |
|-------|---------|-----------|
| `u` definition | ∂V/∂β | E[T_exit] estimated from MC |
| MC seed | Fixed (42) | Deterministic based on β |
| E computation | β·(∂V/∂β) - V | β·u - V where u is exit time |
| Validation | logZ_ex vs logZ_mc | V(β) = β·u*(β) - E(u*(β)) |

