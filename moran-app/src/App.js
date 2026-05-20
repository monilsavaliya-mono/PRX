import { useState, useMemo, useCallback, useRef, useEffect } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine, Legend,
} from "recharts";

/* ═══════════════════════════════════════════════════════════════════════
   MATH CORE
   All O(N) using Thomas algorithm (tridiagonal solver) with Float64Array
   ═══════════════════════════════════════════════════════════════════════ */

/**
 * Solve linearised HJB via Cole-Hopf: (β·I + Ω⁰_non) Z = rhs
 * Equation per state nA ∈ {1..N-1}:
 *   [β - (k1+k2)·h]·Z(nA) + k1·h·Z(nA+1) + k2·h·Z(nA-1) = 0
 * BCs: Z(0) = Z(N) = 1  (exp(β·U_exit) with U_exit=0)
 * Returns Float64Array length N+1, or null if β ≥ βc
 */
function solveZ(N, k1, k2, beta) {
  const n = N - 1;
  const lo = new Float64Array(n); // sub-diagonal
  const di = new Float64Array(n); // main diagonal
  const up = new Float64Array(n); // super-diagonal
  const rh = new Float64Array(n); // RHS

  for (let i = 0; i < n; i++) {
    const nA = i + 1;
    const h  = nA * (N - nA) / N;          // propensity h(nA)
    di[i]    = beta - (k1 + k2) * h;       // diagonal
    if (i > 0)     lo[i] = k2 * h;         // lower: Z(nA-1) coeff
    else           rh[i] -= k2 * h;        // BC: Z(0)=1 moves to RHS
    if (i < n - 1) up[i] = k1 * h;         // upper: Z(nA+1) coeff
    else           rh[i] -= k1 * h;        // BC: Z(N)=1 moves to RHS
  }

  // Thomas forward elimination
  for (let i = 1; i < n; i++) {
    if (Math.abs(di[i - 1]) < 1e-300) return null;
    const m  = lo[i] / di[i - 1];
    di[i]   -= m * up[i - 1];
    rh[i]   -= m * rh[i - 1];
  }
  // Back substitution (reuse lo array for solution x)
  if (Math.abs(di[n - 1]) < 1e-300) return null;
  lo[n - 1] = rh[n - 1] / di[n - 1];
  for (let i = n - 2; i >= 0; i--)
    lo[i] = (rh[i] - up[i] * lo[i + 1]) / di[i];

  for (let i = 0; i < n; i++)
    if (!isFinite(lo[i]) || lo[i] <= 0) return null;

  const Z = new Float64Array(N + 1);
  Z[0] = 1; Z[N] = 1;
  for (let i = 0; i < n; i++) Z[i + 1] = lo[i];
  return Z;
}

/**
 * Find βc = smallest eigenvalue of M = −Ω⁰_non via binary search.
 * V(n,β) diverges as β → βc; the Thomas solver returns null at/above βc.
 */
function findBetaC(N, k1, k2) {
  // bracket: upper bound
  let lo = 0, hi = Math.max((k1 + k2) * N / 4, 0.01);
  while (hi < 1e8 && solveZ(N, k1, k2, hi) !== null) hi *= 2;
  if (solveZ(N, k1, k2, 1e-12) === null) return 1e-10;
  // bisect 64 times → precision ~1e-19
  for (let i = 0; i < 64; i++) {
    const mid = (lo + hi) / 2;
    if (solveZ(N, k1, k2, mid) !== null) lo = mid; else hi = mid;
    if (hi - lo < 1e-12) break;
  }
  return lo;
}

/**
 * Gillespie SSA.
 * Z = null  →  uncontrolled (bare rates k1, k2)
 * Z = array →  optimal control:  k†_r = k⁰_r · Z(nA ± 1) / Z(nA)
 * Returns { ts[], ns[], exitTime | null }
 */
function gillespie(N, k1, k2, Z, Tmax, n0, rng) {
  let t = 0, nA = n0 | 0;
  const ts = [0], ns = [nA];
  while (nA > 0 && nA < N && t < Tmax) {
    const h = nA * (N - nA) / N;
    let a1, a2;
    if (Z) {
      const Zn = Math.max(Z[nA], 1e-300);
      a1 = k1 * Z[nA + 1] / Zn * h;   // k†_1 · h
      a2 = k2 * Z[nA - 1] / Zn * h;   // k†_2 · h
    } else {
      a1 = k1 * h; a2 = k2 * h;
    }
    const a0 = a1 + a2;
    if (a0 < 1e-15) break;
    t -= Math.log(rng()) / a0;          // τ ~ Exp(a0)
    if (t > Tmax) { ts.push(Tmax); ns.push(nA); break; }
    nA = rng() < a1 / a0 ? nA + 1 : nA - 1;
    ts.push(t); ns.push(nA);
  }
  return { ts, ns, exitTime: (nA === 0 || nA === N) ? t : null };
}

/** Reproducible LCG RNG */
function makeLCG(seed) {
  let s = seed >>> 0;
  return () => { s = ((1664525 * s) + 1013904223) >>> 0; return s / 4294967296; };
}

/**
 * ── CORE FIX ──────────────────────────────────────────────────────────
 * Compute E(n,u) Legendre conjugate of V(n,β) CORRECTLY via:
 *
 *   u(β) = ∂V/∂β  =  (V(n, β+dβ) − V(n, β−dβ)) / (2dβ)
 *
 * This IS the expected exit time under OPTIMAL control (Eq. A12 in paper).
 * NOT the uncontrolled exit time.  Then:
 *
 *   E(n, u(β)) = β · u(β) − V(n, β)         [Legendre transform, Eq. A15]
 *
 * No Monte Carlo needed — pure Thomas solver + finite difference.
 * ──────────────────────────────────────────────────────────────────────
 */
function computeEU(N, k1, k2, betaC, n0, nPts = 60) {
  const pts  = [];
  const dB   = betaC * 5e-5;   // small step for ∂V/∂β

  for (let i = 1; i <= nPts; i++) {
    const beta = (i / (nPts + 2)) * betaC * 0.97;

    const Z  = solveZ(N, k1, k2, beta);
    const Zp = solveZ(N, k1, k2, beta + dB);
    const Zm = solveZ(N, k1, k2, beta - dB);
    if (!Z || !Zp || !Zm) continue;

    const V  = Math.log(Z[n0]);
    const Vp = Math.log(Zp[n0]);
    const Vm = Math.log(Zm[n0]);
    if (!isFinite(V) || !isFinite(Vp) || !isFinite(Vm)) continue;

    // u = dV/dβ  =  E[T_exit] under OPTIMAL control at this β
    const u = (Vp - Vm) / (2 * dB);
    if (!isFinite(u) || u <= 0) continue;

    const E  = beta * u - V;          // Legendre conjugate value
    const Eu = E / u;                 // slope → βc as u→∞

    if (isFinite(E) && E > -1e-4) {
      pts.push({
        u:    +u.toFixed(3),
        E:    +Math.max(0, E).toFixed(5),
        Eu:   +Eu.toFixed(6),
        beta: +beta.toFixed(6),
      });
    }
  }
  return pts.sort((a, b) => a.u - b.u);
}

/**
 * Multi-gamma E(n,u): compute for several γ values, tag each with gammaIdx.
 */
function computeMultiGammaEU(N, k2, gammas, n0, nPts = 50) {
  const all = [];
  gammas.forEach((g, gi) => {
    const k1g    = g * k2;
    const betaCg = findBetaC(N, k1g, k2);
    computeEU(N, k1g, k2, betaCg, n0, nPts).forEach(pt => {
      all.push({ ...pt, gammaIdx: gi, gammaVal: +g.toFixed(2), betaCg });
    });
  });
  return all;
}

/**
 * Feynman-Kac Monte Carlo validation:
 *   log Z(n0, β) = log E_k0[ exp(β · T_exit) ]
 * Uses log-sum-exp trick for numerical stability.
 */
function mcFeynmanKac(N, k1, k2, beta, nSamples, n0) {
  const rng  = makeLCG(31337 + Math.round(beta * 1e6));
  const Tmax = Math.min(N * N * 5, 5e5);
  const logW = [];
  for (let s = 0; s < nSamples; s++) {
    const { exitTime } = gillespie(N, k1, k2, null, Tmax, n0, rng);
    if (exitTime !== null) logW.push(beta * exitTime);
  }
  if (!logW.length) return null;
  const mx  = Math.max(...logW);
  const lz  = mx + Math.log(logW.reduce((a, w) => a + Math.exp(w - mx), 0) / logW.length);
  return { logZ_mc: isFinite(lz) ? lz : null, count: logW.length };
}

/** Downsample array to at most maxPts for large-N plots */
function ds(arr, maxPts = 500) {
  if (arr.length <= maxPts) return arr;
  const step = arr.length / maxPts;
  return Array.from({ length: maxPts }, (_, i) => arr[Math.round(i * step)]);
}

/* ═══════════════════════════════════════════════════════════════════════
   CONSTANTS
   ═══════════════════════════════════════════════════════════════════════ */
const TABS  = ["V(nA)", "Z(nA)", "∇V mode", "k† rates", "Trajectories", "V vs β", "ℰ(n,u)", "MC check"];
const CLRS  = ["#4361ee", "#f72585", "#7209b7", "#3a0ca3", "#4cc9f0", "#fb8500"];
const MGAMMAS = [1.0, 1.25, 1.5, 1.75];

/* ═══════════════════════════════════════════════════════════════════════
   MAIN COMPONENT
   ═══════════════════════════════════════════════════════════════════════ */
export default function App() {

  /* ── user-controlled parameters ──────────────────────────────────── */
  const [N,      setN]      = useState(100);
  const [gamma,  setGamma]  = useState(1.5);
  const [k2,     setK2]     = useState(1.0);
  const [bFrac,  setBFrac]  = useState(0.70);
  const [n0raw,  setN0raw]  = useState(1);     // starting state

  /* ── graph selector ──────────────────────────────────────────────── */
  const [tab,    setTab]    = useState(0);
  const [xNorm,  setXNorm]  = useState(false);
  const [mBeta,  setMBeta]  = useState(false);
  const [mGamma, setMGamma] = useState(false);

  /* ── SSA controls ────────────────────────────────────────────────── */
  const [nTraj,  setNTraj]  = useState(20);
  const [showU,  setShowU]  = useState(true);
  const [trajPk, setTrajPk] = useState(null);
  const [running, setRun]   = useState(false);

  /* ── E(n,u) controls ─────────────────────────────────────────────── */
  const [euPts,  setEuPts]  = useState(60);

  /* ── MC check ────────────────────────────────────────────────────── */
  const [nMC,    setNMC]    = useState(400);
  const [mcPts,  setMCPts]  = useState(null);
  const [mcRun,  setMCRun]  = useState(false);

  /* ── β animation ─────────────────────────────────────────────────── */
  const animRef = useRef(null);
  const [anim,   setAnim]   = useState(false);

  /* ── derived math (memoised) ─────────────────────────────────────── */
  const k1     = gamma * k2;
  const betaC  = useMemo(() => findBetaC(N, k1, k2), [N, k1, k2]);
  const beta   = bFrac * betaC;
  const n0     = Math.min(Math.max(1, n0raw), N - 1);
  const Z      = useMemo(() => solveZ(N, k1, k2, beta), [N, k1, k2, beta]);
  const mid    = N >> 1;

  /* peak of V */
  const nStar = useMemo(() => {
    if (!Z) return null;
    let best = 1, bestV = Math.log(Z[1]);
    for (let nA = 2; nA < N; nA++) {
      const v = Math.log(Z[nA]);
      if (v > bestV) { best = nA; bestV = v; }
    }
    return best;
  }, [Z, N]);

  /* per-state analytic data (V, Z, ∇V, k†) */
  const stateData = useMemo(() => {
    if (!Z) return [];
    return ds(Array.from({ length: N - 1 }, (_, i) => {
      const nA = i + 1;
      const x  = xNorm ? +(nA / N).toFixed(4) : nA;
      const Zn = Math.max(Z[nA], 1e-300);
      const V  = Math.log(Z[nA]);
      const gV = nA < N ? Math.log(Z[nA + 1] / Zn) : 0;
      return {
        x, nA,
        V:   isFinite(V)  ? +V.toFixed(5)  : null,
        Zv:  +Z[nA].toFixed(6),
        gV:  isFinite(gV) ? +gV.toFixed(5) : null,
        kr1: +(k1 * Z[nA + 1] / Zn).toFixed(5),
        kr2: +(k2 * Z[nA - 1] / Zn).toFixed(5),
      };
    }));
  }, [Z, N, k1, k2, xNorm]);

  /* multi-β overlay for tabs 0 and 1 */
  const mbData = useMemo(() => {
    if (!mBeta || tab > 1) return null;
    const fracs = [0.1, 0.3, 0.5, 0.7, 0.9];
    const Zarr  = fracs.map(f => solveZ(N, k1, k2, f * betaC));
    return ds(Array.from({ length: N - 1 }, (_, i) => {
      const nA = i + 1;
      const x  = xNorm ? +(nA / N).toFixed(4) : nA;
      const row = { x };
      Zarr.forEach((Zb, fi) => {
        if (!Zb) return;
        const val = tab === 0 ? Math.log(Zb[nA]) : Zb[nA];
        row[`b${fi}`] = isFinite(val) ? +val.toFixed(5) : null;
      });
      return row;
    }));
  }, [mBeta, tab, N, k1, k2, betaC, xNorm]);

  /* V vs β divergence data (tab 5) */
  const divData = useMemo(() => {
    if (tab !== 5) return [];
    return Array.from({ length: 80 }, (_, i) => {
      const b  = (i / 82) * betaC * 0.995;
      const Zb = solveZ(N, k1, k2, b);
      if (!Zb) return null;
      const Vval = Math.log(Zb[n0]);
      return { beta: +b.toFixed(5), V: isFinite(Vval) ? +Vval.toFixed(4) : null };
    }).filter(Boolean);
  }, [tab, N, k1, k2, betaC, n0]);

  /* ── E(n,u) — CORRECTED using ∂V/∂β ──────────────────────────────── */
  const euData = useMemo(() => {
    if (tab !== 6) return [];
    return computeEU(N, k1, k2, betaC, n0, euPts);
  }, [tab, N, k1, k2, betaC, n0, euPts]);

  /* multi-gamma E(n,u) */
  const mgEUData = useMemo(() => {
    if (tab !== 6 || !mGamma) return null;
    return computeMultiGammaEU(N, k2, MGAMMAS, n0, Math.min(euPts, 40));
  }, [tab, mGamma, N, k2, n0, euPts]);

  /* ── computed stats ──────────────────────────────────────────────── */
  const midZ   = Z ? Z[n0]   : null;
  const midV   = midZ ? Math.log(midZ) : null;
  const k1opt  = Z ? +(k1 * Z[n0 + 1] / Z[n0]).toFixed(5) : null;
  const k2opt  = Z ? +(k2 * Z[n0 - 1] / Z[n0]).toFixed(5) : null;
  const offCnt = stateData.filter(d => d.gV !== null && Math.abs(d.gV) < 0.05).length;
  const maxGrd = stateData.reduce((m, d) => d.gV !== null ? Math.max(m, Math.abs(d.gV)) : m, 0);

  // u at current β from ∂V/∂β
  const uAtBeta = useMemo(() => {
    if (!Z) return null;
    const dB = betaC * 5e-5;
    const Zp = solveZ(N, k1, k2, beta + dB);
    const Zm = solveZ(N, k1, k2, beta - dB);
    if (!Zp || !Zm) return null;
    const u = (Math.log(Zp[n0]) - Math.log(Zm[n0])) / (2 * dB);
    return isFinite(u) && u > 0 ? +u.toFixed(3) : null;
  }, [Z, N, k1, k2, beta, betaC, n0]);

  const EatBeta = (uAtBeta && midV !== null)
    ? +Math.max(0, beta * uAtBeta - midV).toFixed(5) : null;

  /* ── β animation ─────────────────────────────────────────────────── */
  const toggleAnim = () => {
    if (anim) { clearInterval(animRef.current); setAnim(false); return; }
    setBFrac(0.01); setAnim(true);
    animRef.current = setInterval(() => {
      setBFrac(p => {
        const nx = +(p + 0.01).toFixed(2);
        if (nx >= 0.97) { clearInterval(animRef.current); setAnim(false); return 0.97; }
        return nx;
      });
    }, 60);
  };
  useEffect(() => () => clearInterval(animRef.current), []);

  /* ── run SSA trajectories ────────────────────────────────────────── */
  const runSSA = useCallback(() => {
    if (!Z) return;
    setRun(true);
    setTimeout(() => {
      const rng  = makeLCG(42);
      const Tsim = 100;
      const grid = Array.from({ length: 201 }, (_, i) => ({ t: +(i * 0.5).toFixed(1) }));

      const ctrl   = Array.from({ length: nTraj }, () => gillespie(N, k1, k2, Z,    Tsim, n0, rng));
      const unctrl = showU
        ? Array.from({ length: nTraj }, () => gillespie(N, k1, k2, null, Tsim, n0, rng))
        : [];

      const interp = (trajs, pfx) => trajs.forEach((tr, ti) => {
        let idx = 0;
        grid.forEach(pt => {
          while (idx < tr.ts.length - 1 && tr.ts[idx + 1] <= pt.t) idx++;
          pt[`${pfx}${ti}`] = tr.ns[idx];
        });
      });
      interp(ctrl,   "c");
      interp(unctrl, "u");
      setTrajPk({ grid, nC: nTraj, nU: showU ? nTraj : 0 });
      setRun(false);
    }, 10);
  }, [Z, N, k1, k2, nTraj, n0, showU]);

  /* ── run Feynman-Kac MC validation ──────────────────────────────── */
  const runMC = useCallback(() => {
    setMCRun(true);
    setTimeout(() => {
      const pts = [];
      for (let i = 2; i <= 20; i++) {
        const b   = (i / 22) * betaC * 0.90;
        const res = mcFeynmanKac(N, k1, k2, b, nMC, n0);
        const Zex = solveZ(N, k1, k2, b);
        if (res && Zex && res.logZ_mc !== null) {
          pts.push({
            beta:    +b.toFixed(5),
            logZ_ex: +Math.log(Zex[n0]).toFixed(4),
            logZ_mc: +res.logZ_mc.toFixed(4),
            count:   res.count,
          });
        }
      }
      setMCPts(pts); setMCRun(false);
    }, 10);
  }, [N, k1, k2, betaC, nMC, n0]);

  /* ── stats panel rows ─────────────────────────────────────────────── */
  const statsRows = [
    ["βc",             betaC.toFixed(6)],
    ["β (= bFrac·βc)", beta.toFixed(6)],
    ["k₁ (= γ·k₂)",   k1.toFixed(4)],
    ["k₂",             k2.toFixed(4)],
    ["n₀ (start state)", n0],
    ["Z(n₀, β)",       midZ?.toFixed(5)  ?? "—"],
    ["V(n₀, β) = logZ",midV?.toFixed(5)  ?? "—"],
    ["k†₁ at n₀",     k1opt             ?? "—"],
    ["k†₂ at n₀",     k2opt             ?? "—"],
    ["u = ∂V/∂β at n₀", uAtBeta          ?? "—"],
    ["ℰ(n₀,u) at n₀",  EatBeta           ?? "—"],
    ["n★ (V peak)",    nStar             ?? "—"],
    ["OFF-mode states", `${offCnt}/${N-1}`],
    ["max|∇V|",        maxGrd.toFixed(5)],
    ["N",              N],
  ];

  /* ═══════════════════════════════════════════════════════════════════
     CHART BODY
     ═══════════════════════════════════════════════════════════════════ */
  const xLabel = xNorm ? "nA / N" : "nA";

  const chartBody = () => {

    /* ── Tab 5: V vs β (divergence) ─────────────────────────────── */
    if (tab === 5) return (
      <div>
        <p style={note}>V(n₀, β) → ∞ as β → βc. Red dashed = βc. Current β/βc = {bFrac.toFixed(2)}.</p>
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={divData} margin={{ top: 8, right: 28, left: 8, bottom: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="beta" tick={{ fontSize: 11 }}
              label={{ value: "β", position: "insideBottom", offset: -10, fontSize: 13 }} />
            <YAxis tick={{ fontSize: 11 }}
              label={{ value: `V(n₀=${n0}, β)`, angle: -90, position: "insideLeft", dx: -4, fontSize: 11 }} />
            <Tooltip formatter={v => v?.toFixed(4)} labelFormatter={v => `β = ${v}`} />
            <ReferenceLine x={betaC} stroke="#ef4444" strokeDasharray="5 3"
              label={{ value: `βc = ${betaC.toFixed(4)}`, fill: "#ef4444", fontSize: 10, position: "top" }} />
            <ReferenceLine x={beta}  stroke="#22c55e" strokeDasharray="4 2"
              label={{ value: `β`, fill: "#22c55e", fontSize: 10, position: "insideTopLeft" }} />
            <Line dataKey="V" stroke="#4361ee" dot={false} strokeWidth={2.2} name={`V(n₀=${n0}, β)`} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    );

    /* ── Tab 6: E(n,u) ────────────────────────────────────────────── */
    if (tab === 6) {
      const src   = mGamma ? mgEUData : euData;
      const noData = !src || !src.length;

      return (
        <div>
          <p style={note}>
            <strong>ℰ(n,u) = sup_β [β·u − V(n,β)]</strong>&ensp;—&ensp;
            u = ∂V/∂β computed via finite difference (exact, no Monte Carlo).&ensp;
            u = 𝔼_k†[T_exit]: expected exit time under OPTIMAL control.&ensp;
            Slope → βc as u → ∞.
          </p>
          {noData && <p style={{ textAlign:"center", color:"#888", margin:"40px 0" }}>Computing…</p>}
          {!noData && (
            <div style={{ display: "flex", gap: 10 }}>
              {/* (b) ℰ vs u */}
              <div style={{ flex: 1 }}>
                <p style={sublbl}>(b) ℰ(n,u) vs u</p>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart margin={{ top: 4, right: 16, left: 8, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                    <XAxis dataKey="u" type="number" tick={{ fontSize: 10 }}
                      label={{ value: "u = 𝔼[T_exit | optimal ctrl]", position: "insideBottom", offset: -10, fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }}
                      label={{ value: "ℰ(n,u)", angle: -90, position: "insideLeft", dx: -4, fontSize: 10 }} />
                    <Tooltip formatter={v => v?.toFixed(5)} labelFormatter={v => `u = ${v}`} />
                    <Legend verticalAlign="top" height={22} iconSize={9} />
                    {!mGamma ? (
                      <Line data={euData} dataKey="E" stroke={CLRS[0]} dot={false}
                        strokeWidth={2.2} name={`ℰ(n₀=${n0}, u) | γ=${gamma.toFixed(2)}`} />
                    ) : MGAMMAS.map((g, gi) => (
                      <Line key={gi} data={mgEUData.filter(p => p.gammaIdx === gi)}
                        dataKey="E" stroke={CLRS[gi]} dot={false} strokeWidth={1.9}
                        name={`γ = ${g}`} connectNulls />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
              {/* (c) ℰ/u vs u */}
              <div style={{ flex: 1 }}>
                <p style={sublbl}>(c) ℰ/u → βc as u → ∞</p>
                <ResponsiveContainer width="100%" height={250}>
                  <LineChart margin={{ top: 4, right: 16, left: 8, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                    <XAxis dataKey="u" type="number" tick={{ fontSize: 10 }}
                      label={{ value: "u = 𝔼[T_exit | optimal ctrl]", position: "insideBottom", offset: -10, fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }}
                      label={{ value: "ℰ(n,u) / u", angle: -90, position: "insideLeft", dx: -4, fontSize: 10 }} />
                    <Tooltip formatter={v => v?.toFixed(6)} />
                    <Legend verticalAlign="top" height={22} iconSize={9} />
                    {!mGamma ? (
                      <>
                        <ReferenceLine y={betaC} stroke="#ef4444" strokeDasharray="5 3"
                          label={{ value: `βc=${betaC.toFixed(4)}`, fill: "#ef4444", fontSize: 9, position: "insideTopRight" }} />
                        <Line data={euData} dataKey="Eu" stroke={CLRS[1]} dot={false}
                          strokeWidth={2.2} name="ℰ/u" />
                      </>
                    ) : MGAMMAS.map((g, gi) => {
                      const k1g = g * k2;
                      const bCg = findBetaC(N, k1g, k2);
                      return (
                        <>
                          <ReferenceLine key={`r${gi}`} y={bCg} stroke={CLRS[gi]}
                            strokeDasharray="4 3" strokeOpacity={0.4} />
                          <Line key={gi} data={mgEUData.filter(p => p.gammaIdx === gi)}
                            dataKey="Eu" stroke={CLRS[gi]} dot={false} strokeWidth={1.8}
                            name={`γ = ${g}`} connectNulls />
                        </>
                      );
                    })}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
          {/* validation info */}
          {euData.length > 0 && !mGamma && (() => {
            const last4   = euData.slice(-4);
            const avgEu   = last4.reduce((s,p) => s + p.Eu, 0) / last4.length;
            const ratio   = avgEu / betaC;
            const ok      = ratio > 0.75 && ratio < 1.25;
            return (
              <div style={{ marginTop: 6, padding: "5px 8px", background: "#f9fafb",
                borderRadius: 6, border: "0.5px solid #e5e7eb", fontSize: 10 }}>
                <strong>Validation:</strong>&ensp;
                ℰ/u (last 4 avg) = {avgEu.toFixed(5)}&ensp;|&ensp;
                βc = {betaC.toFixed(5)}&ensp;|&ensp;
                ratio = {ratio.toFixed(3)}&ensp;
                {ok ? "✓ converging to βc as expected" : "⚠ not converging — try larger N or more euPts"}
                &ensp;|&ensp;{euData.length} points&ensp;|&ensp;
                min u = {euData[0]?.u}, max u = {euData[euData.length-1]?.u}
              </div>
            );
          })()}
        </div>
      );
    }

    /* ── Tab 7: Feynman-Kac MC check ─────────────────────────────── */
    if (tab === 7) return (
      <div>
        <p style={note}>
          Validates Feynman-Kac: log Z(n₀, β) = log 𝔼_k0[exp(β·T_exit)].
          Blue = Thomas O(N) solver (exact). Pink dots = Monte Carlo ({nMC} uncontrolled paths per β).
          Agreement validates Eq.(36). Divergence near βc = variance explosion.
        </p>
        {!mcPts
          ? <div style={{ height: 240, display: "flex", flexDirection:"column",
              alignItems: "center", justifyContent: "center", gap: 10 }}>
              <p style={{ color: "#888", fontSize: 12 }}>Press "Run MC" to validate Feynman-Kac</p>
            </div>
          : <ResponsiveContainer width="100%" height={260}>
              <LineChart data={mcPts} margin={{ top: 8, right: 28, left: 8, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="beta" tick={{ fontSize: 11 }}
                  label={{ value: "β", position: "insideBottom", offset: -10, fontSize: 13 }} />
                <YAxis tick={{ fontSize: 11 }}
                  label={{ value: `log Z(n₀=${n0}, β)`, angle: -90, position: "insideLeft", dx: -4, fontSize: 11 }} />
                <Tooltip formatter={v => v?.toFixed(4)} labelFormatter={v => `β = ${v}`} />
                <ReferenceLine x={betaC} stroke="#ef4444" strokeDasharray="5 3"
                  label={{ value: "βc", fill: "#ef4444", fontSize: 10 }} />
                <Legend verticalAlign="top" height={24} iconSize={9} />
                <Line dataKey="logZ_ex" stroke={CLRS[0]} dot={false} strokeWidth={2.2}
                  name="Exact (Thomas solver)" />
                <Line dataKey="logZ_mc" stroke={CLRS[1]} dot={{ r: 3 }} strokeWidth={1.3}
                  strokeDasharray="5 3" name={`MC (${nMC} paths, log-sum-exp)`} />
              </LineChart>
            </ResponsiveContainer>
        }
      </div>
    );

    /* ── Tab 4: SSA trajectories ─────────────────────────────────── */
    if (tab === 4) return (
      <div>
        <p style={note}>
          Blue = optimally controlled (k†). Dashed red = uncontrolled (k⁰). Both start at n₀ = {n0}.
          Controlled trajectories avoid absorbing boundaries longer.
        </p>
        {!trajPk
          ? <div style={{ height: 255, display:"flex", alignItems:"center",
              justifyContent:"center", color:"#888", fontSize: 13 }}>
              Press "Run SSA ↗" to simulate
            </div>
          : <ResponsiveContainer width="100%" height={270}>
              <LineChart data={trajPk.grid} margin={{ top: 4, right: 20, left: 8, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="t" tick={{ fontSize: 11 }}
                  label={{ value: "time", position: "insideBottom", offset: -10, fontSize: 12 }} />
                <YAxis domain={[0, N]} tick={{ fontSize: 11 }}
                  label={{ value: "nA(t)", angle: -90, position: "insideLeft", dx:-4, fontSize: 12 }} />
                <Tooltip content={() => null} />
                {Array.from({ length: trajPk.nC }, (_, i) =>
                  <Line key={`c${i}`} dataKey={`c${i}`} dot={false}
                    stroke="hsl(220,70%,55%)" strokeWidth={0.9} opacity={0.8} legendType="none" />
                )}
                {Array.from({ length: trajPk.nU }, (_, i) =>
                  <Line key={`u${i}`} dataKey={`u${i}`} dot={false}
                    stroke="hsl(350,65%,58%)" strokeWidth={0.7} opacity={0.4}
                    strokeDasharray="3 2" legendType="none" />
                )}
              </LineChart>
            </ResponsiveContainer>
        }
      </div>
    );

    /* ── Tabs 0/1 multi-β overlay ────────────────────────────────── */
    if (mBeta && mbData && tab <= 1) {
      const fracs  = [0.1, 0.3, 0.5, 0.7, 0.9];
      const yLabel = tab === 0 ? "V = log Z(nA)" : "Z(nA)";
      return (
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={mbData} margin={{ top: 8, right: 28, left: 8, bottom: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="x" tick={{ fontSize: 11 }}
              label={{ value: xLabel, position: "insideBottom", offset: -10, fontSize: 12 }} />
            <YAxis tick={{ fontSize: 11 }}
              label={{ value: yLabel, angle: -90, position: "insideLeft", dx: -4, fontSize: 11 }} />
            <Tooltip formatter={v => v?.toFixed(4)} />
            <Legend verticalAlign="top" height={26} iconSize={9} />
            {fracs.map((f, fi) =>
              <Line key={fi} dataKey={`b${fi}`} stroke={CLRS[fi]} dot={false}
                strokeWidth={1.7} name={`β/βc = ${f}`} />
            )}
          </LineChart>
        </ResponsiveContainer>
      );
    }

    /* ── Tabs 0–3 single curve ────────────────────────────────────── */
    const cfgMap = {
      0: { key: "V",   y: "V = log Z(nA)",     refLines: false, note: "Value function. Peak at n★ (pink) = optimal target state." },
      1: { key: "Zv",  y: "Z(nA) = exp(V)",    refLines: false, note: "Cole-Hopf variable. Satisfies linear HJB: (β + L_k0)Z = 0." },
      2: { key: "gV",  y: "∇V = log Z(nA+1)/Z(nA)", refLines: true, note: "∇V ≈ 0 → OFF mode (k† ≈ k⁰). |∇V| large → ON mode (strong control)." },
      3: { key: "kr1", y: "k† rate",            refLines: false, note: "k†₁ (blue) = k₁⁰·exp(∇V). k†₂ (pink) = k₂⁰·exp(−∇V). Eq.(32)." },
    };
    const cfg   = cfgMap[tab] || cfgMap[0];
    const xStar = nStar ? (xNorm ? +(nStar / N).toFixed(4) : nStar) : null;

    return (
      <div>
        <p style={note}>{cfg.note}</p>
        <ResponsiveContainer width="100%" height={270}>
          <LineChart data={stateData} margin={{ top: 8, right: 28, left: 8, bottom: 24 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="x" tick={{ fontSize: 11 }}
              label={{ value: xLabel, position: "insideBottom", offset: -10, fontSize: 12 }} />
            <YAxis tick={{ fontSize: 11 }}
              label={{ value: cfg.y, angle: -90, position: "insideLeft", dx: -4, fontSize: 11 }} />
            <Tooltip formatter={v => v?.toFixed(5)} />
            <Legend verticalAlign="top" height={26} iconSize={9} />
            {cfg.refLines && <ReferenceLine y={0}    stroke="#9ca3af" />}
            {cfg.refLines && <ReferenceLine y={ 0.05} stroke="#d1d5db" strokeDasharray="3 3"
              label={{ value: "OFF", fill: "#aaa", fontSize: 9, position: "right" }} />}
            {cfg.refLines && <ReferenceLine y={-0.05} stroke="#d1d5db" strokeDasharray="3 3" />}
            {/* n★ reference on V plot */}
            {xStar && tab === 0 &&
              <ReferenceLine x={xStar} stroke="#f72585" strokeDasharray="4 3"
                label={{ value: `n★=${nStar}`, fill: "#f72585", fontSize: 10, position: "top" }} />}
            {/* n₀ reference */}
            <ReferenceLine x={xNorm ? +(n0/N).toFixed(4) : n0} stroke="#22c55e"
              strokeDasharray="3 2"
              label={{ value: `n₀`, fill: "#22c55e", fontSize: 9, position: "insideTopLeft" }} />
            <Line dataKey={cfg.key} stroke={CLRS[0]} dot={false} strokeWidth={2.2}
              name={tab === 3 ? "k†₁ (A+B→2A)" : cfg.y} />
            {tab === 3 &&
              <Line dataKey="kr2" stroke={CLRS[1]} dot={false} strokeWidth={2.2} name="k†₂ (A+B→2B)" />}
          </LineChart>
        </ResponsiveContainer>
      </div>
    );
  };

  /* ── tiny style helpers ──────────────────────────────────────────── */
  const note   = { fontSize: 10, color: "#6b7280", margin: "0 0 6px", lineHeight: 1.5 };
  const sublbl = { fontSize: 10, color: "#6b7280", margin: "0 0 3px" };
  const sliderRow = (lbl, v, s, min, max, step, fmt, onChange) => (
    <div key={lbl} style={{ marginBottom: 9 }}>
      <div style={{ display:"flex", justifyContent:"space-between", fontSize: 11, marginBottom: 2 }}>
        <span style={{ color: "#374151" }}>{lbl}</span>
        <span style={{ fontFamily: "monospace", color: "#6b7280" }}>{fmt(v)}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={v}
        onChange={e => { const val = +e.target.value; s(val); if (onChange) onChange(val); }}
        style={{ width: "100%" }} />
    </div>
  );

  /* ═══════════════════════════════════════════════════════════════════
     RENDER
     ═══════════════════════════════════════════════════════════════════ */
  return (
    <div style={{ fontFamily: "system-ui, sans-serif", padding: "0.4rem 0", maxWidth: 900 }}>

      {/* ── top grid: params | stats ─────────────────────────────── */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 10 }}>

        {/* Parameters */}
        <div style={{ background: "#f9fafb", borderRadius: 10, padding: "11px 13px", border: "0.5px solid #e5e7eb" }}>
          <p style={{ fontSize: 10, fontWeight: 600, color: "#6b7280", textTransform: "uppercase",
            letterSpacing: "0.06em", margin: "0 0 10px" }}>Model Parameters</p>

          {sliderRow("N (population size)", N, setN, 10, 2000, 10, v => v,
            () => { setTrajPk(null); setMCPts(null); })}
          {sliderRow("γ = k₁/k₂ (selective advantage A>B if >1)", gamma, setGamma,
            0.5, 3.0, 0.05, v => v.toFixed(2), () => { setTrajPk(null); setMCPts(null); })}
          {sliderRow("k₂ (base rate)", k2, setK2,
            0.1, 5.0, 0.1, v => v.toFixed(2), () => { setTrajPk(null); setMCPts(null); })}
          {sliderRow("β / βc (control strength: 0→free, 1→max)", bFrac, setBFrac,
            0.01, 0.99, 0.01, v => v.toFixed(2), null)}
          {sliderRow(`n₀ (starting state, 1…${N-1})`, n0, setN0raw,
            1, N - 1, 1, v => v, () => { setTrajPk(null); setMCPts(null); })}

          <div style={{ borderTop: "0.5px solid #e5e7eb", paddingTop: 9, marginTop: 6 }}>
            <p style={{ fontSize: 10, fontWeight: 600, color: "#6b7280", textTransform: "uppercase",
              letterSpacing: "0.06em", margin: "0 0 8px" }}>SSA / MC / ℰ(n,u)</p>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              {[
                { lbl: `Trajectories: ${nTraj}`, v: nTraj, s: setNTraj, min: 5,  max: 100,  step: 5 },
                { lbl: `MC samples: ${nMC}`,    v: nMC,   s: setNMC,   min: 50, max: 2000, step: 50 },
                { lbl: `ℰ(n,u) points: ${euPts}`, v: euPts, s: setEuPts, min: 10, max: 100, step: 5 },
              ].map(({ lbl, v, s, min, max, step }) => (
                <div key={lbl}>
                  <p style={{ fontSize: 9, color: "#6b7280", margin: "0 0 2px" }}>{lbl}</p>
                  <input type="range" min={min} max={max} step={step} value={v}
                    onChange={e => s(+e.target.value)} style={{ width: "100%" }} />
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Computed stats */}
        <div style={{ background: "#f9fafb", borderRadius: 10, padding: "11px 13px", border: "0.5px solid #e5e7eb" }}>
          <p style={{ fontSize: 10, fontWeight: 600, color: "#6b7280", textTransform: "uppercase",
            letterSpacing: "0.06em", margin: "0 0 9px" }}>Computed Values</p>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
            {statsRows.map(([lbl, val]) => (
              <div key={lbl} style={{ background: "white", borderRadius: 6, padding: "4px 8px",
                border: "0.5px solid #e5e7eb" }}>
                <p style={{ fontSize: 8, color: "#9ca3af", margin: 0, lineHeight: 1.3 }}>{lbl}</p>
                <p style={{ fontSize: 12, fontWeight: 600, fontFamily: "monospace",
                  margin: 0, color: "#111827" }}>{val}</p>
              </div>
            ))}
          </div>
          {!Z && (
            <p style={{ fontSize: 11, color: "#ef4444", marginTop: 7, fontWeight: 500 }}>
              ⚠ β ≥ βc — linear system singular. Value function diverges. Reduce β/βc.
            </p>
          )}
        </div>
      </div>

      {/* ── tab bar + controls ───────────────────────────────────── */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 8, alignItems: "center" }}>
        {TABS.map((g, i) => (
          <button key={g} onClick={() => setTab(i)} style={{
            fontSize: 11, padding: "4px 10px", cursor: "pointer", borderRadius: 6,
            border: "0.5px solid #d1d5db",
            background: tab === i ? "#dbeafe" : "transparent",
            color:      tab === i ? "#1d4ed8" : "#6b7280",
            fontWeight: tab === i ? 600 : 400,
          }}>{g}</button>
        ))}

        <span style={{ flex: 1 }} />

        {/* norm x */}
        <label style={chkLbl}>
          <input type="checkbox" checked={xNorm} onChange={e => setXNorm(e.target.checked)} />
          &nbsp;norm x
        </label>

        {/* multi-β for tabs 0,1 */}
        {tab <= 1 && (
          <label style={chkLbl}>
            <input type="checkbox" checked={mBeta} onChange={e => setMBeta(e.target.checked)} />
            &nbsp;multi-β
          </label>
        )}

        {/* multi-gamma for tab 6 */}
        {tab === 6 && (
          <label style={chkLbl}>
            <input type="checkbox" checked={mGamma} onChange={e => setMGamma(e.target.checked)} />
            &nbsp;multi-γ (paper Fig 4b,c)
          </label>
        )}

        {/* SSA controls */}
        {tab === 4 && (
          <>
            <label style={chkLbl}>
              <input type="checkbox" checked={showU}
                onChange={e => { setShowU(e.target.checked); setTrajPk(null); }} />
              &nbsp;+ uncontrolled
            </label>
            <button onClick={runSSA} disabled={running || !Z} style={btnStyle(false)}>
              {running ? "running…" : "Run SSA ↗"}
            </button>
          </>
        )}

        {/* MC button */}
        {tab === 7 && (
          <button onClick={runMC} disabled={mcRun} style={btnStyle(false)}>
            {mcRun ? "computing…" : "Run MC ↗"}
          </button>
        )}

        {/* animate β */}
        <button onClick={toggleAnim} style={btnStyle(anim)}>
          {anim ? "■ stop" : "▶ animate β"}
        </button>
      </div>

      {/* trajectory legend */}
      {tab === 4 && trajPk && (
        <div style={{ display: "flex", gap: 14, marginBottom: 5, fontSize: 10, color: "#6b7280" }}>
          <span><span style={legSwatch("hsl(220,70%,55%)")} /> controlled (blue, k†)</span>
          {showU && <span><span style={legSwatch("hsl(350,65%,58%)")} /> uncontrolled (dashed, k⁰)</span>}
        </div>
      )}

      {/* ── main chart ───────────────────────────────────────────── */}
      <div style={{ background: "white", border: "0.5px solid #e5e7eb",
        borderRadius: 10, padding: "12px 14px" }}>
        {chartBody()}
      </div>

      {/* ── footer ───────────────────────────────────────────────── */}
      <p style={{ fontSize: 9, color: "#9ca3af", marginTop: 7, lineHeight: 1.7 }}>
        Moran: A+B→2A (k₁=γk₂), A+B→2B (k₂), h=nA(N−nA)/N &nbsp;·&nbsp;
        KL cost → Cole-Hopf Z=exp(V) → tridiagonal O(N) Thomas solver &nbsp;·&nbsp;
        k†ᵣ = k⁰ᵣ·exp(∇V) [Eq.32] &nbsp;·&nbsp;
        βc = min eigenvalue of −Ω⁰_non (binary search) &nbsp;·&nbsp;
        u = ∂V/∂β via finite difference (EXACT, no MC) &nbsp;·&nbsp;
        ℰ(n,u) = β·u − V(n,β) [Legendre conjugate, Eq.A15] &nbsp;·&nbsp;
        Feynman-Kac: Z(n,β) = 𝔼_k0[exp(β·T_exit)] [Eq.36] &nbsp;·&nbsp;
        Horiguchi &amp; Kobayashi, PRX Life 3, 033027 (2025)
      </p>
    </div>
  );
}

/* ── style helpers outside component ──────────────────────────────── */
const chkLbl   = { display:"flex", alignItems:"center", fontSize:11,
                   color:"#6b7280", cursor:"pointer" };
const btnStyle = active => ({
  fontSize: 11, padding: "3px 10px", cursor: "pointer", borderRadius: 6,
  border: "0.5px solid #d1d5db",
  background: active ? "#fef3c7" : "white",
  color:      active ? "#92400e" : "#374151",
});
const legSwatch = color => ({
  display: "inline-block", width: 18, height: 2,
  background: color, verticalAlign: "middle", marginRight: 3,
});