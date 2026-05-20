import { useState, useMemo, useCallback } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine, Legend
} from "recharts";

/* ── Thomas algorithm for tridiagonal Ax = r ─────────────────────────── */
function thomas(a, b, c, r) {
  const n = b.length;
  const B = b.slice(), R = r.slice();
  for (let i = 1; i < n; i++) {
    const m = a[i] / B[i - 1];
    B[i] -= m * c[i - 1];
    R[i] -= m * R[i - 1];
  }
  const x = new Array(n).fill(0);
  x[n - 1] = R[n - 1] / B[n - 1];
  for (let i = n - 2; i >= 0; i--) x[i] = (R[i] - c[i] * x[i + 1]) / B[i];
  return x;
}

/* ── Solve linearized HJB for Z (Cole-Hopf) ─────────────────────────── */
function solveZ(N, k1, k2, beta) {
  const n = N - 1; // interior states 1 … N-1
  const a = new Array(n).fill(0);
  const b = new Array(n).fill(0);
  const c = new Array(n).fill(0);
  const r = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const nA = i + 1;
    const h = (nA * (N - nA)) / N;
    b[i] = beta - (k1 + k2) * h;
    if (i < n - 1) c[i] = k1 * h; else r[i] -= k1 * h; // Z(N)=1 BC
    if (i > 0)   a[i] = k2 * h; else r[i] -= k2 * h; // Z(0)=1 BC
  }
  try {
    const xi = thomas(a, b, c, r);
    if (!xi.every(v => isFinite(v) && v > 0)) return null;
    const Z = new Array(N + 1).fill(1);
    for (let i = 0; i < n; i++) Z[i + 1] = xi[i];
    return Z;
  } catch { return null; }
}

/* ── Find βc via binary search ───────────────────────────────────────── */
function findBetaC(N, k1, k2) {
  let lo = 1e-10, hi = (k1 + k2) * N / 4;
  while (hi < 1e6 && solveZ(N, k1, k2, hi) !== null) hi *= 2;
  if (solveZ(N, k1, k2, lo) === null) return 1e-10;
  for (let i = 0; i < 64; i++) {
    const mid = (lo + hi) / 2;
    if (solveZ(N, k1, k2, mid) !== null) lo = mid; else hi = mid;
    if (hi - lo < 1e-9) break;
  }
  return lo;
}

/* ── Gillespie SSA with KL-optimal rates ────────────────────────────── */
function gillespie(N, k1, k2, Z, T_max, n0, rng) {
  let t = 0, nA = n0;
  const ts = [0], ns = [nA];
  while (t < T_max && nA > 0 && nA < N) {
    const h = (nA * (N - nA)) / N;
    const Zn = Math.max(Z[nA], 1e-300);
    const a1 = k1 * (Z[nA + 1] / Zn) * h;
    const a2 = k2 * (Z[nA - 1] / Zn) * h;
    const a0 = a1 + a2;
    if (a0 < 1e-15) break;
    t -= Math.log(rng()) / a0;
    if (t > T_max) { ts.push(T_max); ns.push(nA); break; }
    nA = rng() < a1 / a0 ? nA + 1 : nA - 1;
    ts.push(t); ns.push(nA);
  }
  return { ts, ns };
}

/* ── Simple LCG for reproducibility ────────────────────────────────── */
function makeLCG(seed) {
  let s = seed >>> 0;
  return () => { s = ((1664525 * s) + 1013904223) >>> 0; return s / 4294967296; };
}

/* ── Palette for multi-β ─────────────────────────────────────────────── */
const BETA_COLORS = ["#4361ee", "#f72585", "#7209b7", "#3a0ca3", "#4cc9f0"];
const GRAPH_LABELS = ["V(nA)", "Z(nA)", "∇V gradient", "Optimal rates", "Trajectories", "V vs β"];

/* ════════════════════════════════════════════════════════════════════════
   Main component
   ════════════════════════════════════════════════════════════════════════ */
export default function App() {
  /* ── Parameters ─────────────────────────────────────────────────── */
  const [N, setN]           = useState(100);
  const [gamma, setGamma]   = useState(1.5);
  const [k2, setK2]         = useState(1.0);
  const [betaFrac, setBF]   = useState(0.7);
  /* ── Graph controls ─────────────────────────────────────────────── */
  const [gType, setGType]   = useState(0);
  const [xNorm, setXNorm]   = useState(false);
  const [multiBeta, setMB]  = useState(false);
  /* ── SSA ────────────────────────────────────────────────────────── */
  const [nTraj, setNTraj]   = useState(20);
  const [n0, setN0]         = useState(1);
  const [trajData, setTraj] = useState(null);
  const [running, setRun]   = useState(false);

  const k1 = gamma * k2;

  /* ── Derived maths ──────────────────────────────────────────────── */
  const betaC = useMemo(() => findBetaC(N, k1, k2), [N, k1, k2]);
  const beta  = betaFrac * betaC;
  const Z     = useMemo(() => solveZ(N, k1, k2, beta), [N, k1, k2, beta]);

  const mid   = Math.floor(N / 2);
  const midZ  = Z ? Z[mid]          : null;
  const midV  = midZ ? Math.log(midZ) : null;
  const k1opt = Z ? k1 * Z[mid + 1] / Z[mid] : null;
  const k2opt = Z ? k2 * Z[mid - 1] / Z[mid] : null;

  /* ── Analytical dataset ─────────────────────────────────────────── */
  const data = useMemo(() => {
    if (!Z) return [];
    return Array.from({ length: N - 1 }, (_, i) => {
      const nA = i + 1;
      const x  = xNorm ? +(nA / N).toFixed(3) : nA;
      const V  = Math.log(Z[nA]);
      const gV = nA < N ? Math.log(Z[nA + 1] / Math.max(Z[nA], 1e-300)) : 0;
      return {
        x, nA,
        V:     isFinite(V)  ? +V.toFixed(5)  : null,
        Zv:    +Z[nA].toFixed(5),
        gV:    isFinite(gV) ? +gV.toFixed(5) : null,
        kr1:   +(k1 * Z[nA + 1] / Math.max(Z[nA], 1e-300)).toFixed(5),
        kr2:   +(k2 * Z[nA - 1] / Math.max(Z[nA], 1e-300)).toFixed(5),
      };
    });
  }, [Z, N, k1, k2, xNorm]);

  /* ── Multi-β dataset (5 curves) ─────────────────────────────────── */
  const multiData = useMemo(() => {
    if (!multiBeta || (gType !== 0 && gType !== 1)) return null;
    const fracs = [0.1, 0.3, 0.5, 0.7, 0.9];
    return Array.from({ length: N - 1 }, (_, i) => {
      const nA = i + 1;
      const x  = xNorm ? +(nA / N).toFixed(3) : nA;
      const row = { x };
      fracs.forEach((f, fi) => {
        const Zb = solveZ(N, k1, k2, f * betaC);
        if (!Zb) return;
        const val = gType === 0 ? Math.log(Zb[nA]) : Zb[nA];
        row[`b${fi}`] = isFinite(val) ? +val.toFixed(5) : null;
      });
      return row;
    });
  }, [multiBeta, gType, N, k1, k2, betaC, xNorm]);

  /* ── V vs β divergence ──────────────────────────────────────────── */
  const divData = useMemo(() => {
    if (gType !== 5) return [];
    return Array.from({ length: 50 }, (_, i) => {
      const b  = (i / 51) * betaC * 0.99;
      const Zb = solveZ(N, k1, k2, b);
      return Zb ? { beta: +b.toFixed(5), V: +Math.log(Zb[mid]).toFixed(5) } : null;
    }).filter(Boolean);
  }, [gType, N, k1, k2, betaC, mid]);

  /* ── Stats ──────────────────────────────────────────────────────── */
  const offCount = data.filter(d => d.gV !== null && Math.abs(d.gV) < 0.05).length;
  const maxGrad  = data.reduce((m, d) => d.gV !== null ? Math.max(m, Math.abs(d.gV)) : m, 0);

  /* ── Run SSA ────────────────────────────────────────────────────── */
  const runSSA = useCallback(() => {
    if (!Z) return;
    setRun(true);
    setTimeout(() => {
      const rng   = makeLCG(42);
      const T     = 100;
      const tGrid = Array.from({ length: 201 }, (_, i) => ({ t: i * T / 200 }));
      const trajs = Array.from({ length: nTraj }, () => gillespie(N, k1, k2, Z, T, n0, rng));
      trajs.forEach((tr, ti) => {
        tGrid.forEach(pt => {
          let idx = 0;
          for (let j = 0; j < tr.ts.length && tr.ts[j] <= pt.t; j++) idx = j;
          pt[`tr${ti}`] = tr.ns[idx];
        });
      });
      setTraj({ tGrid, n: nTraj });
      setRun(false);
    }, 10);
  }, [Z, N, k1, k2, nTraj, n0]);

  /* ── Chart renderer ─────────────────────────────────────────────── */
  const xLabel = xNorm ? "nA / N" : "nA";

  const renderChart = () => {
    /* V vs β */
    if (gType === 5) return (
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={divData} margin={{ top: 8, right: 24, left: 4, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
          <XAxis dataKey="beta" tick={{ fontSize: 11 }}
            label={{ value: "β", position: "insideBottom", offset: -10, fontSize: 12 }} />
          <YAxis tick={{ fontSize: 11 }}
            label={{ value: "V(N/2, β)", angle: -90, position: "insideLeft", offset: 8, fontSize: 12 }} />
          <Tooltip formatter={v => v?.toFixed(4)} labelFormatter={v => `β = ${v}`} />
          <ReferenceLine x={betaC} stroke="#e74c3c" strokeDasharray="5 3"
            label={{ value: "βc", fill: "#e74c3c", fontSize: 11, position: "top" }} />
          <Line dataKey="V" stroke="#4361ee" dot={false} strokeWidth={2} name="V(N/2,β)" />
        </LineChart>
      </ResponsiveContainer>
    );

    /* SSA trajectories */
    if (gType === 4) {
      if (!trajData) return (
        <div style={{ height: 320, display: "flex", alignItems: "center", justifyContent: "center",
          color: "var(--color-text-secondary)", fontSize: 13 }}>
          Press "Run SSA" to simulate {nTraj} trajectories
        </div>
      );
      return (
        <ResponsiveContainer width="100%" height={320}>
          <LineChart data={trajData.tGrid} margin={{ top: 8, right: 24, left: 4, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
            <XAxis dataKey="t" tickFormatter={v => v.toFixed(0)} tick={{ fontSize: 11 }}
              label={{ value: "time", position: "insideBottom", offset: -10, fontSize: 12 }} />
            <YAxis domain={[0, N]} tick={{ fontSize: 11 }}
              label={{ value: "nA(t)", angle: -90, position: "insideLeft", offset: 8, fontSize: 12 }} />
            <Tooltip formatter={v => v} labelFormatter={v => `t = ${(+v).toFixed(1)}`} />
            {Array.from({ length: trajData.n }, (_, ti) => (
              <Line key={ti} dataKey={`tr${ti}`} dot={false}
                stroke={`hsl(${200 + ti * 6},65%,55%)`} strokeWidth={0.8} opacity={0.65} legendType="none" />
            ))}
          </LineChart>
        </ResponsiveContainer>
      );
    }

    /* Multi-β curves */
    if (multiBeta && multiData && (gType === 0 || gType === 1)) {
      const fracs = [0.1, 0.3, 0.5, 0.7, 0.9];
      const yLabel = gType === 0 ? "V = log Z" : "Z(nA)";
      return (
        <ResponsiveContainer width="100%" height={320}>
          <LineChart data={multiData} margin={{ top: 8, right: 24, left: 4, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
            <XAxis dataKey="x" tick={{ fontSize: 11 }}
              label={{ value: xLabel, position: "insideBottom", offset: -10, fontSize: 12 }} />
            <YAxis tick={{ fontSize: 11 }}
              label={{ value: yLabel, angle: -90, position: "insideLeft", offset: 8, fontSize: 12 }} />
            <Tooltip formatter={v => v?.toFixed(4)} />
            <Legend verticalAlign="top" height={28} iconSize={10}
              formatter={(val, entry) => <span style={{ fontSize: 11 }}>{entry.payload.name}</span>} />
            {fracs.map((f, fi) => (
              <Line key={fi} dataKey={`b${fi}`} stroke={BETA_COLORS[fi]} dot={false}
                strokeWidth={1.5} name={`β/βc=${f}`} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      );
    }

    /* Single-curve analytical plots */
    const cfg = {
      0: { key: "V",   y: "V = log Z",      ref: false },
      1: { key: "Zv",  y: "Z(nA)",          ref: false },
      2: { key: "gV",  y: "∇s₁V(nA, β)",   ref: true  },
      3: { key: "kr1", y: "optimal rate",   ref: false },
    }[gType] || {};

    return (
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={data} margin={{ top: 8, right: 24, left: 4, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border-tertiary)" />
          <XAxis dataKey="x" tick={{ fontSize: 11 }}
            label={{ value: xLabel, position: "insideBottom", offset: -10, fontSize: 12 }} />
          <YAxis tick={{ fontSize: 11 }}
            label={{ value: cfg.y, angle: -90, position: "insideLeft", offset: 8, fontSize: 12 }} />
          <Tooltip formatter={v => v?.toFixed(5)} />
          {cfg.ref && <ReferenceLine y={0}    stroke="var(--color-border-secondary)" />}
          {cfg.ref && <ReferenceLine y={0.05}  stroke="#aaa" strokeDasharray="3 3" label={{ value: "OFF thresh", fontSize: 10, fill: "#aaa" }} />}
          {cfg.ref && <ReferenceLine y={-0.05} stroke="#aaa" strokeDasharray="3 3" />}
          <Legend verticalAlign="top" height={28} iconSize={10} />
          <Line dataKey={cfg.key} stroke="#4361ee" dot={false} strokeWidth={2}
            name={gType === 3 ? "k†₁ (A+B→2A)" : cfg.y} />
          {gType === 3 && (
            <Line dataKey="kr2" stroke="#f72585" dot={false} strokeWidth={2} name="k†₂ (A+B→2B)" />
          )}
        </LineChart>
      </ResponsiveContainer>
    );
  };

  /* ── Helpers ──────────────────────────────────────────────────── */
  const paramSliders = [
    { label: "N (population size)",    val: N,      set: v => { setN(v);       setTraj(null); }, min: 10,   max: 200,  step: 1,    fmt: v => v },
    { label: `γ = k₁/k₂`,             val: gamma,  set: v => { setGamma(v);   setTraj(null); }, min: 0.5,  max: 3.0,  step: 0.05, fmt: v => v.toFixed(2) },
    { label: "k₂ (base rate B→A)",     val: k2,     set: v => { setK2(v);      setTraj(null); }, min: 0.1,  max: 5.0,  step: 0.1,  fmt: v => v.toFixed(2) },
    { label: "β / βc",                 val: betaFrac, set: v => setBF(v),                          min: 0.01, max: 0.99, step: 0.01, fmt: v => v.toFixed(2) },
  ];

  const computedRows = [
    ["βc",            betaC.toFixed(6)],
    ["β (actual)",    beta.toFixed(6)],
    ["k₁ = γ·k₂",    k1.toFixed(4)],
    ["k₂",            k2.toFixed(4)],
    ["Z(N/2)",        midZ?.toFixed(5) ?? "—"],
    ["V(N/2)",        midV?.toFixed(5) ?? "—"],
    ["k†₁ at N/2",   k1opt?.toFixed(4) ?? "—"],
    ["k†₂ at N/2",   k2opt?.toFixed(4) ?? "—"],
    ["OFF states",    `${offCount} / ${N - 1}`],
    ["max |∇V|",      maxGrad.toFixed(5)],
  ];

  return (
    <div style={{ padding: "0.75rem 0", fontFamily: "var(--font-sans)" }}>
      <h2 className="sr-only">Moran process KL optimal control interactive dashboard</h2>

      {/* ── Top: sliders + computed ─────────────────────────────── */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 14 }}>

        {/* Parameter sliders */}
        <div style={{ background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-lg)", padding: "12px 14px" }}>
          <p style={{ fontSize: 11, fontWeight: 500, color: "var(--color-text-secondary)", margin: "0 0 10px", textTransform: "uppercase", letterSpacing: "0.04em" }}>
            Parameters
          </p>
          {paramSliders.map(({ label, val, set, min, max, step, fmt }) => (
            <div key={label} style={{ marginBottom: 9 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 2 }}>
                <span style={{ color: "var(--color-text-primary)" }}>{label}</span>
                <span style={{ fontFamily: "var(--font-mono)", color: "var(--color-text-secondary)" }}>{fmt(val)}</span>
              </div>
              <input type="range" min={min} max={max} step={step} value={val}
                onChange={e => set(parseFloat(e.target.value))} style={{ width: "100%" }} />
            </div>
          ))}
          <div style={{ borderTop: "0.5px solid var(--color-border-tertiary)", paddingTop: 9, marginTop: 4 }}>
            <p style={{ fontSize: 11, fontWeight: 500, color: "var(--color-text-secondary)", margin: "0 0 8px", textTransform: "uppercase", letterSpacing: "0.04em" }}>SSA settings</p>
            <div style={{ display: "flex", gap: 10 }}>
              {[
                { label: `n₀ (init state): ${n0}`, val: n0, set: setN0, min: 1, max: N - 1, step: 1 },
                { label: `trajectories: ${nTraj}`, val: nTraj, set: setNTraj, min: 5, max: 100, step: 5 },
              ].map(({ label, val, set, min, max, step }) => (
                <div key={label} style={{ flex: 1 }}>
                  <p style={{ fontSize: 11, color: "var(--color-text-secondary)", margin: "0 0 2px" }}>{label}</p>
                  <input type="range" min={min} max={max} step={step} value={val}
                    onChange={e => set(+e.target.value)} style={{ width: "100%" }} />
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Computed values */}
        <div style={{ background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-lg)", padding: "12px 14px" }}>
          <p style={{ fontSize: 11, fontWeight: 500, color: "var(--color-text-secondary)", margin: "0 0 10px", textTransform: "uppercase", letterSpacing: "0.04em" }}>
            Computed values
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}>
            {computedRows.map(([label, val]) => (
              <div key={label} style={{ background: "var(--color-background-primary)", borderRadius: "var(--border-radius-md)", padding: "5px 9px", border: "0.5px solid var(--color-border-tertiary)" }}>
                <p style={{ fontSize: 10, color: "var(--color-text-secondary)", margin: 0 }}>{label}</p>
                <p style={{ fontSize: 13, fontWeight: 500, fontFamily: "var(--font-mono)", margin: 0, color: "var(--color-text-primary)" }}>{val}</p>
              </div>
            ))}
          </div>
          {!Z && (
            <p style={{ fontSize: 12, color: "var(--color-text-danger)", marginTop: 8 }}>
              ⚠ β ≥ βc — value function diverges
            </p>
          )}
        </div>
      </div>

      {/* ── Graph tab selector ───────────────────────────────────── */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 10, alignItems: "center" }}>
        {GRAPH_LABELS.map((g, i) => (
          <button key={g} onClick={() => setGType(i)} style={{
            fontSize: 12, padding: "4px 10px", cursor: "pointer", border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-md)", transition: "background 0.15s",
            background: gType === i ? "var(--color-background-info)" : "transparent",
            color: gType === i ? "var(--color-text-info)" : "var(--color-text-secondary)",
          }}>
            {g}
          </button>
        ))}

        <span style={{ flex: 1 }} />

        <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, color: "var(--color-text-secondary)", cursor: "pointer" }}>
          <input type="checkbox" checked={xNorm} onChange={e => setXNorm(e.target.checked)} />
          normalized x
        </label>

        {(gType === 0 || gType === 1) && (
          <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 12, color: "var(--color-text-secondary)", cursor: "pointer" }}>
            <input type="checkbox" checked={multiBeta} onChange={e => setMB(e.target.checked)} />
            multi-β (5 values)
          </label>
        )}

        {gType === 4 && (
          <button onClick={runSSA} disabled={running || !Z} style={{
            fontSize: 12, padding: "4px 12px", cursor: "pointer",
            background: "var(--color-background-primary)", border: "0.5px solid var(--color-border-secondary)",
            borderRadius: "var(--border-radius-md)",
          }}>
            {running ? "running…" : "Run SSA ↗"}
          </button>
        )}
      </div>

      {/* ── Chart panel ─────────────────────────────────────────── */}
      <div style={{
        background: "var(--color-background-primary)",
        border: "0.5px solid var(--color-border-tertiary)",
        borderRadius: "var(--border-radius-lg)",
        padding: "12px 14px",
      }}>
        {renderChart()}
      </div>

      {/* ── Theory note ─────────────────────────────────────────── */}
      <p style={{ fontSize: 11, color: "var(--color-text-tertiary)", marginTop: 10, lineHeight: 1.5 }}>
        Moran process A+B→2A (rate k₁), A+B→2B (rate k₂), propensity h(nA)=nA(N−nA)/N.
        KL-optimal rates: k†₁ = k₁·Z(nA+1)/Z(nA), k†₂ = k₂·Z(nA−1)/Z(nA).
        Horiguchi &amp; Kobayashi, PRX Life 3, 033027 (2025).
      </p>
    </div>
  );
}
