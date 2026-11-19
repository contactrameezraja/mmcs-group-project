"""Checks for tier2b.py. Run: python test_tier2b.py
Uses synthetic data (small enough for the Xpress community licence). Swap in the real data with
the university licence by changing make_data()."""
import time
import numpy as np
import pandas as pd
import xpress as xp
xp.init(r"C:\Users\mason\Downloads\MMCS Tier 2b\xpauth_server.xpr")
import tier2b as t2

# --- build_tier1, copied verbatim from tier1_model.ipynb, for check 1 ---------------------------
def build_tier1(d, P, avail=None, h2_cap_kg=None, relax_u=False):
    W, p = d["W"].to_numpy(), d["p"].to_numpy()
    n = len(d); N = 365 / n
    a, eta, lam, alpha, E_max = P["usable"], P["eta"], P["lam"], P["alpha"], P["E_max"]
    C_S, C_E = t2.annual_costs(P)
    m = xp.problem("tier1"); m.controls.outputlog = 0; m.controls.miprelstop = 1e-8
    S = m.addVariable(lb=0, name="S"); E = m.addVariable(lb=0, ub=E_max, name="E")
    s = m.addVariables(n, lb=0, name="s"); ch = m.addVariables(n, lb=0, name="ch"); dis = m.addVariables(n, lb=0, name="dis")
    h = m.addVariables(n, lb=0, name="h")
    u = m.addVariables(n, lb=0, ub=1, name="u") if relax_u else m.addVariables(n, vartype=xp.binary, name="u")
    soc = m.addVariables(n, lb=0, name="soc")
    m.addConstraint(s[t] + ch[t] + h[t] <= W[t] for t in range(n))
    R = d["R"].to_numpy()
    m.addConstraint(s[t] + dis[t] <= R[t] for t in range(n))
    lo, hi, soc0 = (1 - a) / 2, (1 + a) / 2, 0.5
    m.addConstraint(soc[0] == soc0 * S + ch[0] - (1 / eta) * dis[0])
    m.addConstraint(soc[t] == soc[t - 1] + ch[t] - (1 / eta) * dis[t] for t in range(1, n))
    m.addConstraint(soc[t] >= lo * S for t in range(n)); m.addConstraint(soc[t] <= hi * S for t in range(n))
    m.addConstraint(soc[n - 1] >= soc0 * S)
    m.addConstraint(h[t] <= 24 * alpha * E for t in range(n))
    m.addConstraint(h[t] >= 24 * lam * E - 24 * lam * E_max * (1 - u[t]) for t in range(n))
    m.addConstraint(h[t] <= min(W[t], 24 * alpha * E_max) * u[t] for t in range(n))
    m.setObjective(N * (xp.Dot(p, s) + xp.Dot(p, dis) + t2.rho(P) * (P["v"] - P["o_H"]) * xp.Sum(h))
                   - C_S * S - C_E * E, sense=xp.maximize)
    return m, dict(S=S, E=E)


def make_data(n_days=90, seed=1):
    """Synthetic days shaped like the brief: windy winter, calm spells, half the days with little room."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-10-01", periods=n_days, freq="D")
    wind = np.clip(430 + 250 * np.sin(np.arange(n_days) / 9) + rng.normal(0, 180, n_days), 20, 1100)
    price = np.clip(75 - 0.03 * (wind - 430) + rng.normal(0, 18, n_days), -5, 220)
    room = np.clip(rng.normal(250, 400, n_days), 0, None)
    return pd.DataFrame({"date": days, "W": 24 * wind, "p": price, "R": 24 * room, "dt": 24.0})


def check(name, a, b, tol=1e-4):
    ok = abs(a - b) <= tol * max(1, abs(a))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {a:,.2f} vs {b:,.2f}")
    assert ok


if __name__ == "__main__":
    d = make_data()
    P = t2.params()

    # 1. No contract, no start cost, daily: identical to Tier 1
    m1, x1 = build_tier1(d, P); z1 = t2.solve(m1)
    m2, x2 = t2.build_chrono(d, P); z2 = t2.solve(m2)
    check("1. build_chrono = build_tier1 (objective £/yr)", z2, z1)
    check("1. same electrolyser size (MW)", m2.getSolution(x2["E"]), m1.getSolution(x1["E"]), 1e-3)
    E_star = m2.getSolution(x2["E"])

    # 2. Contract of 0 kg/day, spot price = v, no tank: identical again
    P0 = t2.params(D_H=0.0, v_spot=P["v"], K_max=0.0)
    m3, _ = t2.build_chrono(d, P0); check("2. zero contract = Tier 1", t2.solve(m3), z1)

    # 3. Operation only, fixed sizes: rolling with all days in view and a perfect forecast = full solve
    Pc = t2.params(D_H=100_000.0, K_max=None)
    S, E, K = 200.0, round(E_star), 300_000.0
    mf, xf = t2.build_chrono(d, Pc, size=False, S=S, E=E, K=K, annualise=False)
    zf = t2.solve(mf); opf, _ = t2.extract(d, mf, xf, Pc)
    t0 = time.time()
    opr = t2.operate_rolling(d, Pc, S, E, K, H=len(d), forecast="perfect")
    check("3. rolling (H = all days, perfect) = perfect foresight (£)", opr["cash"].sum(), opf["cash"].sum())
    print(f"   ({time.time() - t0:.1f}s for {len(d)} re-solves)")

    # 4. Bookkeeping: extract's cash matches the objective; hydrogen and energy balance
    check("4. cash from extract = objective", opf["cash"].sum(), zf, 1e-6)
    bal = (opf["s"] + opf["ch"] + opf["h"] + opf["curtailed"] - opf["W"]).abs().max()
    inv_end = 0.5 * K + opf["kg"].sum() - opf["q"].sum() - opf["y"].sum()
    check("4. tank balance (kg)", inv_end, opf["inv"].iloc[-1], 1e-6)
    assert bal < 1e-3

    # 5. Value of foresight for this design: H = 1 (myopic), 3, 7 days with three forecasts
    print("\nValue of foresight, synthetic data, S = 200 MWh, E = %d MW, K = 300 t, contract 100 t/day" % E)
    rows = []
    for H in (1, 3, 7):
        for f in ("perfect", "persistence", "mean7"):
            if H == 1 and f != "perfect":
                continue
            o = t2.operate_rolling(d, Pc, S, E, K, H=H, forecast=f)
            rows.append({"H": H, "forecast": f, "cash £m": o["cash"].sum() / 1e6,
                         "lost vs perfect £m": (opf["cash"].sum() - o["cash"].sum()) / 1e6,
                         "shortfall t": o["sf"].sum() / 1e3})
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:,.3f}".format))

    # 6. Sizing with the contract: does it buy a tank, and does the electrolyser size move?
    print("\nSizing with a contract (synthetic data):")
    for D_H in (None, 50_000.0, 100_000.0, 150_000.0):
        Pd = t2.params(D_H=D_H)
        m, x = t2.build_chrono(d, Pd); z = t2.solve(m); _, sz = t2.extract(d, m, x, Pd)
        print(f"   contract {('none' if D_H is None else f'{D_H/1e3:.0f} t/day'):>10}: "
              f"S = {sz['S']:6.0f} MWh  E = {sz['E']:6.0f} MW  K = {sz['K']/1e3:6.0f} t   value £{z/1e6:,.1f}m/yr")

    # 7. Monthly cash
    mth = t2.monthly_cash(opf, Pc, dict(S=S, E=E, K=K))
    print("\n", mth[["cash", "capital", "do_nothing", "value_added", "cumulative_value_added", "shortfall_kg"]]
          .div([1e6, 1e6, 1e6, 1e6, 1e6, 1e3]).round(2).to_string())
    print("\nAll checks passed.")
