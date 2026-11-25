"""
tier2b.py - Tier 2B: a sustainable strategy through time.

Builds on tier1_model.ipynb. Same parameter dict P, same cost functions, same constraint
numbering (1)-(9) where the constraint is unchanged. What is new:

  * load_continuous   one unbroken run of days 2020-01-01 -> 2026-09-17, dropouts repaired
  * build_chrono      the Tier 1 MILP on any chronological run, plus
                        - a hydrogen tank and a firm offtake contract (10)-(13)
                        - electrolyser start-up cost (14)
                        - optional 6-hour blocks (dt = 6) with a battery power limit (15)
                        - fixed sizes (operation only) or sizes as decisions
                        - an investment budget (16)
  * operate_rolling   decide one day at a time with only a forecast of the next H-1 days
  * monthly_cash      actual £ month by month and cumulative, no annualising
  * regret            minimax regret across scenarios

Why the contract matters: with S = 0 (Tier 1 builds no battery) and every kg of hydrogen sold
at v on the day it is made, every day is its own problem. Nothing links today to tomorrow, so a
rolling horizon or perfect foresight changes nothing. A firm daily delivery plus a tank is what
makes yesterday's decision matter today - and it is how hydrogen is actually sold (HAR1 pays a
strike price on contracted volumes delivered to an offtaker).

With contract D_H = None, c_start = 0 and dt = 24, build_chrono is exactly build_tier1 (the Tier 1
notebook's version with 20 MW modules and the one-cycle-a-day battery limit (4b)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xpress as xp

MAX = getattr(getattr(xp, "ObjSense", None), "MAXIMIZE", None) or xp.maximize   # Xpress 9 and 10


# ---------------------------------------------------------------------------------------------
# Parameters. P is the Tier 1 dict unchanged; H2 adds the Tier 2B inputs.
# ---------------------------------------------------------------------------------------------
P = dict(
    usable=0.6, eta=0.9, kappa_B_eur=288_000.0, D=2.0, f_B=0.025, n_B=15,
    lam=0.2, kwh_per_kg=55.9, E_max=1125.0, alpha=0.95,
    E_unit=20.0,      # electrolyser built and run in whole 20 MW modules (ITM POSEIDON), as in Tier 1.
                      # None = one block with a single on/off binary (the earlier Tier 2B formulation)
    kappa_E=2_010_000.0, f_E=0.0275, n_E=25, o_H=0.12,
    last_in_line=True, v=9.5, fx=0.85, r=0.08,
)

H2 = dict(
    D_H=None,        # firm delivery, kg per day. None = no contract: all hydrogen sold at v when made (Tier 1)
    v_spot=2.5,      # £/kg for hydrogen beyond the contract (team estimate: cost of gas-based hydrogen)
    c_pen=2.5,       # £/kg penalty on undelivered contract volume (team estimate: buy-in cost)
    kappa_K=1780.0,  # £ per kg of tank capacity: DESNZ (2023) H2 T&S cost report, Table A2,
                     # £1.39/kg stored x 120 cycles/yr / CRF(8%, 25 yr)
    f_K=0.0,         # tank O&M already inside the DESNZ levelised cost
    n_K=25,          # tank life, years
    K_max=None,      # kg, upper bound on the tank
    c_start=0.0,     # £ per MW of electrolyser per cold start                    [team assumption; 0 = Tier 1]
    fill0=0.5,       # battery and tank start (and must end) half full
)


def crf(r, n):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def annual_costs(P):
    C_S = (crf(P["r"], P["n_B"]) + P["f_B"]) * P["fx"] * P["kappa_B_eur"]
    C_E = (crf(P["r"], P["n_E"]) + P["f_E"]) * P["kappa_E"]
    return C_S, C_E


def tank_cost(P):
    return (crf(P["r"], P["n_K"]) + P["f_K"]) * P["kappa_K"]


def rho(P):
    return 1000 / P["kwh_per_kg"]


def params(**overrides):
    """Tier 1 + Tier 2B parameters in one dict, with any overrides: params(v=6, D_H=150_000)."""
    out = {**P, **H2}
    unknown = set(overrides) - set(out)
    if unknown:
        raise KeyError(f"unknown parameters {unknown}")
    out.update(overrides)
    return out


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def load_continuous(path, start="2020-01-01", end="2026-09-17", price_col="price_GBP_per_MWh",
                    demand_col="demand_MW", gen_col="gen_total_MW", wind_col="wind_farm_MW",
                    flag_cols=("flag_gen_dropout", "flag_gen_missing"), price_scale=1.0):
    """Every day from start to end, in order, from daily_clean.csv.

    Tier 1 dropped the generation-dropout days. Chronology cannot skip days (the tank and the
    battery carry over), so here they are kept and total generation is linearly interpolated
    across them (whatever value the file holds on a flagged day is ignored). Any missing day is
    filled the same way. 'repaired' flags every filled value so results can be reported with and
    without those days.

    The defaults match daily_clean.csv. The older clean_daily_data.csv works with
    price_col="price_GBP_MWh", gen_col="total_gen_MW", flag_cols=("flag_gen_unreliable",).
    price_scale: 1 = brief price; about 1/0.494 = 2.02 gives the real APX level (Data section).
    """
    c = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    need = [price_col, demand_col, gen_col, wind_col, *flag_cols]
    absent = [k for k in need if k not in c.columns]
    if absent:
        raise KeyError(f"{absent} not in {path}; columns are {list(c.columns)}")
    c = c.reindex(pd.date_range(start, end, freq="D"))
    flag = c[list(flag_cols)].fillna(True).astype(bool).any(axis=1)
    gen = c[gen_col].where(~flag)
    cols = {"wind": c[wind_col], "price": c[price_col], "demand": c[demand_col], "gen": gen}
    repaired = flag.copy()
    for k, s in cols.items():
        repaired |= s.isna()
        cols[k] = s.interpolate(method="time", limit_direction="both")
    d = pd.DataFrame({
        "date": c.index,
        "W": 24 * cols["wind"].to_numpy(),
        "p": price_scale * cols["price"].to_numpy(),
        "R": 24 * (cols["demand"] - cols["gen"]).clip(lower=0).to_numpy(),
        "repaired": repaired.to_numpy(),
        "dt": 24.0,
    })
    return d.reset_index(drop=True)


def to_blocks(daily, block_prices, n_blocks=4):
    """Daily rows -> n_blocks rows per day. block_prices: columns date, block (0..n-1), p.

    As in tier1_input_blocks.csv, farm output W and grid room R are split evenly across the day
    (the data are daily, so the within-day shape is unknown); only the price varies by block.
    """
    dt = 24 / n_blocks
    rows = daily.loc[daily.index.repeat(n_blocks)].reset_index(drop=True)
    rows["block"] = np.tile(np.arange(n_blocks), len(daily))
    rows["W"] *= dt / 24
    rows["R"] *= dt / 24
    rows["dt"] = dt
    bp = block_prices[["date", "block", "p"]].copy()
    bp["date"] = pd.to_datetime(bp["date"])
    rows = rows.drop(columns="p").merge(bp, on=["date", "block"], how="left")
    if rows["p"].isna().any():
        raise ValueError(f"{rows['p'].isna().sum()} blocks have no price")
    return rows


def _day_index(d):
    dt = float(d["dt"].iloc[0]) if "dt" in d else 24.0
    ppd = int(round(24 / dt))
    return dt, ppd, np.arange(len(d)) // ppd


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------
def build_chrono(d, P, size=True, S=None, E=None, K=None, state0=None, target=None,
                 terminal="cyclic", w_B=0.0, w_H=0.0, annualise=True, budget=None, relax_u=False):
    """Chronological MILP over the rows of d (date, W, p, R, optional dt and v_spot), in order.

    size=True  : S, E, K are decisions (pass a number to fix one of them).
    size=False : S, E, K are all fixed at the values given; only operation is optimised.
    state0     : dict(soc=MWh, inv=kg, k=modules running / u=0/1) at the start. None = fill0, electrolyser off.
    Sizes: E must be a whole number of P["E_unit"] MW modules when E_unit is set (default 20 MW).
    terminal   : 'cyclic' - end at least as full as target (default: fill0), as in Tier 1 (4);
                 'value'  - no end condition, stored energy credited at w_B £/MWh and w_H £/kg.
    annualise  : True  - objective is £/yr: 365/days x operating value - annual capital costs (Tier 1);
                 False - objective is £ over the run, operating value only (sizes fixed).
    budget     : £, upper bound on up-front capital (16).
    """
    W, p, R = (d[k].to_numpy(dtype=float) for k in ("W", "p", "R"))
    n = len(d)
    dt, ppd, day = _day_index(d)
    n_days = n / ppd
    N = 365 / n_days
    a, eta, lam, alpha, E_max = P["usable"], P["eta"], P["lam"], P["alpha"], P["E_max"]
    C_S, C_E = annual_costs(P)
    C_K = tank_cost(P)
    r_kg = rho(P)
    contract = P["D_H"] is not None
    v_spot = d["v_spot"].to_numpy(dtype=float) if "v_spot" in d else np.full(n, P["v_spot"])
    if not size and None in (S, E) or (not size and contract and K is None):
        raise ValueError("size=False needs S, E (and K with a contract)")

    m = xp.problem("tier2b")
    m.controls.outputlog = 0
    m.controls.miprelstop = 1e-8

    def cap(val, ub, name):
        if val is not None:
            return m.addVariable(lb=val, ub=val, name=name)
        return m.addVariable(lb=0, ub=ub if ub is not None else xp.infinity, name=name)

    mu = P.get("E_unit")
    Sv = cap(S, None, "S")
    Kv = cap(K if contract else 0.0, P["K_max"], "K")
    if mu:
        # (8) electrolyser = whole number of mu-MW modules
        K_mod = int(E_max // mu)
        if E is not None:
            n_mod = E / mu
            if abs(n_mod - round(n_mod)) > 1e-6:
                raise ValueError(f"E = {E} MW is not a whole number of {mu:g} MW modules")
            Mv = m.addVariable(lb=round(n_mod), ub=round(n_mod), vartype=xp.integer, name="modules")
        else:
            Mv = m.addVariable(lb=0, ub=K_mod, vartype=xp.integer, name="modules")
        Ev = m.addVariable(lb=0, ub=mu * K_mod, name="E")
        m.addConstraint(Ev == mu * Mv)
    else:
        Ev = cap(E, E_max, "E")

    s = m.addVariables(n, lb=0, name="s")
    ch = m.addVariables(n, lb=0, name="ch")
    dis = m.addVariables(n, lb=0, name="dis")
    h = m.addVariables(n, lb=0, name="h")
    if mu:   # modules running in each period (integer); relax_u makes it continuous
        on = (m.addVariables(n, lb=0, ub=K_mod, name="k") if relax_u
              else m.addVariables(n, lb=0, ub=K_mod, vartype=xp.integer, name="k"))
    else:    # single block: on/off binary
        on = m.addVariables(n, lb=0, ub=1, name="u") if relax_u else m.addVariables(n, vartype=xp.binary, name="u")
    soc = m.addVariables(n, lb=0, name="soc")

    fill0 = P["fill0"]
    st = state0 or {}
    soc_in = st.get("soc", fill0 * Sv)
    soc_target = (target or {}).get("soc", fill0 * Sv)

    # (1) energy balance, (1c) last in line
    m.addConstraint(s[t] + ch[t] + h[t] <= W[t] for t in range(n))
    if P["last_in_line"]:
        m.addConstraint(s[t] + dis[t] <= R[t] for t in range(n))
    # (2) battery state of charge carried from one period to the next
    m.addConstraint(soc[0] == soc_in + ch[0] - (1 / eta) * dis[0])
    m.addConstraint(soc[t] == soc[t - 1] + ch[t] - (1 / eta) * dis[t] for t in range(1, n))
    # (3) usable window
    lo, hi = (1 - a) / 2, (1 + a) / 2
    m.addConstraint(soc[t] >= lo * Sv for t in range(n))
    m.addConstraint(soc[t] <= hi * Sv for t in range(n))
    # (15) power limit: a D-hour battery moves at most S/D MW. Never binds at daily resolution
    # (the 60 % window binds first), so only added for blocks.
    if dt < 24:
        m.addConstraint(ch[t] <= dt / P["D"] * Sv for t in range(n))
        m.addConstraint(dis[t] <= dt / P["D"] * Sv for t in range(n))
    else:
        # (4b) at most one full cycle a day: 0.6 S in, 0.54 S out (as Tier 1)
        m.addConstraint(ch[t] <= a * Sv for t in range(n))
        m.addConstraint(dis[t] <= eta * a * Sv for t in range(n))
    if mu:
        # (5)-(7) modules: each running module between lam and alpha of its capacity; no more running than built
        m.addConstraint(h[t] <= dt * alpha * mu * on[t] for t in range(n))
        m.addConstraint(h[t] >= dt * lam * mu * on[t] for t in range(n))
        m.addConstraint(on[t] <= Mv for t in range(n))
    else:
        # (5)-(7) single block: availability, minimum load when on, off otherwise
        m.addConstraint(h[t] <= dt * alpha * Ev for t in range(n))
        m.addConstraint(h[t] >= dt * lam * Ev - dt * lam * E_max * (1 - on[t]) for t in range(n))
        m.addConstraint(h[t] <= min(W[t], dt * alpha * E_max) * on[t] for t in range(n))

    obj_op = xp.Dot(p, s) + xp.Dot(p, dis) - r_kg * P["o_H"] * xp.Sum(h)
    x = dict(S=Sv, E=Ev, K=Kv, s=s, ch=ch, dis=dis, h=h, soc=soc, mu=mu)
    x["k" if mu else "u"] = on
    if mu:
        x["modules"] = Mv

    # (14) start-up cost, £ per MW started.
    #   modules: z_t >= k_t - k_{t-1} modules started, cost c_start * mu * z_t (linear)
    #   single block: z_t = 1 when it switches on; w_t = E z_t linearised (E <= E_max)
    if P["c_start"] > 0:
        z = m.addVariables(n, lb=0, name="z")
        if mu:
            k_in = st.get("k", 0)
            m.addConstraint(z[0] >= on[0] - k_in)
            m.addConstraint(z[t] >= on[t] - on[t - 1] for t in range(1, n))
            obj_op = obj_op - P["c_start"] * mu * xp.Sum(z)
        else:
            wz = m.addVariables(n, lb=0, name="wz")
            u_in = st.get("u", 0)
            m.addConstraint(z[t] <= 1 for t in range(n))
            m.addConstraint(z[0] >= on[0] - u_in)
            m.addConstraint(z[t] >= on[t] - on[t - 1] for t in range(1, n))
            m.addConstraint(wz[t] >= Ev - E_max * (1 - z[t]) for t in range(n))
            obj_op = obj_op - P["c_start"] * xp.Sum(wz)
            x["wz"] = wz
        x["z"] = z

    if not contract:
        # Tier 1: every kg sold at v on the day it is made
        obj_op = obj_op + r_kg * P["v"] * xp.Sum(h)
        inv = None
    else:
        # (10)-(13) tank and firm contract. Per period: deliver q (up to the contracted rate),
        # short-fall sf is penalised, anything else is sold spot (y) or kept in the tank.
        Dt = P["D_H"] * dt / 24
        inv = m.addVariables(n, lb=0, name="inv")
        q = m.addVariables(n, lb=0, ub=Dt, name="q")
        sf = m.addVariables(n, lb=0, name="sf")
        y = m.addVariables(n, lb=0, name="y")
        inv_in = st.get("inv", fill0 * Kv)
        m.addConstraint(inv[0] == inv_in + r_kg * h[0] - q[0] - y[0])                       # (10)
        m.addConstraint(inv[t] == inv[t - 1] + r_kg * h[t] - q[t] - y[t] for t in range(1, n))
        m.addConstraint(inv[t] <= Kv for t in range(n))                                       # (11)
        m.addConstraint(q[t] + sf[t] == Dt for t in range(n))                                 # (12)
        obj_op = obj_op + P["v"] * xp.Sum(q) + xp.Dot(v_spot, y) - P["c_pen"] * xp.Sum(sf)
        x.update(inv=inv, q=q, sf=sf, y=y)

    # Terminal condition (4) and (13)
    if terminal == "cyclic":
        # soft, with a large penalty, so a rolling window near the end is never infeasible;
        # in a solve over the whole run the slack is zero whenever the hard version is feasible
        BIG = 1e5
        eB = m.addVariable(lb=0, name="end_short_B")
        m.addConstraint(soc[n - 1] + eB >= soc_target)
        pen = BIG * eB
        if contract:
            eH = m.addVariable(lb=0, name="end_short_H")
            m.addConstraint(inv[n - 1] + eH >= (target or {}).get("inv", fill0 * Kv))
            pen = pen + BIG / 100 * eH
        obj_op = obj_op - pen
    elif terminal == "value":
        obj_op = obj_op + w_B * soc[n - 1] + (w_H * inv[n - 1] if contract else 0)
    else:
        raise ValueError(terminal)

    if budget is not None:                                                                    # (16)
        m.addConstraint(P["fx"] * P["kappa_B_eur"] * Sv + P["kappa_E"] * Ev + P["kappa_K"] * Kv <= budget)

    if annualise:
        m.setObjective(N * obj_op - C_S * Sv - C_E * Ev - C_K * Kv, sense=MAX)
    else:
        m.setObjective(obj_op, sense=MAX)
    return m, x


def solve(m):
    m.optimize()
    if m.attributes.solstatus not in (xp.SolStatus.OPTIMAL, xp.SolStatus.FEASIBLE):
        raise RuntimeError(f"Xpress: no solution ({m.attributes.solstatus})")
    return m.attributes.objval


def extract(d, m, x, P):
    """One row per period: decisions, curtailment and the cash each period earns (actual £)."""
    ops = d.copy()
    for k in ("s", "ch", "dis", "h", "u", "k", "soc", "inv", "q", "sf", "y", "z"):
        if k in x:
            ops[k] = np.asarray(m.getSolution(x[k]), dtype=float)
    if "k" in ops:                                  # modules running; u = 1 when any module runs
        ops["k"] = ops["k"].round()
        ops["u"] = (ops["k"] > 0).astype(float)
    ops["h"] = ops["h"].clip(lower=0)
    ops["curtailed"] = (ops["W"] - ops["s"] - ops["ch"] - ops["h"]).clip(lower=0)
    ops["kg"] = rho(P) * ops["h"]
    ops["cash_elec"] = ops["p"] * (ops["s"] + ops["dis"])
    if "q" in ops:
        vs = ops["v_spot"] if "v_spot" in ops else P["v_spot"]
        ops["cash_h2"] = P["v"] * ops["q"] + vs * ops["y"] - P["c_pen"] * ops["sf"]
    else:
        ops["cash_h2"] = P["v"] * ops["kg"]
    ops["cash_h2"] -= P["o_H"] * ops["kg"]
    if "z" in ops:
        per_start = x["mu"] if x.get("mu") else m.getSolution(x["E"])
        ops["cash_h2"] -= P["c_start"] * per_start * ops["z"]
    ops["cash"] = ops["cash_elec"] + ops["cash_h2"]
    sizes = {k: float(m.getSolution(x[k])) for k in ("S", "E", "K")}
    return ops, sizes


def do_nothing(d, P):
    """Z0 per period: sell what the grid takes, curtail the rest (no assets)."""
    sell = np.minimum(d["W"], d["R"]) if P["last_in_line"] else d["W"]
    return d["p"].clip(lower=0) * sell


# ---------------------------------------------------------------------------------------------
# Rolling horizon: decide today with only a forecast of the next H-1 days
# ---------------------------------------------------------------------------------------------
def _forecast(d, ppd, day0, H, method):
    """Window of H days starting at day0. Day 0 of the window is the real day (day-ahead prices and
    wind are known when the day's schedule is set); later days are a forecast."""
    n_days = len(d) // ppd
    last = min(day0 + H, n_days)
    win = d.iloc[day0 * ppd: last * ppd].copy().reset_index(drop=True)
    if method == "perfect" or last - day0 == 1:
        return win
    cols = ["W", "p", "R"] + (["v_spot"] if "v_spot" in d else [])
    today = d.iloc[day0 * ppd:(day0 + 1) * ppd][cols].to_numpy()
    if method == "persistence":
        guess = today
    elif method.startswith("mean"):                       # 'mean7' = average of the last 7 days, by block
        k = int(method[4:] or 7)
        first = max(0, day0 - k + 1)
        past = d.iloc[first * ppd:(day0 + 1) * ppd][cols].to_numpy().reshape(-1, ppd, len(cols))
        guess = past.mean(axis=0)
    else:
        raise ValueError(method)
    for j in range(1, last - day0):
        win.loc[j * ppd:(j + 1) * ppd - 1, cols] = guess
    return win


def operate_rolling(d, P, S, E, K=0.0, H=7, forecast="perfect", w_B=None, w_H=None, progress=False):
    """Operate fixed assets day by day. Each day: solve days t..t+H-1 (today real, rest forecast),
    carry out today's decisions only, pass the battery and tank levels on to tomorrow.

    w_B, w_H: value placed on energy left in storage at the end of a window (avoids emptying it
    on the last day of every window). Defaults: the mean price x eta per MWh, v_spot per kg.
    In the last window of the run the end condition is the Tier 1 one (end half full), so with
    H = all days and a perfect forecast this reproduces the perfect-foresight solve exactly.
    Returns the per-period operation (same columns as extract).
    """
    dt, ppd, _ = _day_index(d)
    n_days = len(d) // ppd
    w_B = float(d["p"].mean()) * P["eta"] if w_B is None else w_B
    w_H = P["v_spot"] if w_H is None else w_H
    state = dict(soc=P["fill0"] * S, inv=P["fill0"] * K, u=0, k=0)
    target = dict(soc=P["fill0"] * S, inv=P["fill0"] * K)
    out = []
    for day0 in range(n_days):
        win = _forecast(d, ppd, day0, H, forecast)
        at_end = day0 + H >= n_days
        m, x = build_chrono(win, P, size=False, S=S, E=E, K=K, state0=state, target=target,
                            terminal="cyclic" if at_end else "value", w_B=w_B, w_H=w_H, annualise=False)
        solve(m)
        ops, _ = extract(win, m, x, P)
        today = ops.iloc[:ppd].copy()
        today[["W", "p", "R"]] = d.iloc[day0 * ppd:(day0 + 1) * ppd][["W", "p", "R"]].to_numpy()
        out.append(today)
        state = dict(soc=float(today["soc"].iloc[-1]),
                     inv=float(today["inv"].iloc[-1]) if "inv" in today else 0.0,
                     u=int(round(today["u"].iloc[-1])),
                     k=int(round(today["k"].iloc[-1])) if "k" in today else 0)
        if progress and day0 % 100 == 0:
            print(f"day {day0}/{n_days}")
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------
def monthly_cash(ops, P, sizes):
    """Actual £ by calendar month: operating cash, the capital charge, cumulative net position,
    hydrogen made, energy curtailed. Nothing is annualised: a bad winter shows as a bad winter."""
    C_S, C_E = annual_costs(P)
    capital_per_day = C_S * sizes["S"] + C_E * sizes["E"] + tank_cost(P) * sizes.get("K", 0.0)
    dt = float(ops["dt"].iloc[0]) if "dt" in ops else 24.0
    g = ops.assign(month=pd.to_datetime(ops["date"]).dt.to_period("M"),
                   z0=do_nothing(ops, P), days=dt / 24)
    agg = dict(cash=("cash", "sum"), cash_elec=("cash_elec", "sum"), cash_h2=("cash_h2", "sum"),
               do_nothing=("z0", "sum"), kg=("kg", "sum"), curtailed=("curtailed", "sum"),
               W=("W", "sum"), days=("days", "sum"))
    if "sf" in ops:
        agg["shortfall_kg"] = ("sf", "sum")
    mth = g.groupby("month").agg(**agg)
    mth["capital"] = capital_per_day / 365 * mth["days"]
    mth["value_added"] = mth["cash"] - mth["capital"] - mth["do_nothing"]
    mth["cumulative_value_added"] = mth["value_added"].cumsum()
    mth["curtailed_share"] = mth["curtailed"] / mth["W"]
    return mth


def payback_month(mth, P, sizes, start=None):
    """Simple (undiscounted) payback if the assets are built at the start of month `start`
    (default: first month of mth): the first month in which cumulative cash, less doing nothing
    and less fixed O&M, covers the up-front investment. Returns (month or None, years or None, capex)."""
    capex = P["fx"] * P["kappa_B_eur"] * sizes["S"] + P["kappa_E"] * sizes["E"] + P["kappa_K"] * sizes.get("K", 0.0)
    fixed_om = (P["f_B"] * P["fx"] * P["kappa_B_eur"] * sizes["S"] + P["f_E"] * P["kappa_E"] * sizes["E"]
                + P["f_K"] * P["kappa_K"] * sizes.get("K", 0.0)) / 365
    m = mth if start is None else mth.loc[pd.Period(start, "M"):]
    cum = (m["cash"] - m["do_nothing"] - fixed_om * m["days"]).cumsum()
    hit = cum[cum >= capex]
    if not len(hit):
        return None, None, capex
    years = m.loc[:hit.index[0], "days"].sum() / 365
    return hit.index[0], years, capex


def regret(table):
    """table: rows = strategies (e.g. E = 600, 700, 810 MW), columns = scenarios (years, hydrogen
    values, ...), values = value added. Regret = best in that scenario minus this strategy.
    Returns the regret table with max regret per strategy; the minimax choice has the smallest."""
    reg = table.max(axis=0) - table
    reg["max regret"] = reg.max(axis=1)
    return reg.sort_values("max regret")
