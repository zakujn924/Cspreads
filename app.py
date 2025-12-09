import math
import numpy as np
import pandas as pd
import streamlit as st
from math import erf, sqrt

# ---------- Black-Scholes helpers ----------

def norm_cdf_array(x):
    x = np.array(x, copy=False)
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def bs_put_price_and_delta(S, K, r, q, sigma, T):
    """Vectorized BS European put price + delta."""
    S = np.array(S, copy=False, dtype=float)
    if T <= 0 or sigma <= 0:
        px = np.maximum(K - S, 0.0)
        delta = np.where(S < K, -1.0, 0.0)
        return px, delta
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    nd1 = norm_cdf_array(-d1)
    nd2 = norm_cdf_array(-d2)
    put_price = K * np.exp(-r*T) * nd2 - S * np.exp(-q*T) * nd1
    put_delta = -np.exp(-q*T) * nd1
    return put_price, put_delta

def find_put_strike_for_delta(S, r, q, sigma, T, target_abs_delta):
    """Solve for strike K where put delta ≈ -target_abs_delta."""
    target_delta = -abs(target_abs_delta)
    low, high = 0.01, S*2
    for _ in range(60):
        mid = 0.5*(low+high)
        _, d = bs_put_price_and_delta(S, mid, r, q, sigma, T)
        if d > target_delta:
            low = mid
        else:
            high = mid
    return 0.5*(low+high)

# ---------- Merton jump-diffusion path sim ----------

def simulate_intraday_paths_merton(S0, sigma_annual, T_year, n_steps, n_sims,
                                   jump_lambda=0.08, jump_mu=-0.04, jump_sigma=0.12,
                                   seed=0):
    rng = np.random.default_rng(seed)
    dt = T_year / n_steps
    S_paths = np.zeros((n_sims, n_steps+1))
    S_paths[:,0] = S0
    lam_step = jump_lambda * T_year / n_steps
    for i in range(n_sims):
        logS = math.log(S0)
        for t in range(n_steps):
            z = rng.standard_normal()
            inc = (-0.5 * sigma_annual**2) * dt + sigma_annual * math.sqrt(dt) * z
            Nj = rng.poisson(lam_step)
            if Nj > 0:
                inc += rng.normal(jump_mu, jump_sigma, size=Nj).sum()
            logS += inc
            S_paths[i, t+1] = math.exp(logS)
    return S_paths

# ---------- Evaluate a given delta stop ----------

def evaluate_stop_delta(stop_delta, S0, implied_vol, K_short, K_long, credit_per_share,
                        n_sims=1000, n_steps=39, worst_loss=60.0, seed=0):
    T_year = 1/252.0
    paths = simulate_intraday_paths_merton(
        S0, implied_vol, T_year, n_steps, n_sims, seed=seed
    )
    pnl = np.zeros(n_sims)
    credit = credit_per_share * 100.0  # per spread (100 shares)
    for i in range(n_sims):
        closed = False
        for t in range(1, n_steps+1):
            tau = T_year * (1 - t/(n_steps+0.0))
            S_t = paths[i, t]
            short_px_t, short_delta_t = bs_put_price_and_delta(S_t, K_short, 0.0, 0.0, implied_vol, tau)
            long_px_t, _ = bs_put_price_and_delta(S_t, K_long, 0.0, 0.0, implied_vol, tau)
            spread_price = (short_px_t - long_px_t)
            if abs(short_delta_t) >= stop_delta and not closed:
                pnl[i] = credit - spread_price*100.0
                closed = True
                break
        if not closed:
            S_T = paths[i,-1]
            short_payoff = max(K_short - S_T, 0.0)
            long_payoff  = max(K_long - S_T, 0.0)
            payoff = (short_payoff - long_payoff)*100.0
            pnl[i] = credit - payoff
    return {
        "stop_delta": stop_delta,
        "mean_PL": float(pnl.mean()),
        "win_rate": float((pnl > 0).mean()),
        "prob_loss_gt_worst": float((pnl < -worst_loss).mean()),
    }

def optimize_delta_stop(S0, implied_vol, spread_width, target_delta,
                        worst_loss, allowed_prob, n_sims, n_steps):
    T_year = 1/252.0
    # Find strikes
    K_short = find_put_strike_for_delta(S0, 0.0, 0.0, implied_vol, T_year, target_delta)
    K_long = max(0.01, K_short - spread_width)
    short_px0, _ = bs_put_price_and_delta(S0, K_short, 0.0, 0.0, implied_vol, T_year)
    long_px0, _ = bs_put_price_and_delta(S0, K_long, 0.0, 0.0, implied_vol, T_year)
    credit = float(short_px0 - long_px0)

    rows = []
    for sd in np.linspace(target_delta + 0.01, 0.40, 12):  # e.g. 0.07..0.40
        res = evaluate_stop_delta(
            sd, S0, implied_vol, K_short, K_long, credit,
            n_sims=n_sims, n_steps=n_steps,
            worst_loss=worst_loss, seed=int(sd*10000)
        )
        rows.append(res)

    df = pd.DataFrame(rows)
    feasible = df[df["prob_loss_gt_worst"] <= allowed_prob]
    best_row = feasible.sort_values("mean_PL", ascending=False).iloc[0] if not feasible.empty else None

    return {
        "K_short": K_short,
        "K_long": K_long,
        "credit_per_share": credit,
        "results": df,
        "best": best_row,
    }

# ---------- Streamlit UI ----------

st.title("1-Day Credit Spread Stop-Loss Optimizer (Prototype)")

st.markdown("""
This app estimates an **optimal delta-based stop-loss** for a 1-day deep OTM **put credit spread**
using a simple Merton jump-diffusion Monte-Carlo model.

**Inputs:**
- Current price and implied vol (annual)
- Spread width and short-put target delta
- Worst acceptable loss per spread and allowed probability of exceeding it
""")

col1, col2 = st.columns(2)

with col1:
    S0 = st.number_input("Underlying price S₀", value=647.95)
    iv = st.number_input("Implied vol (annual, e.g. 0.28 = 28%)", value=0.28, format="%.4f")
    spread_width = st.number_input("Spread width ($)", value=1.0, min_value=0.5, step=0.5)
    target_delta = st.number_input("Short put target delta (abs)", value=0.06, format="%.3f")

with col2:
    worst_loss = st.number_input("Worst acceptable loss per spread ($)", value=60.0, step=10.0)
    allowed_prob = st.number_input("Max allowed P(loss > worst loss)", value=0.01, format="%.3f")
    n_sims = st.number_input("Monte-Carlo paths", value=1000, min_value=500, step=500)
    n_steps = st.number_input("Intraday steps (e.g. 39 ≈ 10-min bars)", value=39, min_value=10, step=5)

if st.button("Run optimization"):
    with st.spinner("Running Monte-Carlo optimization..."):
        out = optimize_delta_stop(
            S0, iv, spread_width, target_delta,
            worst_loss, allowed_prob, int(n_sims), int(n_steps)
        )

    st.subheader("Spread setup")
    st.write(f"Short strike K_short ≈ **{out['K_short']:.2f}**")
    st.write(f"Long strike  K_long ≈ **{out['K_long']:.2f}**")
    st.write(f"Initial credit ≈ **${out['credit_per_share']*100:.2f} per spread**")

    st.subheader("Stop-loss grid results")
    st.dataframe(out["results"].style.format({
        "stop_delta": "{:.3f}",
        "mean_PL": "{:.3f}",
        "win_rate": "{:.3f}",
        "prob_loss_gt_worst": "{:.3f}",
    }))

    best = out["best"]
    if best is not None:
        st.subheader("Suggested delta stop")
        st.write(f"**stop_delta ≈ {best['stop_delta']:.3f}**")
        st.write(f"- Mean P/L ≈ **${best['mean_PL']:.2f}** per spread")
        st.write(f"- Win rate ≈ **{best['win_rate']:.2%}**")
        st.write(f"- P(loss > worst_loss) ≈ **{best['prob_loss_gt_worst']:.2%}**")
    else:
        st.warning("No stop in the tested grid satisfied the tail constraint; consider reducing worst_loss or changing parameters.")
