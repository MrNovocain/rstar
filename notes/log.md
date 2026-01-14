# Research Log

## Plan + Model (Day 1)

**Research Question**: How does incorporating open-economy constraints (exchange rate / external balance proxies) change the estimated latent trend in China’s real short rate ($r^*_t$), relative to a closed-economy local-level baseline?

**Definitions**:
*   $r_t$: Real short rate proxy. $r_t = i_t - \pi_t$.
    *   $i_t$: Nominal short rate (e.g., 3-month SHIBOR or interbank repo rate).
    *   $\pi_t$: Inflation proxy (CPI year-over-year).
*   $x_t$: External variables vector.
    *   $\Delta REER_t$: Change in Real Effective Exchange Rate.
    *   $\Delta Reserves_t$: Change in foreign reserves.

**Model Specification**:
*   **Baseline**: Local Level Model.
    *   Measurement: $r_t = r^*_t + \epsilon_t$
    *   State: $r^*_t = r^*_{t-1} + u_t$
*   **Open-Economy**: Transition-Constrained Model.
    *   Measurement: $r_t = r^*_t + \epsilon_t$
    *   State: $r^*_t = r^*_{t-1} + \kappa' x_t + u_t$
    *   Here, $\kappa' x_t$ acts as a time-varying drift/intercept in the random walk of the natural rate, driven by external factors.
