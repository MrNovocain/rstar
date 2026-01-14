# Open-Economy-Constrained r* (2-week sprint)

## 0. One-liner
Estimate an "open-economy-constrained" natural real rate r*_t for China using a minimal state-space model where external variables enter the *state transition* (not just the measurement equation). Deliver reproducible code + figures + 4–6 page memo.

---

## 1. Research Question
How does incorporating open-economy constraints (exchange rate / external balance proxies) change the estimated latent trend in China’s real short rate (r*_t), relative to a closed-economy local-level baseline?

---

## 2. Minimal Model (must be structurally correct)

### 2.1 Observed real rate proxy
Let r_t be a real short rate proxy:
- r_t = nominal_short_rate_t - inflation_proxy_t
Choices documented in `config.yaml`.

### 2.2 Baseline (closed-economy trend)
Measurement:
- r_t = r*_t + eps_t,  eps_t ~ N(0, sigma_eps^2)

State:
- r*_t = r*_{t-1} + u_t,  u_t ~ N(0, sigma_u^2)

### 2.3 Open-economy constrained (core contribution)
Measurement:
- r_t = r*_t + eps_t

State (external regressors enter transition):
- r*_t = r*_{t-1} + kappa' x_t + u_t

Where x_t includes 1–2 proxies (keep small for 2-week sprint):
- ΔREER_t  (or ΔFX_t)
- ΔReserves_t (or external balance proxy)

Estimation: MLE via Kalman filter (statsmodels state-space / custom MLEModel).

---

## 3. Deliverables (non-negotiable)
1) Reproducible pipeline (one command):
   - `make all` OR `just all`
2) Figures:
   - Fig1: baseline r*_t with interval
   - Fig2: baseline vs open-constrained r*_t with intervals
   - Fig3: rolling 1-step-ahead performance (RMSE / loglik)
3) Short technical memo (4–6 pages PDF) in `reports/`
4) Evidence pack for recommender:
   - reading cards (1 page each)
   - repo commit history
   - v1 memo -> feedback -> v2 memo notes

---

## 4. Repo Layout (agent-friendly)
.
├── Makefile
├── justfile                 # optional alternative to Makefile
├── pyproject.toml
├── config.yaml
├── data/
│   ├── raw/                 # downloaded originals (do not edit)
│   └── processed/           # cleaned time-aligned data
├── src/
│   ├── data_build.py        # fetch/parse/clean
│   ├── features.py          # construct r_t, x_t
│   ├── models/
│   │   ├── baseline_local_level.py
│   │   └── open_constrained_transition.py
│   ├── fit.py               # fit + save params/states
│   ├── eval.py              # rolling eval
│   └── plots.py             # figure generation
├── outputs/
│   ├── states/              # filtered/smoothed states
│   ├── params/              # estimated params
│   └── metrics/             # eval metrics
├── figures/
├── reports/
│   ├── memo_v1.md
│   ├── memo_v2.md
│   └── memo.pdf
└── notes/
    ├── reading_cards.md
    └── log.md

---

## 5. Commands (never retype long commands)

### 5.1 Makefile (recommended)
- `make setup`
- `make data`
- `make fit_baseline`
- `make fit_open`
- `make eval`
- `make plots`
- `make report`
- `make all`

### 5.2 Environment variables (optional)
Keep paths configurable:
- DATA_DIR, OUT_DIR, FIG_DIR

---

## 6. Implementation Notes (for CLI agents)

### 6.1 Baseline model
Use statsmodels state-space (local level) or custom MLEModel:
- state dim = 1
- transition = [1]
- selection = [1]
- state_cov = [q]
- obs_cov = [h]

### 6.2 Open-constrained transition (key detail)
We need x_t to enter the *transition*:
r*_t = r*_{t-1} + kappa' x_t + u_t

Implementation approach:
- Treat kappa' x_t as time-varying intercept in transition.
- In custom `MLEModel`, override `update(params, **kwargs)` and set:
  - `self.ssm['transition',0,0]=1`
  - `self.ssm['state_intercept',0,t] = dot(kappa, x_t)`
  - `self.ssm['state_cov',0,0] = q`
  - `self.ssm['obs_cov',0,0] = h`

Params to estimate (minimal):
- log_q, log_h, kappa (length = dim(x))

### 6.3 Rolling evaluation
Rolling one-step-ahead:
- expanding window or fixed window (choose in config)
Metrics:
- RMSE of prediction errors
- average log predictive density (via 1-step-ahead forecast error variance)

---

## 7. Data Plan (keep it simple)
Frequency: monthly preferred (or quarterly if only quarterly data available).

Required series:
- nominal short rate (e.g., interbank repo / shibor proxy)
- inflation proxy (CPI YoY or monthly annualized; document choice)
Optional x_t:
- REER change (or FX rate change)
- reserves change (or external balance proxy)

All transformations must be in `features.py` and recorded in memo.

---

## 8. Two-week Timeline (checklist)

### Days 1–2: setup + reading + definitions
- [ ] finalize r_t definition
- [ ] choose x_t (1–2 only)
- [ ] download data
- [ ] reading cards: (i) state-space paper, (ii) SVAR paper (model/identification only)
- [ ] write 1-page "Plan + Model" (in `notes/log.md`)

### Days 3–4: baseline
- [ ] process/align data
- [ ] fit baseline
- [ ] Fig1 baseline r*
- [ ] sanity checks (signs, scale, missingness)

### Days 5–7: open-constrained
- [ ] implement open transition intercept
- [ ] estimate kappa
- [ ] Fig2 baseline vs open r*
- [ ] robustness: alternate inflation proxy OR alternate short rate measure

### Days 8–10: evaluation
- [ ] rolling 1-step-ahead
- [ ] Fig3 metrics
- [ ] sensitivity: sample start date (pre/post key regimes)

### Days 11–14: memo + packaging
- [ ] memo_v1 (4–6 pages)
- [ ] get feedback (if possible) + log it
- [ ] memo_v2 + final pdf
- [ ] `make all` clean run
- [ ] evidence pack: reading_cards + commit hashes + figure list

---

## 9. Memo Outline (4–6 pages)
1) Question + why open-economy matters for r*
2) Data + construction of r_t, x_t
3) Model (baseline + open-constrained)
4) Estimation (Kalman/MLE) + identification caveats
5) Results (Fig1–Fig3)
6) Limitations + next steps (e.g., add inflation equation / output gap / risk premium wedge)

---

## 10. Integrity Rules (no lying, recommender-safe)
- Only claim what is reproducible in repo.
- No claims about "significant divergence in 2015" unless supported by robustness checks.
- Document every choice + alternative tested.
- Keep all intermediate outputs saved under `outputs/`.

End.
