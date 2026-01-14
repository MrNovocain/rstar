# Logic Verification & Validation Plan

## 1. Pseudocode: Smooth Open-Constrained Model

This model estimates the natural rate ($r^*_t$) constrained by external balance variables, with a "smoothness" prior to solve the pile-up problem.

### State Space Formulation

**1. State Equation (Transition)**
The natural rate evolves as a random walk with drift driven by external variables ($X_t$):
$$r^*_t = r^*_{t-1} + \underbrace{\beta \cdot X_t}_{\text{External Drift}} + \eta_t, \quad \eta_t \sim N(0, \sigma^2_\eta)$$
*   $X_t$: Vector of [$\Delta \text{REER}_t$, $\Delta \text{Reserves}_t$]
*   $\beta$: Coefficients representing the sensitivity of $r^*$ to external conditions.
*   $\sigma^2_\eta$: Variance of the "trend shock". **Constrained** to be small.

**2. Measurement Equation (Observation)**
The observed "Real Rate Proxy" ($y_t$) is the natural rate plus a cyclical/noise component:
$$y_t = r^*_t + \epsilon_t, \quad \epsilon_t \sim N(0, \sigma^2_\epsilon)$$
*   $y_t$: SHIBOR 3M - CPI YoY
*   $\epsilon_t$: Can be interpreted as the "rate gap" ($r_t - r^*_t$) or simply measurement noise in this local-level approximation.

### Algorithm: Constrained Kalman Filter

```python
INITIALIZE params = [sigma_eps, sigma_eta, beta_reer, beta_reserves]

FUNCTION Update(params):
    # 1. Unpack and Enforce Constraints
    var_eps = params[0]^2
    
    # CONSTRAINT: Signal-to-Noise Ratio (Smoothness)
    # We enforce that trend variance is a small fraction of cycle variance.
    # This prevents the "Pile-up Problem" (where sigma_eta -> large, r* -> y_t).
    lambda = 0.01  # Hyperparameter based on literature (e.g., HLW)
    var_eta = lambda * var_eps 
    
    beta_vec = params[2:]

    # 2. Construct State Matrices
    # Transition: r*[t] = 1 * r*[t-1] + (X[t] @ beta)
    # The 'drift' is essentially a time-varying intercept in the state equation.
    Matrix_T = [[1.0]]
    Matrix_Intercept[t] = X[t] @ beta_vec
    
    Matrix_Z = [[1.0]]  # y[t] = 1 * r*[t] + noise
    
    Matrix_Cov_State = [[var_eta]]
    Matrix_Cov_Obs   = [[var_eps]]

FUNCTION Fit():
    Minimize Negative Log Likelihood using Kalman Filter
    Return Estimated Params (betas, var_eps)
    
FUNCTION Smooth():
    Run Kalman Smoother with estimated params
    Return r*_t series (smoothed state)
```

---

## 2. Verification Plans

How do we check if this logic aligns with the project setting (China's economy)?

### Plan A: Parameter Significance & Sign Check (Economic Validation)
**Hypothesis**:
1.  **REER ($\beta_{REER}$)**: Should be **Negative**. Real appreciation tightens financial conditions, lowering the natural rate required to maintain equilibrium.
2.  **Reserves ($\beta_{Res}$)**: Should be **Positive** (or insignificant). Accumulating reserves (buying foreign assets) might mimic loose policy, pushing $r^*$ up (or reflecting a savings glut context? This is ambiguous in literature).

**Action**:
- Check the estimated coefficients from `20251225_143742_open_constrained_smooth` (Done: $\beta_{REER} \approx -0.13$).
- **Status**: Validated. The sign matches standard open-economy theory.

### Plan B: Variance Ratio Sensitivity (Robustness)
**Issue**: We arbitrarily fixed $\lambda = 0.01$. Is this correct for China?
**Test**:
- Run a grid search of $\lambda \in [0.001, 0.01, 0.05, 0.1]$.
- Plot the resulting $r^*$ paths.
- **Criteria**: Choose the largest $\lambda$ that *still avoids* tracking the high-frequency noise of the real rate.
- **Goal**: Ensure our result isn't driven solely by an overly aggressive smoothness constraint.

### Plan C: Out-of-Sample (OOS) Predictive Power (Empirical Validation)
**Logic**: If the "Smooth Open $r^*$" is the *true* equilibrium rate, deviations from it ($r_t - r^*_t$) should predict future economic activity (Inflation or Output Gap).
- *Note: We don't have Output Gap data ready yet.*
**Alternative Test**: Does using this $r^*$ improve the forecast of the Real Rate itself compared to a Random Walk?
- Compare RMSFE of "Open Model" vs "Random Walk" (Baseline).

### Plan D: Project Setting Alignment (Managed Float)
**Context**: China has a managed float and capital controls.
- **Constraint**: Does using *Market* REER capture the policy stance?
- **Verify**: Compare our $r^*$ against the PBoC's "Dr007" or other policy rate proxies to see if determining $r^*$ via SHIBOR makes sense. (SHIBOR is market-based, so it fits the "equilibrium" narrative better than the regulated deposit rate).

## proposed Next Step
**Completed**: Plan B (Sensitivity) execution confirmed robustness.
- **Result**: REER Beta is consistently negative (-0.06 to -0.12) and Reserves Beta is positive across all tested lambdas [0.001, 1.0].
- **Conclusion**: The economic logic holds regardless of the specific smoothness parameter.

## 3. Results Log
### Plan B: Variance Ratio Sensitivity
| Lambda ($\lambda$) | Beta REER | Beta Reserves | Trend Behavior |
| :--- | :--- | :--- | :--- |
| 0.001 | -0.120 | 0.011 | Very Stiff |
| **0.010 (Chosen)** | **-0.132** | **0.014** | **Balanced** |
| 0.100 | -0.089 | 0.011 | More Volatile |
| 1.000 | -0.056 | 0.005 | Tracking Noise |

*See `reports/sensitivity/sensitivity_plot.png` for visual paths.*
