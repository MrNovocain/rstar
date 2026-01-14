# Supervisor Presentation Guide: Open-Economy Constrained r*

**Goal**: Demonstrate competence, structural correctness, and rapid progress (Day 10 status in 2 days).

---

## Phase 1: The "I have my act together" Setup
Before you call/meeting, have these ready:
1.  **Terminal**: Open at `w:\Research\rstar`.
2.  **Editor**: Split screen. Left: `src/models/baseline.py`. Right: `reports/model_comparison.png`.
3.  **PDF Viewer**: Your "Memo" (even if just a draft outline).

---

## Phase 2: The Demo (5 Minutes)

### Step 1: The "One-Liner" (Confidence)
**Say**: "I've built a fully reproducible pipeline. I can re-estimate the entire history with one command."
**Action**: Run this in terminal:
```bash
just all
```
(or `python src/fit.py --model open` if `just` isn't there yet).
*Point out the logs showing "Optimizing MLE..." to show it's actually calculating, not hardcoded.*

### Step 2: The "Hood Pop" (Competence)
**Say**: "I wanted to ensure the external constraints enter the *state transition*, not just the measurement equation, to avoid the critiques of simple regression models."
**Action**: Open `src/models/baseline.py` and highlight **Lines 170-177**:
```python
# State Intercept: c_t = X_t * Beta
if self.k_exog > 0:
    # params[2:] are the betas
    betas = np.array(params[2:])
    intercept = self.exog @ betas
    self['state_intercept'] = intercept.reshape(1, -1)
```
**Why**: This proves you didn't just run a "black box" package; you customized the State Space Model matrix operations. Professors love this.

### Step 3: The Result (Interpretation)
**Action**: Open `reports/model_comparison.png` (or the rolling metrics CSV).
**Say**: 
"Here is the comparison. 
- **Blue**: Traditional Closed-Economy r* (Local Level).
- **Red** (if plotted): Open-Economy Constrained r*.
You can see the deviation around [Year X], which corresponds to [Event Y - e.g. 2015 811 Reform]. The constraint adds information that the closed model misses."

### Step 4: The Honest Limit (Academic Integrity)
**Say**: "Currently, the REER coefficient p-value is 0.07. It's borderline. I am now entering the 'Robustness' phase to test if accurate Reserves data improves this signal, rather than p-hacking the current data."

---

## Phase 3: The Ask
**Don't just show; ask for guidance.**
1.  "Does this 'State Transition Intercept' structure match what you had in mind for the 'Open Constraint'?"
2.  "I'm using 1-step-ahead RMSE for validation. Do you prefer a different metric for this specific literature?"

---

## Summary Checklist
- [ ] Clean Repo (`ls -R` looks professional).
- [ ] Reproducible Command works.
- [ ] You can explain `state_intercept` math.
- [ ] You are honest about p-values.
