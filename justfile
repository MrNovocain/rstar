# Justfile for r* estimation project

set shell := ["powershell", "-c"]

# DEFAULT: Setup, Data, Fit, Eval, Plot
all: setup data fit_baseline fit_open evaluation plots report

# 0. Setup
setup:
    pip install -e .

# 1. Data Build
data:
    python src/data_build.py

# 2. Model Fitting
fit_baseline:
    python src/fit.py --model baseline

fit_open:
    python src/fit.py --model open

fit_open_smooth:
    python src/fit.py --model open --smooth

# 3. Evaluation
evaluation:
    python src/eval.py

# 4. Plots
plots:
    python src/compare_models.py

# 5. Report
report:
    @echo "Report generation logic here (e.g. compiling markdown/latex)"
