.PHONY: setup data fit_baseline fit_open evaluation plots report all

setup:
	@echo "Setting up environment..."
	pip install .

data:
	@echo "Processing data..."
	python src/data_build.py

fit_baseline:
	@echo "Fitting baseline model..."
	python src/fit.py --model baseline

fit_open:
	@echo "Fitting open-economy constrained model..."
	python src/fit.py --model open

evaluation:
	@echo "Running rolling evaluation..."
	python src/eval.py

plots:
	@echo "Generating figures..."
	python src/plots.py

report:
	@echo "Compiling report..."
	# Placeholder for report compilation command

all: setup data fit_baseline fit_open evaluation plots report
