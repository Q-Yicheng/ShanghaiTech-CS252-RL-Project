PYTHON ?= python
WORKERS ?= 2
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MPLCONFIGDIR ?= /tmp/si252-mpl
export XDG_CACHE_HOME ?= /tmp/si252-cache

.PHONY: reproduce structural learning verify figures papers slides analysis products
reproduce:
	$(MAKE) structural
	$(MAKE) learning
	$(MAKE) verify
	$(MAKE) figures
	$(MAKE) products
structural:
	$(PYTHON) code/run_oracles.py
	$(PYTHON) code/check_thresholds.py
	$(PYTHON) code/matched_quality.py
	$(PYTHON) code/bandwidth.py
	$(PYTHON) code/window_budget.py
	$(PYTHON) code/observation.py
learning:
	$(PYTHON) code/run_learning.py --workers $(WORKERS)
	$(PYTHON) code/learn_transfer.py --workers $(WORKERS)
	$(PYTHON) code/learn_epoch_diagnostic.py
	$(PYTHON) code/run_readout.py --workers $(WORKERS)
	$(PYTHON) code/readout_events.py
	$(PYTHON) code/decode_train.py --counts results/decode_counts --workers $(WORKERS)
	$(PYTHON) code/decode_experiment.py --counts results/decode_counts
verify:
	$(PYTHON) code/check_quality.py
	$(PYTHON) code/check_learning.py
	$(PYTHON) code/check_analytic.py
	$(PYTHON) code/check_window.py
	$(PYTHON) code/check_readout.py
	$(PYTHON) code/decode_check.py
figures:
	$(PYTHON) code/plot_results.py
	$(PYTHON) code/plot_bandwidth.py
	$(PYTHON) code/plot_extensions.py
papers:
	$(PYTHON) code/report_tables.py
	mkdir -p build/en build/zh deliverables
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/en report/en.tex
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/zh report/zh.tex
	cp build/en/en.pdf deliverables/report-en.pdf
	cp build/zh/zh.pdf deliverables/report-zh.pdf
analysis:
	$(PYTHON) code/report_tables.py
	mkdir -p build/analysis build/analysis_en deliverables
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/analysis report/analysis.tex
	cp build/analysis/analysis.pdf deliverables/results-analysis-zh.pdf
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/analysis_en report/analysis_en.tex
	cp build/analysis_en/analysis_en.pdf deliverables/results-analysis-en.pdf
slides:
	mkdir -p build/slides
	latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/slides slides/slides.tex
	cp build/slides/slides.pdf slides/slides.pdf
products:
	$(MAKE) papers
	$(MAKE) analysis
	$(MAKE) slides
