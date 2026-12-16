# Keep the uv virtual environment outside Dropbox so each machine has its own environment.
export UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026D

.PHONY: sync check-env test replot paper paper-ja

sync:
	uv sync

check-env:
	uv run python -c "import importlib.metadata as md, sys, numpy, scipy, genice2, vdwp; print(sys.executable); print('genice2:', md.version('genice2'), 'vdwp:', md.version('vdwp'))"

test:
	python3 -m unittest discover -s tests -v

replot:
	uv run python scripts/screen_low_tc.py --replot-only
	uv run python scripts/plot_mt2022_vle_trajectories.py
	uv run python scripts/plot_flagship_py_diagrams.py
	uv run python scripts/run_temperature_dependence.py --replot-only
	uv run python scripts/run_forcefield_and_deltaf_study.py --replot-only

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode M2026D.tex

paper-ja:
	cd paper && latexmk -lualatex -interaction=nonstopmode M2026D-ja.tex
