# Keep the uv virtual environment outside Dropbox so each machine has its own environment.
export UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026D

.PHONY: sync test check-env paper-ja

sync:
	uv sync

check-env:
	uv run python -c "import importlib.metadata as md, sys, numpy, scipy, genice2, vdwp; print(sys.executable); print('genice2:', md.version('genice2'), 'vdwp:', md.version('vdwp'))"

test:
	uv run python -m unittest discover -s tests -v

paper-ja:
	cd paper && latexmk -lualatex -interaction=nonstopmode M2026D-ja.tex
