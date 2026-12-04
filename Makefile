.PHONY: clean-data clean-runs clean-cache clean-all fresh

# remove downloaded datasets (keep trained models)
clean-data:
	rm -rf data/

# remove checkpoints (keep downloaded datasets, and the run logs in logs/)
clean-runs:
	rm -rf checkpoints/

# remove python cache only (safe, never destructive)
clean-cache:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# remove data, checkpoints and caches (run logs in logs/ are kept)
clean-all: clean-cache
	rm -rf data/ checkpoints/

# full reset and venv sync
fresh: clean-all
	uv sync
