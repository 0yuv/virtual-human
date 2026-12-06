PY ?= python3

.PHONY: test fit figures clean

test:
	$(PY) -m pytest -q

fit:
	$(PY) src/fit_spectrum.py

figures:
	$(PY) src/figures.py

clean:
	rm -rf .pytest_cache
	find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
