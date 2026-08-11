.PHONY: test audit prepare-data setup-training

test:
	python -m pytest -q

audit:
	python scripts/audit_release.py

prepare-data:
	python scripts/prepare_data.py

setup-training:
	bash training/tinker/setup.sh
