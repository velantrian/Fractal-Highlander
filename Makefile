PYTHON ?= python3
export PYTHONPATH := src:.

test: test-contracts test-lab

test-contracts:
	$(PYTHON) -m pytest -q -p no:cacheprovider $$(cat tests/contract_suite.txt)

test-collect:
	$(PYTHON) -m pytest --collect-only -q -p no:cacheprovider tests

test-lab:
	$(PYTHON) -m pytest -q -p no:cacheprovider tests/test_ladybug_smoke.py tests/test_ladybug_parameters.py tests/test_sqlite_meta.py tests/test_lab_file_backend_isolation.py tests/test_lab_cycle_atomicity.py tests/test_lab_diamond_resurrection.py tests/test_lab_raw_write_gate.py tests/test_lab_tombstone_guard.py tests/test_lab_backend_hardening.py
