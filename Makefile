.PHONY: install test smoke prepare-seed prepare-seediv prepare-case prepare-brainwave prepare-swell

install:
	python -m pip install -r requirements.txt

test:
	python -m pytest tests -q

smoke:
	python tests/smoke_test.py

prepare-seed:
	python scripts/prepare_data.py --dataset seed

prepare-seediv:
	python scripts/prepare_data.py --dataset seediv

prepare-case:
	python scripts/prepare_data.py --dataset case

prepare-brainwave:
	python scripts/prepare_data.py --dataset brainwave

prepare-swell:
	python scripts/prepare_data.py --dataset swell
