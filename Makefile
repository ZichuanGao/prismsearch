SHELL := /bin/bash
export PATH := $(HOME)/.local/bin:$(PATH)

.PHONY: build install test-cpp test-unit test-integration test-all lint fmt check snapshot bench serve clean

build:
	./src/prismsearch/engine/build.sh

install: build
	pip3 install --user --no-build-isolation --no-deps -e .

test-cpp:
	g++ -O3 -std=c++17 -fopenmp \
		-Wall -Wextra -Werror \
		-mavx2 -mfma -mbmi2 -msse4.2 \
		-Isrc/prismsearch/engine \
		tests/cpp/test_engine.cpp \
		-o tests/cpp/test_engine
	./tests/cpp/test_engine
	rm -f tests/cpp/test_engine

test-unit:
	pytest tests/unit

test-integration:
	pytest tests/integration

test-all: test-cpp
	pytest tests/unit tests/integration

lint:
	ruff check src tests
	ruff format --check src tests

fmt:
	ruff check --fix src tests
	ruff format src tests

check: lint test-cpp test-unit

snapshot:
	prismsearch build-index --config configs/env.yaml

bench:
	prismsearch bench --config configs/env.yaml

serve:
	prismsearch serve --config configs/env.yaml --host 0.0.0.0 --port 8088

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache tests/cpp/test_engine
	find src tests -name "__pycache__" -type d -exec rm -rf {} +
