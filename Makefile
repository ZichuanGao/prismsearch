SHELL := /bin/bash
export PATH := $(CURDIR)/.venv/bin:$(HOME)/.local/bin:$(PATH)

CXX ?= g++
UNAME_M := $(shell uname -m)
SIMD_FLAGS := $(if $(filter x86_64 amd64,$(UNAME_M)),-mavx2 -mfma -mbmi2 -msse4.2,)
OMP_FLAGS := $(shell echo 'int main(){return 0;}' | $(CXX) -x c++ -fopenmp - -o /tmp/prism_mk_omp 2>/dev/null && rm -f /tmp/prism_mk_omp && echo -fopenmp)

.PHONY: build sync install test-cpp test-unit test-integration test-all lint typecheck fmt check snapshot bench serve clean

build:
	./src/prismsearch/engine/build.sh

sync:
	uv sync

install: sync

test-cpp:
	$(CXX) -O3 -std=c++17 $(OMP_FLAGS) \
		-Wall -Wextra -Werror \
		$(SIMD_FLAGS) \
		-pthread \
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
	ruff check src tests scripts setup.py
	ruff format --check src tests scripts setup.py

typecheck:
	mypy src tests scripts

fmt:
	ruff check --fix src tests scripts setup.py
	ruff format src tests scripts setup.py

check: lint typecheck test-cpp test-unit

snapshot:
	prismsearch build-index --config configs/env.yaml

bench:
	prismsearch bench --config configs/env.yaml

serve:
	prismsearch serve --config configs/env.yaml --host 0.0.0.0 --port 8088

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache .mypy_cache tests/cpp/test_engine
	find src tests -name "__pycache__" -type d -exec rm -rf {} +
