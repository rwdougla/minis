# minismith: photo or drawing + prompt -> printable STL.
#
# Nothing third-party lives in this repo. ComfyUI, both virtualenvs and the
# model weights are installed under VENDOR_DIR, which is outside the tree by
# default. To keep them inside it: make setup VENDOR_DIR=$PWD/.vendor
# (.vendor/ is git-ignored). Put permanent overrides in local.mk (also ignored).

-include local.mk

SHELL := /bin/bash
.SHELLFLAGS := -e -o pipefail -c
.DEFAULT_GOAL := help
.DELETE_ON_ERROR:

# --- pinned third-party versions -------------------------------------------
COMFYUI_REPO        ?= https://github.com/Comfy-Org/ComfyUI
COMFYUI_COMMIT      ?= 908b255d84823bcd8449ce149bdd1ef3706a6490
# ^ v0.50.0
TORCH_VERSION       ?= 2.14.1
TORCHVISION_VERSION ?= 0.29.1
TORCH_INDEX         ?= https://download.pytorch.org/whl/cu130

# --- locations ---------------------------------------------------------------
PYTHON      ?= python3
CACHE_HOME  := $(or $(XDG_CACHE_HOME),$(HOME)/.cache)
VENDOR_DIR  ?= $(CACHE_HOME)/minismith
COMFYUI_DIR := $(VENDOR_DIR)/ComfyUI
COMFY_VENV  := $(VENDOR_DIR)/venv-comfyui
APP_VENV    := $(VENDOR_DIR)/venv-app
DATA_DIR    := $(VENDOR_DIR)/data
STAMPS      := $(VENDOR_DIR)/stamps
PORT        ?= 8188

# --- options for the pipeline targets ----------------------------------------
IMAGE  ?=
PROMPT ?=
NAME   ?=
SEED   ?= 1
ARGS   ?=

# PROMPT and friends reach the recipes through the environment, so apostrophes
# and quotes in a prompt cannot break the shell command.
export IMAGE PROMPT NAME SEED PORT
export MINISMITH_VENDOR_DIR := $(abspath $(VENDOR_DIR))

RUN := $(APP_VENV)/bin/minismith

COMFY_STAMP := $(STAMPS)/comfyui-$(COMFYUI_COMMIT)-torch$(TORCH_VERSION)
APP_STAMP   := $(STAMPS)/app

.PHONY: help setup comfyui app models models-refine serve mini art sculpt stl \
        test doctor clean clean-input distclean

help: ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(firstword $(MAKEFILE_LIST)) Makefile | sort -u \
	  | awk -F':.*?## ' '{printf "  %-14s %s\n", $$1, $$2}'
	@echo
	@echo '  Example: make mini IMAGE=me.jpg PROMPT="a dwarf cleric with a warhammer" NAME=cleric'
	@echo '  Third-party files: $(VENDOR_DIR)'

setup: comfyui app models ## Install everything (about 40 GB of model weights)

comfyui: $(COMFY_STAMP) ## Fetch pinned ComfyUI and install its dependencies

$(COMFY_STAMP):
	mkdir -p "$(STAMPS)" "$(DATA_DIR)"
	test -d "$(COMFYUI_DIR)/.git" || git init -q "$(COMFYUI_DIR)"
	git -C "$(COMFYUI_DIR)" fetch -q --depth 1 "$(COMFYUI_REPO)" "$(COMFYUI_COMMIT)"
	git -C "$(COMFYUI_DIR)" -c advice.detachedHead=false checkout -q FETCH_HEAD
	$(PYTHON) -m venv "$(COMFY_VENV)"
	"$(COMFY_VENV)/bin/pip" install -q --upgrade pip
	"$(COMFY_VENV)/bin/pip" install -q "torch==$(TORCH_VERSION)" \
	  "torchvision==$(TORCHVISION_VERSION)" --index-url "$(TORCH_INDEX)"
	"$(COMFY_VENV)/bin/pip" install -q -r "$(COMFYUI_DIR)/requirements.txt"
	touch "$@"

app: $(APP_STAMP) ## Install this repo's own Python package

$(APP_STAMP): pyproject.toml
	mkdir -p "$(STAMPS)"
	$(PYTHON) -m venv "$(APP_VENV)"
	"$(APP_VENV)/bin/pip" install -q --upgrade pip
	"$(APP_VENV)/bin/pip" install -q -e '.[test]'
	touch "$@"

models: ## Download and verify the required model weights
	$(PYTHON) src/minismith/models.py core

models-refine: ## Also download the optional detail-refiner weights (about 5 GB)
	$(PYTHON) src/minismith/models.py refine

serve: comfyui app ## Run ComfyUI in the foreground (keeps models warm between runs)
	exec $(RUN) serve

mini: comfyui app ## IMAGE + PROMPT -> STL, all steps
	$(RUN) make "$$IMAGE" --prompt "$$PROMPT" --name "$$NAME" --seed "$$SEED" $(ARGS)

art: comfyui app ## Step 1 only: IMAGE + PROMPT -> character art to choose from
	$(RUN) art "$$IMAGE" --prompt "$$PROMPT" --name "$$NAME" --seed "$$SEED" $(ARGS)

sculpt: comfyui app ## Steps 2 and 3 only: IMAGE (character art) -> STL
	$(RUN) sculpt "$$IMAGE" --name "$$NAME" --seed "$$SEED" $(ARGS)

stl: app ## Step 3 only: IMAGE (a .glb/.obj/.stl mesh) -> printable STL, no GPU
	$(RUN) stl "$$IMAGE" --name "$$NAME" $(ARGS)

test: app ## Run the tests (no GPU or models needed)
	"$(APP_VENV)/bin/python" -m pytest -q

doctor: ## Check the GPU, disk space and what is installed
	@$(PYTHON) src/minismith/models.py --check

clean: ## Delete generated output (out/)
	rm -rf out

clean-input: ## Delete the copies of your images held by ComfyUI
	rm -rf "$(DATA_DIR)/input/minismith" "$(DATA_DIR)/output/minismith" "$(DATA_DIR)/temp"

distclean: ## Print how to remove ComfyUI, the virtualenvs and all model weights
	@echo 'Not deleting automatically. To reclaim the space:'
	@echo '  rm -rf "$(VENDOR_DIR)"'
