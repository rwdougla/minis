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
SEED   ?=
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
	@echo "$$MINI_HELP"
	@echo
	@echo 'Third-party files: $(VENDOR_DIR)'

define MINI_HELP

Settings for make mini:
  IMAGE=me.jpg              photo or drawing to start from (required)
  PROMPT="a dwarf cleric"   who the character is (required for photos)
  NAME=cleric               output goes to out/NAME_SEED/ (default: image name)
  SEED=2                    change it for a different result (default: 1)
  ARGS="..."                any of the options below, separated by spaces

  Size and printing
    --height 32             figure height in mm, without the base but including
                            hats and raised weapons
    --printer filament      thicken parts under 1.0 mm (default: resin, 0.4 mm)
    --min-thickness 0.8     or set that in mm: about twice your nozzle; 0 = off
    --base 32               base diameter in mm; 0 = no base (default: auto)
    --no-level              keep the pose's tilt instead of standing it flat

  Character and detail
    --kind drawing          IMAGE is a drawing, not a photo
    --quality               40 drawing steps instead of 4 (much slower)
    --refine                sharper sculpted detail (needs make models-refine)
    --resolution 1024       coarser sculpt: 1024, 1280 or 1536 (default: 1536)
    --faces 300000          triangle budget for the sculpt (default: 500000)

Examples:
  make mini IMAGE=me.jpg PROMPT="a dwarf cleric" NAME=cleric SEED=2 ARGS="--refine --height 26"
  make mini IMAGE=sketch.png NAME=wizard ARGS="--kind drawing --min-thickness 0.8"
  make stl IMAGE=out/cleric_2/sculpt.glb ARGS="--height 40"   # resize, no GPU
endef
export MINI_HELP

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
