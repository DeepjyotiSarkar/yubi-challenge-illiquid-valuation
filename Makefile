IMAGE ?= yubi-illiquid:1.0.0
PY ?= python3

.PHONY: run test docker-build local local-test value clean

## One command: build the pinned container and run the full pipeline end to end.
run: docker-build
	mkdir -p artifacts
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" $(IMAGE)

## Run the automated test suite inside the same container.
test: docker-build
	docker run --rm $(IMAGE) python -m pytest

docker-build:
	docker build -t $(IMAGE) .

## Without Docker (needs: pip install --no-deps -r requirements.lock)
local:
	PYTHONPATH=src $(PY) -m illiquid run --out artifacts

local-test:
	PYTHONPATH=src $(PY) -m pytest

## Example: mark one bond after `make local`
value:
	PYTHONPATH=src $(PY) -m illiquid value --bond-id INE00012 --day 250 --artifacts artifacts

clean:
	rm -rf artifacts .pytest_cache .hypothesis
