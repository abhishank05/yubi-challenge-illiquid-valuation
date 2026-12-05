PYTHON ?= python
IMAGE_NAME ?= yubi-p2

.PHONY: run test docker-build docker-run serve clean

run:
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m pytest -v tests/

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" $(IMAGE_NAME)

serve:
	$(PYTHON) -m src.cli serve --host 0.0.0.0 --port 8000

clean:
	rm -rf artifacts/*.json artifacts/*.html .pytest_cache **/__pycache__
