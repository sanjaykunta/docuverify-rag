.PHONY: install test demo ui

install:
	python -m pip install -e ".[dev,ui,pdf,docx]"

test:
	pytest -q

demo:
	sourceguard ask "What was the Northstar facility uptime?" examples/acme_sustainability.txt

ui:
	sourceguard-ui
