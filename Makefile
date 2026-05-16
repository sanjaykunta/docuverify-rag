.PHONY: install test demo ui

install:
	python -m pip install -e ".[dev,ui,pdf,docx]"

test:
	pytest -q

demo:
	docuverify ask "What was the Northstar facility uptime?" examples/acme_sustainability.txt

ui:
	docuverify-ui
