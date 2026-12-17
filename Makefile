PY ?= python

.PHONY: install up down seed train backend frontend test

install:
	$(PY) -m pip install -r requirements.txt

up:
	docker-compose up --build -d

down:
	docker-compose down

seed:
	docker-compose up seeder

train:
	docker-compose up trainer

backend:
	PYTHONPATH=backend $(PY) -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && $(PY) -m streamlit run app.py

test:
	$(PY) -m pytest tests -q
