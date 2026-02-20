run:
	uvicorn app:app --reload

test:
	pytest -v

docker-build:
	docker build -t business-lookup .

docker-run:
	docker run -p 8000:8000 -e OPENAI_API_KEY=$${OPENAI_API_KEY} business-lookup
