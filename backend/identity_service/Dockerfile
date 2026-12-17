FROM python:3.12-slim

WORKDIR /code/app

COPY ./violens_auth /code/violens_auth
COPY ./identity_service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade -r ./requirements.txt

COPY ./identity_service .

EXPOSE 8003

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003"]
