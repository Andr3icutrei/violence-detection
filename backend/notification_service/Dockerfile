FROM python:3.12-slim

WORKDIR /code/app

COPY ./notification_service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade -r ./requirements.txt

COPY ./notification_service .

CMD ["python", "main.py"]
