FROM python:3.12-slim

WORKDIR /opt/therapist
RUN python -m pip install --no-cache-dir "trajectory-sdk>=0.11.4"
COPY harness.py tasks.jsonl DATA_LICENSE.md /opt/therapist/

CMD ["sleep", "infinity"]
