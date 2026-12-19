FROM python:3.12.10-slim
WORKDIR study
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY source_control source_control
COPY design design
CMD ["python", "-m", "source_control", "published-counts"]
