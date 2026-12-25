# Inference container for the CI/CD build failure prediction model
FROM python:3.13-slim

WORKDIR /app

# Install libraries first, so Docker can reuse this layer when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The trained model, the inference script and its web page
COPY model.pkl inference.py ./
COPY templates/ templates/

# The test data, in the place where inference.py reads it
COPY data/cicd_build_test_data.csv /input/data/

# Run as an ordinary user that may write to the two data folders
RUN useradd --uid 10001 --no-create-home predictor \
    && mkdir /output && chown -R 10001 /input /output
USER 10001

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 5000
CMD ["python", "inference.py"]
