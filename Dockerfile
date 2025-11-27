# Use official Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip
# install gunicorn separately (not included in pinned requirements)
RUN pip install gunicorn
RUN pip install -r /app/requirements.txt

# Copy the repo
COPY . /app

# Expose port
EXPOSE 5000

ENV FLASK_APP=src.predict.api
ENV MODEL_PATH=/app/models/churn_model_v1.pkl

# Start gunicorn to serve the flask app
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "src.predict.api:app", "--workers", "1"]
