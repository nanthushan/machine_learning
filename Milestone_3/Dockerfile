# Start from a Python base image
FROM python:3.9-slim

# Set working directory in the container
WORKDIR /app

# Copy requirements.txt first to leverage Docker caching
COPY requirements.txt ./

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Make sure the model directory exists
RUN mkdir -p Model_C
RUN mkdir -p Model_R
RUN mkdir -p scalers
RUN mkdir -p templates


# Copy the model and application code
COPY app.py ./
COPY test_api.py ./

COPY Model_C/tree_cla.joblib ./Model_C
COPY Model_R/best_rf.joblib ./Model_R


COPY scalers/scaleAbsences.joblib ./scalers
COPY scalers/scaleAge.joblib ./scalers
COPY scalers/scaleEdu.joblib ./scalers
COPY scalers/scaleGrade.joblib ./scalers
COPY scalers/scaleTime.joblib ./scalers

COPY templates/form.html ./templates
COPY templates/result.html ./templates

# Expose port 8002
EXPOSE 8002

# Command to run the application
CMD ["python", "app.py"]
