FROM pytorch/pytorch:2.5.1-cpu

WORKDIR /app
COPY repo /app/repo
WORKDIR /app/repo

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1

# The task only needs torch + the standard library; no runtime network access.
CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
