FROM python:3.11-slim

WORKDIR /MCARS

# Install dependencies first so this layer is cached between code changes
COPY requirements.txt /MCARS/
RUN pip install --no-cache-dir -r requirements.txt

COPY . /MCARS/

# Port MCARS listens on inside the container. Override at run time, e.g.:
#   docker run -e MCARS_PORT=9000 -p 9000:9000 <image>
# or keep it and only change the port on the host side:
#   docker run -p 9000:8080 <image>
ENV MCARS_PORT=8080
# Job API results (see mcars_api.py). Mount a volume here so results survive container restarts:
#   docker run -p 8080:8080 -v mcars_jobs:/MCARS/jobs <image>
ENV MCARS_JOBS_DIR=/MCARS/jobs
EXPOSE 8080

# Shell form so $MCARS_PORT is expanded; exec makes python PID 1 so Ctrl+C / docker stop work
CMD exec python main.py --port "$MCARS_PORT"
