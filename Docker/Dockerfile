# # Reference submission container for EchoRisk-MICCAI 2026.
# #
# # TASK_ID is fixed at build time, not at run time (the container is
# # invoked with no arguments — see docs/HARNESS_SPEC.md §5). Build one
# # image per task you are submitting to.
# #
# #   docker build --build-arg TASK_ID=1 -t <team>-task1:final .
# #   docker build --build-arg TASK_ID=2 -t <team>-task2:final .
# #   docker build --build-arg TASK_ID=3 -t <team>-task3:final .

# FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# # Replace with your actual dependencies. This reference image only needs
# # Python + a CSV standard-library round trip, so no ML framework is
# # installed here — add torch/tensorflow/etc. as your real model requires.
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     python3 python3-pip \
#     && rm -rf /var/lib/apt/lists/*

# WORKDIR /app

# ARG TASK_ID
# ENV TASK_ID=${TASK_ID}

# COPY infer.py .
# COPY entrypoint.sh .
# RUN chmod +x entrypoint.sh

# # Copy your model weights and additional code here, e.g.:
# # COPY model/ ./model/

# ENTRYPOINT ["./entrypoint.sh"]

############
# Task 2
############
# FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

# RUN apt-get update && apt-get install -y \
#     python3 \
#     python3-pip

# WORKDIR /app

# ARG TASK_ID
# ENV TASK_ID=${TASK_ID}

# COPY Docker/requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# COPY . /app

# RUN chmod +x /app/Docker/entrypoint.sh

# ENTRYPOINT ["/app/Docker/entrypoint.sh"]


# # cd /path/to/echorisk-docker_task3

# # docker build \
# #   --build-arg TASK_ID=2 \
# #   -f Docker/Dockerfile \
# #   -t echorisk-task2:submit_Aug12 \
# #   .

# # docker run -it \
# #     --gpus '"device=0"' \
# #     --memory 40g \
# #     --shm-size=512m \
# #     -v /path/to/Task2/dicom:/input:ro \
# #     -v /path/to/output_task2:/output \
# #     --entrypoint bash \
# #     echorisk-task2:submit_Aug12

# # docker run --rm --network none --gpus '"device=0"' \
# #     --memory 40g \
# #     --shm-size=512m \
# #     -v /path/to/Task2/dicom:/input:ro \
# #     -v /path/to/output_task2:/output \
# #     echorisk-task2:final

# ## official template
# # docker run --rm --network none --gpus '"device=0"' \
# #   --memory 40g \
# #   --shm-size 512m \
# #   -v /path/to/local/test_case:/input:ro \
# #   -v /path/to/local/output:/output \
# #   your-image:tag

# ## Docker submission
# # docker login docker.synapse.org -u <your-username>
# # docker build --build-arg TASK_ID=2 -f Docker/Dockerfile -t docker.synapse.org/<your-project>/echorisk-task2:submit .
# # docker push docker.synapse.org/<your-project>/echorisk-task2:submit

############
# Task 3
############
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip

WORKDIR /app

ARG TASK_ID
ENV TASK_ID=${TASK_ID}

COPY Docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

RUN chmod +x /app/Docker/entrypoint.sh

ENTRYPOINT ["/app/Docker/entrypoint.sh"]


# # cd /path/to/echorisk-docker_task3

# # docker build \
# #   --build-arg TASK_ID=3 \
# #   -f Docker/Dockerfile \
# #   -t echorisk-task3:final \
# #   .

# # docker run -it \
# #     --gpus '"device=0"' \
# #     --memory 40g \
# #     --shm-size=512m \
# #     -v /path/to/Task3/dicom:/input:ro \
# #     -v /path/to/output_task3:/output \
# #     --entrypoint bash \
# #     echorisk-task3:final

# # docker run --rm --network none --gpus '"device=0"' \
# #     --memory 40g \
# #     --shm-size=512m \
# #     -v /path/to/Task3/dicom:/input:ro \
# #     -v /path/to/output_task3:/output \
# #     echorisk-task3:final

# ## official template
# # docker run --rm --network none --gpus '"device=0"' \
# #   --memory 40g \
# #   --shm-size 512m \
# #   -v /path/to/local/test_case:/input:ro \
# #   -v /path/to/local/output:/output \
# #   your-image:tag

# ## Docker submission
# # docker login docker.synapse.org -u <your-username>
# # docker build --build-arg TASK_ID=3 -f Docker/Dockerfile -t docker.synapse.org/<your-project>/echorisk-task3:submit .
# # docker push docker.synapse.org/<your-project>/echorisk-task3:submit



############
# Task 1
############
# FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

# RUN apt-get update && apt-get install -y \
#     python3 \
#     python3-pip

# WORKDIR /app

# ARG TASK_ID
# ENV TASK_ID=${TASK_ID}

# COPY Docker/requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# COPY . /app

# RUN chmod +x /app/Docker/entrypoint.sh

# ENTRYPOINT ["/app/Docker/entrypoint.sh"]


# cd /path/to/echorisk-docker_task3

# docker build \
#   --build-arg TASK_ID=1 \
#   -f Docker/Dockerfile \
#   -t echorisk-task1-dino:final \
#   .

# docker run -it \
#     --gpus '"device=0"' \
#     --memory 40g \
#     --shm-size=512m \
#     -v /path/to/Task1/dicom:/input:ro \
#     -v /path/to/output_task1:/output \
#     --entrypoint bash \
#     echorisk-task1-dino:final

# docker run --rm --network none --gpus '"device=0"' \
#     --memory 40g \
#     --shm-size=512m \
#     -v /path/to/Task1/dicom:/input:ro \
#     -v /path/to/output_task1:/output \
#     echorisk-task1-dino:final

## official template
# docker run --rm --network none --gpus '"device=0"' \
#   --memory 40g \
#   --shm-size 512m \
#   -v /path/to/local/test_case:/input:ro \
#   -v /path/to/local/output:/output \
#   your-image:tag

## Docker submission
# docker login docker.synapse.org -u <your-username>
# docker build --build-arg TASK_ID=1 -f Docker/Dockerfile -t docker.synapse.org/<your-project>/echorisk-task1-dino:submit .
# docker push docker.synapse.org/<your-project>/echorisk-task1-dino:submit