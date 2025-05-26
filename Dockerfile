
# Use Python 3.11 slim image as the base
FROM python:3.12-slim

# Set working directory inside the container
WORKDIR /app

# Copy all files from the current directory into /app
COPY . /app

RUN apt-get update && apt-get install -y zlib1g-dev libjpeg-dev libfreetype6-dev libpng-dev libtiff5-dev libopenjp2-7 libtiff5-dev
RUN apt-get install -y gcc g++ git
RUN apt-get install -y python3-tk

# Install Python dependencies
RUN pip install tqdm
RUN pip install flloat
RUN pip install numpy
RUN pip install pddlgym
RUN pip install pylogics
RUN pip install .

# RUN python $(pwd)/paper_experiments/generator.py --venv-dir $(pwd)/venv --sandbox-dir $(pwd)/sandbox-dump --exp-dir $(pwd)/paper_experiments/exp-1
RUN python3 $(pwd)/paper_experiments/generator_podman.py --sandbox-dir $(pwd)/sandbox-dump --exp-dir $(pwd)/paper_experiments/exp-1

# Set default command to run the app
ENTRYPOINT ["python", "/app/paper_experiments/run.py"]