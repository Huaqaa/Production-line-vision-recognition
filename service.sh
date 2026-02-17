#!/bin/bash

# define the Python path in conda environment
PYTHON_EXEC="/home/user/envs/image_recognition/bin/python"

# define the project path of image recognition 
PROJECT_PATH="/home/user/envs/image_recognition/main"

# setting NVIDIA envirinment variables
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log

# catch system dropping signal - (SIGTERM) or Ctrl+C (SIGINT)
# when service stopped, execute "kill_all" function
trap 'kill_all' SIGINT SIGTERM

kill_all() {
        kill 0
}

cd "$PROJECT_PATH"

if [ -f .env ]; then
    set -a  
    source .env
    set +a  
    echo "Successfully loaded .env file"
else
    echo "ERROR: .env file not found in $PROJECT_PATH"
fi

echo "Starting File Server Cleaner..."
$PYTHON_EXEC -u clean.py &

echo "Starting Line A..."
$PYTHON_EXEC -u line_a.py &


wait

