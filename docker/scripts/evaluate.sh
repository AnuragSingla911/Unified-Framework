#!/bin/bash
# Run evaluation in Docker

set -e

CONFIG=${1:-configs/run.yaml}

echo "🚀 Running Evaluation"
echo "📋 Config: $CONFIG"

docker-compose run --rm -e RUN_CONFIG=$CONFIG evaluation

echo "✅ Evaluation complete"
echo "📁 Results in: ./runs/"

