#!/bin/bash
# Run calibration in Docker

set -e

echo "🔧 Running Judge Calibration"

docker-compose run --rm calibration

echo "✅ Calibration complete"
echo "📁 Results saved to: ./runs/calibration/"

