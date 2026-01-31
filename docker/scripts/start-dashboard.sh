#!/bin/bash
# Start dashboard server

set -e

PORT=${DASHBOARD_PORT:-8080}

echo "🌐 Starting Dashboard"
echo "🔗 URL: http://localhost:$PORT"

docker-compose --profile dashboard up -d dashboard

echo "✅ Dashboard running"
echo "📊 Browse evaluation results at http://localhost:$PORT"

