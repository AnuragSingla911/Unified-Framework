#!/bin/bash
set -e

# Docker entrypoint script for LLM Evaluation Framework

echo "🚀 Starting LLM Evaluation Framework..."

# Wait for PostgreSQL if enabled
if [ "$USE_POSTGRES" = "true" ]; then
    echo "⏳ Waiting for PostgreSQL..."
    while ! nc -z postgres 5432; do
        sleep 1
    done
    echo "✅ PostgreSQL is ready"
fi

# Wait for Redis if enabled
if [ "$USE_REDIS" = "true" ]; then
    echo "⏳ Waiting for Redis..."
    while ! nc -z redis 6379; do
        sleep 1
    done
    echo "✅ Redis is ready"
fi

# Create necessary directories
mkdir -p /app/data /app/runs /app/.cache

# Check for API keys
if [ -z "$OPENAI_API_KEY" ] && [ -z "$ANTHROPIC_API_KEY" ]; then
    echo "⚠️  Warning: No API keys found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY"
fi

# Execute the command
echo "▶️  Executing: $@"
exec "$@"

