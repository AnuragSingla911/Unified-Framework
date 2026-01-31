# Docker Configuration Directory

This directory contains Docker-specific configuration files and scripts.

## 📁 Contents

```
docker/
├── README.md              # This file
├── env.template           # Environment variable template
├── nginx.conf             # Nginx configuration for dashboard
├── init-db.sql            # PostgreSQL initialization script
└── scripts/
    ├── calibrate.sh       # Run calibration
    ├── evaluate.sh        # Run evaluation
    └── start-dashboard.sh # Start dashboard server
```

## 🚀 Quick Start

```bash
# 1. Create .env from template
cp docker/env.template ../.env

# 2. Edit .env with your API keys
nano ../.env

# 3. Build images
cd ..
docker-compose build

# 4. Run calibration
./docker/scripts/calibrate.sh

# 5. Run evaluation
./docker/scripts/evaluate.sh

# 6. Start dashboard
./docker/scripts/start-dashboard.sh
```

## 📝 File Descriptions

### env.template
Template for environment variables. Copy to `.env` in project root and fill in your API keys.

**Required variables:**
- `OPENAI_API_KEY` - Your OpenAI API key
- `ANTHROPIC_API_KEY` - Your Anthropic API key

**Optional variables:**
- `DASHBOARD_PORT` - Dashboard port (default: 8080)
- `POSTGRES_PASSWORD` - Database password (if using PostgreSQL)
- See template for complete list

### nginx.conf
Nginx web server configuration for serving evaluation results.

**Features:**
- Static file serving from `/app/runs`
- Directory browsing enabled
- GZIP compression
- JSON/Parquet download headers
- Custom error pages

### init-db.sql
PostgreSQL database initialization script.

**Creates:**
- Schemas: `evaluation`, `calibration`
- Tables: runs, dimension_scores, judge_profiles, aggregated_scores, pairwise_comparisons
- Indexes for performance
- Views for common queries
- User permissions

### scripts/

Helper scripts for common operations.

**calibrate.sh**
```bash
./docker/scripts/calibrate.sh
```
Runs judge calibration using JudgeBench dataset.

**evaluate.sh**
```bash
./docker/scripts/evaluate.sh [config_file]
# Example: ./docker/scripts/evaluate.sh configs/custom_run.yaml
```
Runs evaluation pipeline with optional custom config.

**start-dashboard.sh**
```bash
./docker/scripts/start-dashboard.sh
```
Starts the web dashboard for viewing results.

## 🔧 Customization

### Adding Custom Scripts

Create new scripts in `docker/scripts/`:

```bash
#!/bin/bash
# my-custom-script.sh

docker-compose run --rm llm-eval <your-command>
```

Make executable:
```bash
chmod +x docker/scripts/my-custom-script.sh
```

### Modifying Nginx Config

Edit `nginx.conf` for custom dashboard behavior:
- Change port: `listen 8080;`
- Add authentication
- Custom error pages
- SSL/TLS configuration

### Database Schema Changes

Edit `init-db.sql` to modify database schema:
- Add tables
- Add indexes
- Add views
- Modify permissions

## 📚 Related Documentation

- [../DOCKER.md](../DOCKER.md) - Complete Docker guide
- [../DEPLOYMENT.md](../DEPLOYMENT.md) - Cloud deployment
- [../DOCKER_QUICK_REFERENCE.md](../DOCKER_QUICK_REFERENCE.md) - Quick commands
- [../README.md](../README.md) - Main documentation

## 🆘 Troubleshooting

**Permission errors on scripts**
```bash
chmod +x docker/scripts/*.sh
```

**Nginx won't start**
```bash
# Check config syntax
docker run --rm -v $(pwd)/docker/nginx.conf:/etc/nginx/nginx.conf:ro nginx nginx -t
```

**Database init fails**
```bash
# Check SQL syntax
docker-compose exec postgres psql -U llmeval -d llm_eval < docker/init-db.sql
```

## 💡 Tips

1. **Environment variables** - Never commit `.env` to git
2. **Scripts** - Make them idempotent (safe to run multiple times)
3. **Nginx** - Test config before deploying: `nginx -t`
4. **Database** - Always backup before schema changes
5. **Versioning** - Tag Docker images for reproducibility

---

For more information, see the main [Docker documentation](../DOCKER.md).

