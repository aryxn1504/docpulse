# Docker, CI/CD & Cloud Deployment

## Multi-Stage Container Builds
Production Dockerfiles keep image sizes small and attack surfaces narrow by separating build toolchains from the final runtime image. Copy dependency manifests (requirements.txt or package.json) before application source code so Docker layer caching avoids reinstalling packages on every code edit. Always run the final container process as a non-root user and expose only the required port.

## Docker Compose Orchestration
Local multi-service stacks wire the API, PostgreSQL database, and Redis cache onto a private Compose bridge network using service hostnames rather than localhost. Named volumes preserve database state across container restarts, and healthcheck blocks combined with depends_on condition service_healthy stop the API from crashing before the database finishes booting.

## Automated CI with GitHub Actions
Continuous integration workflows triggered on push and pull request should install locked dependencies, run linting/type checks, execute unit and API integration tests with pytest or Jest, and fail fast on regressions. Caching pip or npm directories cuts CI execution time by 50% or more on subsequent runs.

## Zero-Secret Hygiene
Never bake API keys, database URLs, or JWT secrets into Docker images or git commits. Supply .env.example with placeholder values in version control, load real secrets through runtime environment variables or cloud secret managers, and include .env and local SQLite data directories in .gitignore.
