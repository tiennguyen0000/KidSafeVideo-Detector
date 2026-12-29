# PostgreSQL metadata database

Docker Compose runs one `postgres` service, using PostgreSQL 16 and the `pgdata` volume.

On a fresh volume, `01-init-postgres.sql` creates application tables, indexes and triggers; `07-add-mode-jobs.sql` creates durable inference/training jobs. Airflow creates and migrates its own tables on startup in the same database. Existing table names and composite keys are retained for application compatibility.

Metadata includes videos_meta, videos_content, video_preprocess, samples, fusion_config, model_registry, search_results, predictions, training_metrics, sample_predictions, gate_weights, inference_jobs and training_jobs. Video files, frame samples, embeddings and model artifacts remain in MinIO.

Initialization scripts only run for an empty volume. Apply subsequent migrations explicitly to existing databases. Do not attach volumes from a different database deployment or PostgreSQL major version directly; migrate through a logical backup and verify table counts before switching clients.

```sh
docker compose up -d postgres
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT version();"'
```
