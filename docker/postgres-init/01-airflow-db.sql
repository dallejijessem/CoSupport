-- Une seule instance PostgreSQL partagée (docs/00_prerequis_minimum.md) : base `triage` (app) + base `airflow`.
CREATE DATABASE airflow OWNER triage;
