"""Cloud document platform: Cognito, PostgreSQL, S3 and SQS around the RAG core.

The default local app (backend.api) never imports this package. The cloud
entry points are backend.cloud.app (API), backend.cloud.worker and
backend.cloud.migrate.
"""
