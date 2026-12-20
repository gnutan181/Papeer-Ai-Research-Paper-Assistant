"""documents and jobs

Revision ID: 0001_jobs
Revises:
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_jobs"
down_revision = None
branch_labels = None
depends_on = None

# The database refuses a job state change that the application does not allow.
CHECK_TRANSITION = """
CREATE FUNCTION check_job_transition() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF (OLD.status, NEW.status) NOT IN (
    ('PENDING', 'QUEUED'), ('PENDING', 'CANCELLED'),
    ('QUEUED', 'PROCESSING'), ('QUEUED', 'CANCELLED'), ('QUEUED', 'DEAD_LETTERED'),
    ('PROCESSING', 'QUEUED'), ('PROCESSING', 'RETRYING'), ('PROCESSING', 'COMPLETED'),
    ('PROCESSING', 'FAILED'), ('PROCESSING', 'CANCELLED'), ('PROCESSING', 'DEAD_LETTERED'),
    ('RETRYING', 'QUEUED'), ('RETRYING', 'CANCELLED'), ('RETRYING', 'DEAD_LETTERED'),
    ('FAILED', 'PENDING'), ('FAILED', 'CANCELLED'),
    ('CANCELLED', 'PENDING'),
    ('DEAD_LETTERED', 'PENDING'), ('DEAD_LETTERED', 'CANCELLED')
  ) THEN
    RAISE EXCEPTION 'invalid job transition: % to %', OLD.status, NEW.status
      USING ERRCODE = 'check_violation';
  END IF;
  RETURN NEW;
END $$
"""


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=False),
        sa.Column("source_type", sa.String(length=16), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("latest_version", sa.Integer(), nullable=False),
        sa.Column("active_version", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "source_type IN ('upload', 'url', 'arxiv')", name="ck_documents_source_type"
        ),
        sa.CheckConstraint(
            "latest_version >= 1 AND (active_version IS NULL OR active_version <= latest_version)",
            name="ck_documents_versions",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id", "user_id", name="uq_documents_id_user"),
    )
    op.create_index(
        "ix_documents_user_created",
        "documents",
        ["user_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "uq_documents_user_fingerprint",
        "documents",
        ["user_id", "fingerprint"],
        unique=True,
        postgresql_where=sa.text("deleted_at IS NULL"),
    )
    op.create_table(
        "job_events",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("actor", sa.String(length=200), nullable=False),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=16), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=True),
        sa.Column("duration_ms", sa.BigInteger(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("detail", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_job_events_created", "job_events", ["created_at"], unique=False)
    op.create_index("ix_job_events_job", "job_events", ["job_id", "id"], unique=False)
    op.create_table(
        "outbox",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=True),
        sa.Column("phase", sa.String(length=16), nullable=True),
        sa.Column("correlation_id", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "available_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('ingest', 'clean_version', 'erase_document')",
            name="ck_outbox_kind",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_outbox_unpublished",
        "outbox",
        ["available_at"],
        unique=False,
        postgresql_where=sa.text("published_at IS NULL"),
    )
    op.create_index(
        "uq_outbox_pending_ingest",
        "outbox",
        ["job_id"],
        unique=True,
        postgresql_where=sa.text("published_at IS NULL AND kind = 'ingest'"),
    )
    op.create_table(
        "stored_files",
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("key"),
    )
    op.create_index(
        "ix_stored_files_orphans",
        "stored_files",
        ["created_at"],
        unique=False,
        postgresql_where=sa.text("job_id IS NULL"),
    )
    op.create_table(
        "upload_requests",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("key", sa.String(length=128), nullable=False),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id", "key"),
    )
    op.create_index(
        "ix_upload_requests_created", "upload_requests", ["created_at"], unique=False
    )
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("document_version", sa.Integer(), nullable=False),
        sa.Column("source_ref", sa.Text(), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("file_key", sa.Text(), nullable=True),
        sa.Column("size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("phase", sa.String(length=16), nullable=False),
        sa.Column("stage", sa.String(length=16), nullable=True),
        sa.Column("progress_done", sa.Integer(), nullable=True),
        sa.Column("progress_total", sa.Integer(), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("failed_stage", sa.String(length=16), nullable=True),
        sa.Column("stage_attempts", sa.Integer(), nullable=False),
        sa.Column("manual_retries", sa.Integer(), nullable=False),
        sa.Column("worker_id", sa.String(length=200), nullable=True),
        sa.Column("lease_token", sa.Uuid(), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("warnings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=True),
        sa.Column("correlation_id", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cleaned_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(status = 'PROCESSING') = (lease_token IS NOT NULL) AND (lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_jobs_lease",
        ),
        sa.CheckConstraint(
            "(status = 'RETRYING') = (next_retry_at IS NOT NULL)",
            name="ck_jobs_next_retry",
        ),
        sa.CheckConstraint("phase IN ('prepare', 'publish')", name="ck_jobs_phase"),
        sa.CheckConstraint(
            "stage IN ('DOWNLOADING', 'PARSING', 'CHUNKING', 'EMBEDDING', 'INDEXING', 'FINALIZING')",
            name="ck_jobs_stage",
        ),
        sa.CheckConstraint(
            "status IN ('PENDING', 'QUEUED', 'PROCESSING', 'RETRYING', 'COMPLETED', 'FAILED', 'CANCELLED', 'DEAD_LETTERED')",
            name="ck_jobs_status",
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "user_id"],
            ["documents.id", "documents.user_id"],
            name="fk_jobs_document_owner",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "document_version", name="uq_jobs_document_version"
        ),
    )
    op.create_index(
        "ix_jobs_completed", "ingestion_jobs", ["completed_at"], unique=False
    )
    op.create_index(
        "ix_jobs_status_lease",
        "ingestion_jobs",
        ["status", "lease_expires_at"],
        unique=False,
    )
    op.create_index(
        "ix_jobs_user_status", "ingestion_jobs", ["user_id", "status"], unique=False
    )
    op.execute(CHECK_TRANSITION)
    op.execute(
        "CREATE TRIGGER job_transition BEFORE UPDATE OF status ON ingestion_jobs "
        "FOR EACH ROW WHEN (OLD.status IS DISTINCT FROM NEW.status) "
        "EXECUTE FUNCTION check_job_transition()"
    )


def downgrade() -> None:
    op.drop_index("ix_jobs_user_status", table_name="ingestion_jobs")
    op.drop_index("ix_jobs_status_lease", table_name="ingestion_jobs")
    op.drop_index("ix_jobs_completed", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
    op.drop_index("ix_upload_requests_created", table_name="upload_requests")
    op.drop_table("upload_requests")
    op.drop_index(
        "ix_stored_files_orphans",
        table_name="stored_files",
        postgresql_where=sa.text("job_id IS NULL"),
    )
    op.drop_table("stored_files")
    op.drop_index(
        "uq_outbox_pending_ingest",
        table_name="outbox",
        postgresql_where=sa.text("published_at IS NULL AND kind = 'ingest'"),
    )
    op.drop_index(
        "ix_outbox_unpublished",
        table_name="outbox",
        postgresql_where=sa.text("published_at IS NULL"),
    )
    op.drop_table("outbox")
    op.drop_index("ix_job_events_job", table_name="job_events")
    op.drop_index("ix_job_events_created", table_name="job_events")
    op.drop_table("job_events")
    op.drop_index(
        "uq_documents_user_fingerprint",
        table_name="documents",
        postgresql_where=sa.text("deleted_at IS NULL"),
    )
    op.drop_index("ix_documents_user_created", table_name="documents")
    op.drop_table("documents")
    op.execute("DROP FUNCTION check_job_transition()")
