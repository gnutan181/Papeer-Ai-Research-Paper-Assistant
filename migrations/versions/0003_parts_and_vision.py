"""what each page still waits for, and the vision phase

Revision ID: 0003_parts_and_vision
Revises: 0002_ocr_phase
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_parts_and_vision"
down_revision = "0002_ocr_phase"
branch_labels = None
depends_on = None

STAGES = "'DOWNLOADING', 'PARSING', 'CHUNKING', 'EMBEDDING', 'INDEXING', 'FINALIZING'"


def upgrade() -> None:
    op.add_column("ingestion_jobs", sa.Column("parts", postgresql.JSONB(), nullable=True))
    op.drop_constraint("ck_jobs_phase", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_phase", "ingestion_jobs", "phase IN ('prepare', 'vision', 'ocr', 'publish')"
    )
    op.drop_constraint("ck_jobs_stage", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_stage", "ingestion_jobs", f"stage IN ({STAGES}, 'DESCRIBING')"
    )


def downgrade() -> None:
    # A job describing figures starts again from prepare.
    op.execute("UPDATE ingestion_jobs SET phase = 'prepare' WHERE phase = 'vision'")
    op.execute("UPDATE outbox SET phase = 'prepare' WHERE phase = 'vision'")
    op.execute("UPDATE ingestion_jobs SET stage = 'PARSING' WHERE stage = 'DESCRIBING'")
    op.drop_constraint("ck_jobs_stage", "ingestion_jobs", type_="check")
    op.create_check_constraint("ck_jobs_stage", "ingestion_jobs", f"stage IN ({STAGES})")
    op.drop_constraint("ck_jobs_phase", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_phase", "ingestion_jobs", "phase IN ('prepare', 'ocr', 'publish')"
    )
    op.drop_column("ingestion_jobs", "parts")
