"""the ocr phase: image pages are read on their own queue

Revision ID: 0002_ocr_phase
Revises: 0001_jobs
"""

from alembic import op

revision = "0002_ocr_phase"
down_revision = "0001_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_jobs_phase", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_phase", "ingestion_jobs", "phase IN ('prepare', 'ocr', 'publish')"
    )


def downgrade() -> None:
    # A job in the ocr phase starts again from prepare, which reads its pages.
    op.execute("UPDATE ingestion_jobs SET phase = 'prepare' WHERE phase = 'ocr'")
    op.execute("UPDATE outbox SET phase = 'prepare' WHERE phase = 'ocr'")
    op.drop_constraint("ck_jobs_phase", "ingestion_jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_phase", "ingestion_jobs", "phase IN ('prepare', 'publish')"
    )
