-- The two models have incompatible vector spaces. Keep the original vectors
-- for rollback. Populate the new columns from source text with the backfill.
DO $$
DECLARE
    target text;
BEGIN
    FOREACH target IN ARRAY ARRAY['messages', 'passages', 'summaries'] LOOP
        EXECUTE format('ALTER TABLE %I RENAME COLUMN embedding TO embedding_nomic', target);
        EXECUTE format('ALTER INDEX %I RENAME TO %I',
                       'idx_' || target || '_embedding', 'idx_' || target || '_embedding_nomic');
        EXECUTE format('ALTER TABLE %I ADD COLUMN embedding vector(1024)', target);
        -- HNSW can index a new or sparse table without a training set.
        EXECUTE format('CREATE INDEX %I ON %I USING hnsw (embedding vector_cosine_ops)',
                       'idx_' || target || '_embedding', target);
    END LOOP;
END $$;
