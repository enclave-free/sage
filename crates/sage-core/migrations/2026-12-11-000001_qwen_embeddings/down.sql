-- Only use before reopening writes, or re-embed newer rows with the old model.
DO $$
DECLARE
    target text;
BEGIN
    FOREACH target IN ARRAY ARRAY['messages', 'passages', 'summaries'] LOOP
        EXECUTE format('ALTER TABLE %I DROP COLUMN embedding', target);
        EXECUTE format('ALTER TABLE %I RENAME COLUMN embedding_nomic TO embedding', target);
        EXECUTE format('ALTER INDEX %I RENAME TO %I',
                       'idx_' || target || '_embedding_nomic', 'idx_' || target || '_embedding');
    END LOOP;
END $$;
