-- Migration 0006: Add fingerprint_model_id to revisions.
--
-- Revision rows previously stored only the combined pipeline fingerprint hash.
-- That hash folds the embedder model identity together with parser version,
-- chunker config, dimension, and schema version, so at query time the retriever
-- could only detect an embedding-mode mismatch through the dense dimension.
-- A same-dimension different-model mismatch (e.g. a cloud 384-dim model versus
-- a local 384-dim model) was therefore undetectable and would silently return
-- wrong nearest neighbours.
--
-- fingerprint_model_id stores the embedder's fingerprint model identity string
-- (mode plus model name, e.g. "cloud:text-embedding-3-small") verbatim on the
-- revision row.  HybridRetriever reads the live revision it already consults
-- and compares this value against the query embedder's fingerprint_model_id
-- exactly, catching every mismatch class without adding a query to the search
-- path.  Pre-0006 revision rows carry NULL here and degrade to the dimension-
-- only check with a logged warning.

ALTER TABLE revisions ADD COLUMN fingerprint_model_id TEXT NULL;
