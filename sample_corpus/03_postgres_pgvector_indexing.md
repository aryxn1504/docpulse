# PostgreSQL & pgvector Indexing

## Storing Embeddings Alongside Relational Data
The pgvector extension adds a native vector column type to PostgreSQL so embeddings live directly beside relational metadata such as doc_id, filename, tenant_id, section headings, and timestamps. Keeping vectors and access-control filters in one transactional database eliminates synchronization drift between separate vector stores and primary application tables.

## IVFFlat vs HNSW Indexes
For approximate nearest-neighbor search, pgvector supports two primary index structures: IVFFlat and HNSW. IVFFlat partitions vectors into inverted lists using k-means clustering; it builds quickly and uses modest memory, though recall depends heavily on tuning the probes parameter after bulk inserts. HNSW (Hierarchical Navigable Small World) builds a multi-layer proximity graph delivering substantially higher recall-per-millisecond at query time in exchange for slower index construction and higher RAM usage.

## Distance Operators & Normalization
Cosine distance (<=>), L2 Euclidean distance (<->), and negative inner product (<#>) serve different embedding conventions. When embeddings are L2-normalized to unit length during ingestion, cosine similarity equals the dot product, enabling fast SIMD comparisons. Always match the index operator class (for example vector_cosine_ops) to the query operator, otherwise PostgreSQL falls back to a slow sequential scan.

## Hybrid Filtering & Migrations
Pre-filtering by tenant_id or document tags before scanning an HNSW graph can shrink the candidate pool and reduce effective recall unless iterative index scans are enabled in pgvector 0.8+. Schema changes and index creation should be tracked with repeatable migration files using CREATE INDEX CONCURRENTLY in production to avoid blocking write traffic.
