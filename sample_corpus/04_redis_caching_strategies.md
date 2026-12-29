# Redis Caching & Rate-Limiting Patterns

## Cache-Aside Pattern
In high-read API services, the cache-aside pattern checks Redis before querying the primary database. On a cache hit, the serialized JSON payload returns immediately; on a cache miss, the service fetches from SQL, computes any expensive aggregation or scoring, writes the result back to Redis with an explicit TTL (such as 24 hours for GitHub profile snapshots), and returns the response. Always pair TTLs with targeted invalidation on writes.

## Mitigating Stampedes & Stale Reads
When a popular key expires under heavy load, dozens of concurrent requests can miss simultaneously and hammer the upstream database—a thundering herd or cache stampede. Mitigations include randomized TTL jitter, single-flight mutex locks, or stale-while-revalidate background refreshes where expired values are served briefly while one worker refreshes data asynchronously.

## Sliding-Window Rate Limiting
Redis sorted sets (ZSET) and atomic Lua scripts allow distributed API rate limiting across multiple Node.js or Python replicas. Each request records its millisecond timestamp, prunes timestamps older than the window, and rejects callers exceeding the threshold with HTTP 429 Too Many Requests and a Retry-After header.

## Memory Eviction Policies
Production Redis caches should set maxmemory alongside an explicit eviction policy such as allkeys-lru or volatile-lfu so temporary cache growth cannot trigger out-of-memory crashes. Persistent job queues or session stores should stay isolated from evictable cache databases to prevent accidental data loss.
