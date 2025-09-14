# Web Archive Proxy System - Software Specification Document

## 1. Executive Summary

### 1.1 Purpose
Build a high-performance HTTP proxy system that intercepts web requests from a GenAI system, archives all retrieved content to AWS S3 for permanent storage, and serves cached content when available. This ensures content availability even if original sources disappear and provides training data for future ML models.

### 1.2 Technology Stack
- **Core Proxy**: MITMProxy (Python)
- **Storage**: AWS S3 (primary), Redis (index/cache), PostgreSQL (metadata)
- **Runtime**: Docker containers
- **API Framework**: FastAPI (for management API)

### 1.3 Key Requirements
- Archive all web content retrieved by LLM to S3
- Serve previously archived content without hitting origin
- Handle 10,000+ requests/second
- Scale to 10M+ archived documents
- Maintain content availability indefinitely
- Zero data loss

## 2. System Architecture

### 2.1 Component Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   GenAI System  │────▶│  MITMProxy       │────▶│   Internet      │
│  (LLM Clients)  │     │  + S3 Addon      │     │  (Web Sources)  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                               │
                    ┌──────────┴──────────┐
                    ▼                      ▼
            ┌──────────────┐      ┌──────────────┐
            │    Redis     │      │   AWS S3     │
            │  (Index/L1)  │      │  (Storage)   │
            └──────────────┘      └──────────────┘
                    │
                    ▼
            ┌──────────────┐      ┌──────────────┐
            │  PostgreSQL  │      │  Management  │
            │  (Metadata)  │◀─────│     API      │
            └──────────────┘      └──────────────┘
```

### 2.2 Data Flow

1. **Request Path**:
   - LLM makes HTTP request through proxy
   - Proxy checks Redis for cached URL
   - If cached: retrieve from S3 and return
   - If not: forward to origin server

2. **Response Path**:
   - Receive response from origin
   - Store content in S3
   - Update Redis index
   - Queue metadata for PostgreSQL
   - Return response to LLM

### 2.3 Storage Structure

**S3 Layout**:
```
bucket/
├── content/
│   ├── 2025/01/15/{content_hash}/
│   │   ├── response.bin      # Raw response body
│   │   ├── response.gz       # Compressed version (if text)
│   │   └── metadata.json     # Headers, status, etc.
├── index/
│   └── daily/{date}/manifest.json  # Daily index files
```

**Redis Schema**:
```
url:hash:{sha256}              → s3_key (STRING)
url:recent:{timestamp}         → url_hash (ZSET)
content:hash:{sha256}          → s3_key (STRING)
stats:hourly:{hour}            → counters (HASH)
cache:hot:{url_hash}           → response_body (STRING, TTL=3600)
```

**PostgreSQL Schema**:
```sql
-- Main archive table
CREATE TABLE archives (
    id BIGSERIAL PRIMARY KEY,
    url TEXT NOT NULL,
    url_hash VARCHAR(64) NOT NULL UNIQUE,
    content_hash VARCHAR(64) NOT NULL,
    s3_key TEXT NOT NULL,
    s3_bucket VARCHAR(255) NOT NULL,
    
    -- HTTP metadata
    method VARCHAR(10) DEFAULT 'GET',
    status_code INTEGER,
    content_type VARCHAR(255),
    content_length BIGINT,
    content_encoding VARCHAR(50),
    
    -- Timestamps
    requested_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    archived_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_accessed_at TIMESTAMP WITH TIME ZONE,
    access_count INTEGER DEFAULT 0,
    
    -- Headers and metadata
    request_headers JSONB,
    response_headers JSONB,
    metadata JSONB,
    
    -- Indexing
    INDEX idx_url_hash (url_hash),
    INDEX idx_content_hash (content_hash),
    INDEX idx_requested_at (requested_at DESC),
    INDEX idx_content_type (content_type),
    INDEX idx_metadata_gin ON metadata USING gin(metadata)
);

-- URL redirect chains
CREATE TABLE redirects (
    id BIGSERIAL PRIMARY KEY,
    archive_id BIGINT REFERENCES archives(id),
    redirect_chain JSONB,
    final_url TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Access logs for analytics
CREATE TABLE access_logs (
    id BIGSERIAL PRIMARY KEY,
    archive_id BIGINT REFERENCES archives(id),
    accessed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    client_ip INET,
    user_agent TEXT,
    INDEX idx_accessed_at (accessed_at DESC)
);
```

## 3. Implementation Specifications

### 3.1 Core MITMProxy Addon

**File**: `addons/s3_archive_addon.py`

```python
"""
S3 Archive Addon for MITMProxy
Archives all HTTP responses to S3 and serves from cache when available.
"""

import asyncio
import gzip
import hashlib
import json
import os
import time
from datetime import datetime
from typing import Optional, Dict, Any
from urllib.parse import urlparse

import boto3
import redis
from mitmproxy import http, ctx
from mitmproxy.script import concurrent
from botocore.exceptions import ClientError

class S3ArchiveAddon:
    """
    MITMProxy addon that archives all responses to S3.
    
    Features:
    - Automatic S3 archival of all responses
    - Redis-based URL index for fast lookups
    - Content deduplication via SHA-256 hashing
    - Gzip compression for text content
    - Configurable domain filtering
    - Async S3 operations for performance
    """
    
    def __init__(self):
        # Configuration
        self.config = {
            'bucket': os.environ.get('S3_BUCKET', 'web-archive-prod'),
            'redis_host': os.environ.get('REDIS_HOST', 'localhost'),
            'redis_port': int(os.environ.get('REDIS_PORT', 6379)),
            'redis_db': int(os.environ.get('REDIS_DB', 0)),
            'redis_ttl': int(os.environ.get('REDIS_TTL', 86400 * 30)),
            'compress_text': os.environ.get('COMPRESS_TEXT', 'true').lower() == 'true',
            'min_compress_size': int(os.environ.get('MIN_COMPRESS_SIZE', 1024)),
            'allowed_domains': os.environ.get('ALLOWED_DOMAINS', '').split(','),
            'blocked_domains': os.environ.get('BLOCKED_DOMAINS', '').split(','),
            'cache_hot_threshold': int(os.environ.get('CACHE_HOT_THRESHOLD', 5)),
            'hot_cache_ttl': int(os.environ.get('HOT_CACHE_TTL', 3600)),
            'max_content_size': int(os.environ.get('MAX_CONTENT_SIZE', 100 * 1024 * 1024)),  # 100MB
        }
        
        # Initialize connections
        self.s3 = boto3.client('s3')
        self.redis = redis.Redis(
            host=self.config['redis_host'],
            port=self.config['redis_port'],
            db=self.config['redis_db'],
            decode_responses=True,
            connection_pool=redis.ConnectionPool(max_connections=50)
        )
        
        # Stats
        self.stats = {
            'requests': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'archived': 0,
            'errors': 0
        }
        
        # Async queue for batch operations
        self.archive_queue = asyncio.Queue()
        
        ctx.log.info(f"S3 Archive Addon initialized - Bucket: {self.config['bucket']}")
    
    def load(self, loader):
        """Configure addon options"""
        loader.add_option(
            name="archive_mode",
            typespec=str,
            default="all",
            help="Archive mode: all, allowed_only, or none"
        )
    
    def request(self, flow: http.HTTPFlow) -> None:
        """
        Handle incoming request - check cache before forwarding.
        
        Process:
        1. Generate URL hash
        2. Check Redis for existing archive
        3. If found, retrieve from S3
        4. If not found, let request proceed to origin
        """
        self.stats['requests'] += 1
        
        # Check if we should process this domain
        if not self._should_process_domain(flow.request.pretty_host):
            flow.metadata['skip_archive'] = True
            return
        
        url = flow.request.pretty_url
        url_hash = self._hash_url(url)
        
        # Check Redis for cached version
        s3_key = self.redis.get(f"url:hash:{url_hash}")
        
        if s3_key:
            # Try to serve from cache
            if self._serve_from_cache(flow, s3_key, url_hash):
                self.stats['cache_hits'] += 1
                flow.metadata['from_cache'] = True
                
                # Update access stats
                self.redis.hincrby(f"stats:url:{url_hash}", "access_count", 1)
                self.redis.hset(f"stats:url:{url_hash}", "last_accessed", datetime.utcnow().isoformat())
                
                ctx.log.info(f"✓ Cache hit: {url[:100]}")
            else:
                self.stats['cache_misses'] += 1
                ctx.log.warn(f"✗ Cache miss (S3 error): {url[:100]}")
    
    @concurrent  # Run in thread pool to not block proxy
    def response(self, flow: http.HTTPFlow) -> None:
        """
        Handle response - archive to S3 if not from cache.
        
        Process:
        1. Skip if from cache or should skip
        2. Check content size limits
        3. Calculate content hash
        4. Compress if applicable
        5. Store to S3
        6. Update indices
        """
        # Skip if we served from cache or domain is filtered
        if flow.metadata.get('from_cache') or flow.metadata.get('skip_archive'):
            return
        
        # Check content size
        if len(flow.response.content) > self.config['max_content_size']:
            ctx.log.warn(f"Content too large to archive: {len(flow.response.content)} bytes")
            return
        
        url = flow.request.pretty_url
        url_hash = self._hash_url(url)
        content_hash = hashlib.sha256(flow.response.content).hexdigest()
        
        # Archive to S3
        try:
            s3_key = self._archive_to_s3(flow, url_hash, content_hash)
            
            # Update Redis indices
            self._update_indices(url, url_hash, content_hash, s3_key, flow)
            
            self.stats['archived'] += 1
            ctx.log.info(f"✓ Archived: {url[:100]} → {s3_key}")
            
        except Exception as e:
            self.stats['errors'] += 1
            ctx.log.error(f"✗ Archive failed: {str(e)[:200]}")
    
    def _should_process_domain(self, host: str) -> bool:
        """Check if domain should be processed based on allow/block lists"""
        # Check blocked domains first
        if self.config['blocked_domains'] and any(d in host for d in self.config['blocked_domains'] if d):
            return False
        
        # Check allowed domains (if list is not empty)
        if self.config['allowed_domains'] and self.config['allowed_domains'][0]:
            return any(d in host for d in self.config['allowed_domains'] if d)
        
        return True
    
    def _hash_url(self, url: str) -> str:
        """Generate consistent hash for URL"""
        # Normalize URL before hashing
        normalized = url.lower().strip('/')
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]
    
    def _serve_from_cache(self, flow: http.HTTPFlow, s3_key: str, url_hash: str) -> bool:
        """
        Retrieve and serve content from S3 cache.
        
        Returns True if successful, False otherwise.
        """
        try:
            # Check hot cache first
            hot_content = self.redis.get(f"cache:hot:{url_hash}")
            if hot_content:
                # Serve from hot cache
                content = gzip.decompress(hot_content.encode('latin-1'))
                metadata = json.loads(self.redis.get(f"cache:meta:{url_hash}"))
            else:
                # Retrieve from S3
                response = self.s3.get_object(
                    Bucket=self.config['bucket'],
                    Key=s3_key
                )
                content = response['Body'].read()
                
                # Get metadata
                meta_response = self.s3.get_object(
                    Bucket=self.config['bucket'],
                    Key=s3_key.replace('.bin', '_meta.json').replace('.gz', '_meta.json')
                )
                metadata = json.loads(meta_response['Body'].read())
                
                # Decompress if needed
                if s3_key.endswith('.gz'):
                    content = gzip.decompress(content)
                
                # Add to hot cache if frequently accessed
                access_count = int(self.redis.hget(f"stats:url:{url_hash}", "access_count") or 0)
                if access_count >= self.config['cache_hot_threshold']:
                    self._add_to_hot_cache(url_hash, content, metadata)
            
            # Reconstruct response
            flow.response = http.Response.make(
                status_code=metadata.get('status_code', 200),
                content=content,
                headers=metadata.get('response_headers', {})
            )
            
            # Add cache headers
            flow.response.headers['X-Cache'] = 'HIT'
            flow.response.headers['X-Cache-Key'] = s3_key
            
            return True
            
        except Exception as e:
            ctx.log.error(f"Failed to retrieve from cache: {e}")
            return False
    
    def _archive_to_s3(self, flow: http.HTTPFlow, url_hash: str, content_hash: str) -> str:
        """
        Archive response to S3 with deduplication.
        
        Returns the S3 key where content was stored.
        """
        # Check for duplicate content
        existing_key = self.redis.get(f"content:hash:{content_hash}")
        if existing_key:
            # Content already exists, just link URL to it
            return existing_key
        
        # Prepare S3 key with date partitioning
        date = datetime.utcnow()
        date_path = date.strftime('%Y/%m/%d')
        
        # Determine if we should compress
        content = flow.response.content
        content_type = flow.response.headers.get('content-type', '')
        should_compress = (
            self.config['compress_text'] and 
            len(content) > self.config['min_compress_size'] and
            any(t in content_type.lower() for t in ['text', 'json', 'xml', 'javascript', 'css'])
        )
        
        if should_compress:
            content = gzip.compress(content, compresslevel=6)
            s3_key = f"content/{date_path}/{content_hash}.gz"
        else:
            s3_key = f"content/{date_path}/{content_hash}.bin"
        
        # Upload content to S3
        self.s3.put_object(
            Bucket=self.config['bucket'],
            Key=s3_key,
            Body=content,
            Metadata={
                'url': flow.request.pretty_url[:2048],  # S3 metadata has size limits
                'url_hash': url_hash,
                'content_hash': content_hash,
                'content_type': content_type,
                'archived_at': date.isoformat(),
                'compressed': str(should_compress)
            },
            ContentType=content_type or 'application/octet-stream',
            StorageClass='INTELLIGENT_TIERING'
        )
        
        # Store metadata separately
        metadata = {
            'url': flow.request.pretty_url,
            'method': flow.request.method,
            'status_code': flow.response.status_code,
            'content_type': content_type,
            'content_length': len(flow.response.content),
            'compressed': should_compress,
            'request_headers': dict(flow.request.headers),
            'response_headers': dict(flow.response.headers),
            'timestamp': date.isoformat(),
            'content_hash': content_hash,
            'url_hash': url_hash
        }
        
        meta_key = s3_key.replace('.bin', '_meta.json').replace('.gz', '_meta.json')
        self.s3.put_object(
            Bucket=self.config['bucket'],
            Key=meta_key,
            Body=json.dumps(metadata, indent=2),
            ContentType='application/json'
        )
        
        return s3_key
    
    def _update_indices(self, url: str, url_hash: str, content_hash: str, s3_key: str, flow: http.HTTPFlow):
        """Update all indices after successful archive"""
        pipe = self.redis.pipeline()
        
        # URL to S3 mapping
        pipe.set(f"url:hash:{url_hash}", s3_key, ex=self.config['redis_ttl'])
        
        # Content hash to S3 mapping (for deduplication)
        pipe.set(f"content:hash:{content_hash}", s3_key)
        
        # Recent URLs (sorted set by timestamp)
        pipe.zadd("url:recent", {url_hash: time.time()})
        pipe.zremrangebyrank("url:recent", 0, -1000)  # Keep only last 1000
        
        # Stats
        pipe.hset(f"stats:url:{url_hash}", mapping={
            "url": url,
            "s3_key": s3_key,
            "content_type": flow.response.headers.get('content-type', ''),
            "content_length": len(flow.response.content),
            "status_code": flow.response.status_code,
            "archived_at": datetime.utcnow().isoformat(),
            "access_count": 0
        })
        
        # Hourly stats for monitoring
        hour_key = f"stats:hourly:{datetime.utcnow().strftime('%Y%m%d%H')}"
        pipe.hincrby(hour_key, "archived", 1)
        pipe.expire(hour_key, 86400 * 7)  # Keep for 7 days
        
        pipe.execute()
    
    def _add_to_hot_cache(self, url_hash: str, content: bytes, metadata: dict):
        """Add frequently accessed content to hot cache"""
        try:
            # Store compressed in Redis
            compressed = gzip.compress(content, compresslevel=1)
            
            # Only cache if size is reasonable
            if len(compressed) < 1024 * 1024:  # 1MB limit for hot cache
                self.redis.setex(
                    f"cache:hot:{url_hash}",
                    self.config['hot_cache_ttl'],
                    compressed.decode('latin-1')
                )
                self.redis.setex(
                    f"cache:meta:{url_hash}",
                    self.config['hot_cache_ttl'],
                    json.dumps(metadata)
                )
                ctx.log.debug(f"Added to hot cache: {url_hash}")
        except Exception as e:
            ctx.log.debug(f"Failed to add to hot cache: {e}")
    
    def done(self):
        """Cleanup when addon is unloaded"""
        ctx.log.info(f"S3 Archive Addon stats: {self.stats}")

# Instantiate addon
addons = [S3ArchiveAddon()]
```

### 3.2 Management API

**File**: `api/management_api.py`

```python
"""
Management API for Web Archive Proxy
Provides REST endpoints for administration and monitoring.
"""

from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
import asyncio

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, HttpUrl
import boto3
import redis
import asyncpg
from prometheus_client import Counter, Histogram, generate_latest

# Metrics
request_counter = Counter('archive_requests_total', 'Total archive requests')
cache_hit_counter = Counter('cache_hits_total', 'Total cache hits')
archive_size_histogram = Histogram('archive_size_bytes', 'Size of archived content')

app = FastAPI(title="Web Archive Proxy API", version="1.0.0")

# Connections
redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
s3_client = boto3.client('s3')
bucket_name = 'web-archive-prod'

# Pydantic models
class ArchiveRequest(BaseModel):
    url: HttpUrl
    force_refresh: bool = False

class BulkArchiveRequest(BaseModel):
    urls: List[HttpUrl]
    force_refresh: bool = False

class ArchiveResponse(BaseModel):
    url: str
    s3_key: str
    cached: bool
    content_hash: str
    archived_at: datetime

class StatsResponse(BaseModel):
    total_archives: int
    cache_hits: int
    cache_misses: int
    storage_used_gb: float
    recent_archives: List[Dict[str, Any]]

# Endpoints

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        redis_client.ping()
        return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return StreamingResponse(generate_latest(), media_type="text/plain")

@app.get("/archive/check/{url_hash}")
async def check_archive(url_hash: str):
    """Check if URL is archived"""
    s3_key = redis_client.get(f"url:hash:{url_hash}")
    if s3_key:
        stats = redis_client.hgetall(f"stats:url:{url_hash}")
        return {
            "archived": True,
            "s3_key": s3_key,
            "stats": stats
        }
    return {"archived": False}

@app.post("/archive", response_model=ArchiveResponse)
async def archive_url(request: ArchiveRequest, background_tasks: BackgroundTasks):
    """Manually archive a URL"""
    # This would trigger MITMProxy to fetch and archive
    # Implementation depends on how you want to integrate
    pass

@app.post("/archive/bulk")
async def bulk_archive(request: BulkArchiveRequest):
    """Archive multiple URLs"""
    results = []
    for url in request.urls:
        # Queue for processing
        results.append({"url": str(url), "queued": True})
    return {"queued": len(results), "results": results}

@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get system statistics"""
    # Get recent archives
    recent = []
    for url_hash in redis_client.zrevrange("url:recent", 0, 9):
        stats = redis_client.hgetall(f"stats:url:{url_hash}")
        if stats:
            recent.append(stats)
    
    # Calculate storage
    # This is a simplified version - in production, track this more efficiently
    storage_gb = 0  # Would calculate from S3
    
    return StatsResponse(
        total_archives=redis_client.dbsize(),
        cache_hits=int(redis_client.get("stats:cache_hits") or 0),
        cache_misses=int(redis_client.get("stats:cache_misses") or 0),
        storage_used_gb=storage_gb,
        recent_archives=recent
    )

@app.delete("/archive/{url_hash}")
async def delete_archive(url_hash: str):
    """Delete an archived URL"""
    s3_key = redis_client.get(f"url:hash:{url_hash}")
    if not s3_key:
        raise HTTPException(status_code=404, detail="Archive not found")
    
    # Delete from S3
    s3_client.delete_object(Bucket=bucket_name, Key=s3_key)
    
    # Delete from Redis
    redis_client.delete(f"url:hash:{url_hash}")
    redis_client.delete(f"stats:url:{url_hash}")
    
    return {"deleted": True, "s3_key": s3_key}

@app.get("/search")
async def search_archives(
    domain: Optional[str] = None,
    content_type: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = Query(default=100, le=1000)
):
    """Search archived URLs"""
    # This would query PostgreSQL in production
    # Simplified version using Redis
    results = []
    
    # Get all URL hashes (in production, use PostgreSQL with proper indexing)
    for key in redis_client.scan_iter("stats:url:*", count=100):
        if len(results) >= limit:
            break
        
        stats = redis_client.hgetall(key)
        
        # Apply filters
        if domain and domain not in stats.get('url', ''):
            continue
        if content_type and content_type not in stats.get('content_type', ''):
            continue
        
        results.append(stats)
    
    return {"count": len(results), "results": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### 3.3 Docker Configuration

**File**: `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY addons/ ./addons/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY config/ ./config/

# Create non-root user
RUN useradd -m -u 1000 proxyuser && chown -R proxyuser:proxyuser /app
USER proxyuser

# Default to running the proxy
CMD ["mitmdump", "-s", "addons/s3_archive_addon.py", "--listen-port", "8080", "--set", "confdir=/app/config"]
```

**File**: `docker-compose.yml`

```yaml
version: '3.8'

services:
  mitmproxy:
    build: .
    container_name: archive-proxy
    ports:
      - "8080:8080"  # Proxy port
      - "8081:8081"  # MITMWeb UI (optional)
    environment:
      - S3_BUCKET=${S3_BUCKET:-web-archive-prod}
      - AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
      - AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
      - AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}
      - REDIS_HOST=redis
      - REDIS_PORT=6379
      - POSTGRES_HOST=postgres
      - ALLOWED_DOMAINS=${ALLOWED_DOMAINS:-}
      - BLOCKED_DOMAINS=${BLOCKED_DOMAINS:-}
      - COMPRESS_TEXT=true
      - MAX_CONTENT_SIZE=104857600  # 100MB
    volumes:
      - ./config:/app/config
      - ./logs:/app/logs
    depends_on:
      - redis
      - postgres
    restart: unless-stopped
    networks:
      - archive-network

  redis:
    image: redis:7-alpine
    container_name: archive-redis
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data
    command: redis-server --appendonly yes --maxmemory 10gb --maxmemory-policy allkeys-lru
    restart: unless-stopped
    networks:
      - archive-network

  postgres:
    image: postgres:15-alpine
    container_name: archive-postgres
    environment:
      - POSTGRES_DB=web_archive
      - POSTGRES_USER=archive_user
      - POSTGRES_PASSWORD=${POSTGRES_PASSWORD:-secure_password}
    ports:
      - "5432:5432"
    volumes:
      - postgres-data:/var/lib/postgresql/data
      - ./sql/init.sql:/docker-entrypoint-initdb.d/init.sql
    restart: unless-stopped
    networks:
      - archive-network

  api:
    build: .
    container_name: archive-api
    command: python -m uvicorn api.management_api:app --host 0.0.0.0 --port 8000
    ports:
      - "8000:8000"
    environment:
      - S3_BUCKET=${S3_BUCKET:-web-archive-prod}
      - AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
      - AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
      - REDIS_HOST=redis
      - POSTGRES_HOST=postgres
    depends_on:
      - redis
      - postgres
    restart: unless-stopped
    networks:
      - archive-network

volumes:
  redis-data:
  postgres-data:

networks:
  archive-network:
    driver: bridge
```

### 3.4 Configuration Files

**File**: `requirements.txt`

```txt
# Core proxy
mitmproxy==10.1.5

# Storage
boto3==1.29.7
redis==5.0.1
asyncpg==0.29.0
psycopg2-binary==2.9.9

# API
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0

# Monitoring
prometheus-client==0.19.0

# Utilities
python-dateutil==2.8.2
tenacity==8.2.3
structlog==23.2.0

# Performance
aioboto3==12.0.0
aioredis==2.0.1
```

**File**: `.env.example`

```bash
# AWS Configuration
S3_BUCKET=web-archive-prod
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=us-east-1

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_TTL=2592000  # 30 days

# PostgreSQL Configuration
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=web_archive
POSTGRES_USER=archive_user
POSTGRES_PASSWORD=secure_password

# Proxy Configuration
ALLOWED_DOMAINS=  # Comma-separated list, empty = all
BLOCKED_DOMAINS=  # Comma-separated list
COMPRESS_TEXT=true
MIN_COMPRESS_SIZE=1024
MAX_CONTENT_SIZE=104857600  # 100MB
CACHE_HOT_THRESHOLD=5
HOT_CACHE_TTL=3600

# API Configuration
API_KEY=your_secure_api_key
ENABLE_METRICS=true
```

### 3.5 Database Initialization

**File**: `sql/init.sql`

```sql
-- Create database and tables for web archive

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";  -- For text search

-- Main archives table
CREATE TABLE IF NOT EXISTS archives (
    id BIGSERIAL PRIMARY KEY,
    url TEXT NOT NULL,
    url_hash VARCHAR(64) NOT NULL UNIQUE,
    content_hash VARCHAR(64) NOT NULL,
    s3_key TEXT NOT NULL,
    s3_bucket VARCHAR(255) NOT NULL DEFAULT 'web-archive-prod',
    
    -- HTTP metadata
    method VARCHAR(10) DEFAULT 'GET',
    status_code INTEGER,
    content_type VARCHAR(255),
    content_length BIGINT,
    content_encoding VARCHAR(50),
    
    -- Timestamps
    requested_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    archived_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    last_accessed_at TIMESTAMP WITH TIME ZONE,
    access_count INTEGER DEFAULT 0,
    
    -- Headers and metadata
    request_headers JSONB,
    response_headers JSONB,
    metadata JSONB
);

-- Indexes for performance
CREATE INDEX idx_archives_url_hash ON archives(url_hash);
CREATE INDEX idx_archives_content_hash ON archives(content_hash);
CREATE INDEX idx_archives_requested_at ON archives(requested_at DESC);
CREATE INDEX idx_archives_content_type ON archives(content_type);
CREATE INDEX idx_archives_url_trgm ON archives USING gin(url gin_trgm_ops);
CREATE INDEX idx_archives_metadata ON archives USING gin(metadata);

-- Redirect chains table
CREATE TABLE IF NOT EXISTS redirects (
    id BIGSERIAL PRIMARY KEY,
    archive_id BIGINT REFERENCES archives(id) ON DELETE CASCADE,
    redirect_chain JSONB,
    final_url TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Access logs for analytics
CREATE TABLE IF NOT EXISTS access_logs (
    id BIGSERIAL PRIMARY KEY,
    archive_id BIGINT REFERENCES archives(id) ON DELETE CASCADE,
    accessed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    client_ip INET,
    user_agent TEXT,
    response_time_ms INTEGER
);

CREATE INDEX idx_access_logs_accessed_at ON access_logs(accessed_at DESC);
CREATE INDEX idx_access_logs_archive_id ON access_logs(archive_id);

-- Create materialized view for stats
CREATE MATERIALIZED VIEW archive_stats AS
SELECT 
    DATE_TRUNC('hour', archived_at) as hour,
    COUNT(*) as archives_count,
    SUM(content_length) as total_bytes,
    COUNT(DISTINCT url_hash) as unique_urls,
    AVG(content_length) as avg_size
FROM archives
GROUP BY DATE_TRUNC('hour', archived_at);

CREATE INDEX idx_archive_stats_hour ON archive_stats(hour DESC);

-- Function to update last accessed timestamp
CREATE OR REPLACE FUNCTION update_last_accessed()
RETURNS TRIGGER AS $$
BEGIN
    UPDATE archives 
    SET last_accessed_at = NOW(), 
        access_count = access_count + 1
    WHERE id = NEW.archive_id;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger for access tracking
CREATE TRIGGER trigger_update_last_accessed
AFTER INSERT ON access_logs
FOR EACH ROW
EXECUTE FUNCTION update_last_accessed();

-- Grants (adjust as needed)
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO archive_user;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO archive_user;
```

## 4. Deployment Instructions

### 4.1 Local Development Setup

```bash
# 1. Clone repository
git clone <repository-url>
cd web-archive-proxy

# 2. Copy environment file
cp .env.example .env
# Edit .env with your AWS credentials and configuration

# 3. Start services with Docker Compose
docker-compose up -d

# 4. Verify services are running
docker-compose ps
curl http://localhost:8000/health  # API health check

# 5. Test the proxy
curl -x http://localhost:8080 http://example.com
```

### 4.2 Production Deployment

#### AWS Infrastructure Setup

```bash
# 1. Create S3 bucket
aws s3 mb s3://web-archive-prod

# 2. Set bucket lifecycle policy
aws s3api put-bucket-lifecycle-configuration \
    --bucket web-archive-prod \
    --lifecycle-configuration file://s3-lifecycle.json

# 3. Create RDS PostgreSQL instance
aws rds create-db-instance \
    --db-instance-identifier web-archive-db \
    --db-instance-class db.t3.medium \
    --engine postgres \
    --allocated-storage 100 \
    --master-username archive_user \
    --master-user-password <secure-password>

# 4. Create ElastiCache Redis cluster
aws elasticache create-cache-cluster \
    --cache-cluster-id web-archive-cache \
    --cache-node-type cache.t3.medium \
    --engine redis \
    --num-cache-nodes 1
```

#### Kubernetes Deployment

**File**: `k8s/deployment.yaml`

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: archive-proxy
spec:
  replicas: 3
  selector:
    matchLabels:
      app: archive-proxy
  template:
    metadata:
      labels:
        app: archive-proxy
    spec:
      containers:
      - name: mitmproxy
        image: your-registry/archive-proxy:latest
        ports:
        - containerPort: 8080
        env:
        - name: S3_BUCKET
          valueFrom:
            configMapKeyRef:
              name: archive-config
              key: s3_bucket
        - name: REDIS_HOST
          valueFrom:
            configMapKeyRef:
              name: archive-config
              key: redis_host
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
---
apiVersion: v1
kind: Service
metadata:
  name: archive-proxy-service
spec:
  selector:
    app: archive-proxy
  ports:
  - port: 8080
    targetPort: 8080
  type: LoadBalancer
```

## 5. Testing Procedures

### 5.1 Unit Tests

**File**: `tests/test_s3_archive.py`

```python
import pytest
from unittest.mock import Mock, patch
import hashlib
from addons.s3_archive_addon import S3ArchiveAddon

def test_url_hashing():
    """Test URL hashing is consistent"""
    addon = S3ArchiveAddon()
    
    # Should produce same hash for same URL
    url = "https://example.com/page"
    hash1 = addon._hash_url(url)
    hash2 = addon._hash_url(url)
    assert hash1 == hash2
    
    # Should normalize URLs
    assert addon._hash_url("https://example.com") == addon._hash_url("https://example.com/")

def test_domain_filtering():
    """Test domain allow/block list logic"""
    addon = S3ArchiveAddon()
    addon.config['allowed_domains'] = ['example.com', 'test.com']
    addon.config['blocked_domains'] = ['blocked.com']
    
    assert addon._should_process_domain('example.com') == True
    assert addon._should_process_domain('blocked.com') == False
    assert addon._should_process_domain('other.com') == False

@patch('boto3.client')
@patch('redis.Redis')
def test_archive_to_s3(mock_redis, mock_s3):
    """Test S3 archival process"""
    addon = S3ArchiveAddon()
    
    # Create mock flow
    flow = Mock()
    flow.request.pretty_url = "https://example.com/test"
    flow.response.content = b"Test content"
    flow.response.headers = {"content-type": "text/html"}
    flow.response.status_code = 200
    
    # Test archival
    url_hash = addon._hash_url(flow.request.pretty_url)
    content_hash = hashlib.sha256(flow.response.content).hexdigest()
    
    s3_key = addon._archive_to_s3(flow, url_hash, content_hash)
    
    assert s3_key is not None
    assert '.gz' in s3_key  # Should compress text content
    addon.s3.put_object.assert_called()
```

### 5.2 Integration Tests

**File**: `tests/test_integration.py`

```python
import requests
import time
import boto3
import redis

def test_end_to_end_proxy():
    """Test complete proxy flow"""
    proxy_url = "http://localhost:8080"
    test_url = "http://httpbin.org/json"
    
    # Configure requests to use proxy
    proxies = {
        'http': proxy_url,
        'https': proxy_url
    }
    
    # First request - should hit origin
    response1 = requests.get(test_url, proxies=proxies, verify=False)
    assert response1.status_code == 200
    assert response1.headers.get('X-Cache') != 'HIT'
    
    # Wait for archival
    time.sleep(2)
    
    # Second request - should be cached
    response2 = requests.get(test_url, proxies=proxies, verify=False)
    assert response2.status_code == 200
    assert response2.headers.get('X-Cache') == 'HIT'
    
    # Verify content is same
    assert response1.content == response2.content

def test_s3_storage():
    """Verify content is stored in S3"""
    s3 = boto3.client('s3')
    bucket = 'web-archive-test'
    
    # List recent objects
    response = s3.list_objects_v2(
        Bucket=bucket,
        Prefix='content/',
        MaxKeys=10
    )
    
    assert 'Contents' in response
    assert len(response['Contents']) > 0

def test_redis_index():
    """Verify Redis index is updated"""
    r = redis.Redis(host='localhost', port=6379)
    
    # Check for URL hashes
    keys = r.keys('url:hash:*')
    assert len(keys) > 0
    
    # Verify stats are tracked
    stats_keys = r.keys('stats:url:*')
    assert len(stats_keys) > 0
```

### 5.3 Load Testing

**File**: `tests/load_test.py`

```python
from locust import HttpUser, task, between

class ProxyLoadTest(HttpUser):
    wait_time = between(1, 3)
    
    def on_start(self):
        # Configure to use proxy
        self.client.proxies = {
            'http': 'http://localhost:8080',
            'https': 'http://localhost:8080'
        }
        self.client.verify = False
    
    @task(3)
    def test_cached_url(self):
        """Test frequently accessed URL (should be cached)"""
        self.client.get("http://httpbin.org/json")
    
    @task(1)
    def test_new_url(self):
        """Test unique URL (cache miss)"""
        import uuid
        self.client.get(f"http://httpbin.org/uuid?id={uuid.uuid4()}")
    
    @task(2)
    def test_large_response(self):
        """Test larger response"""
        self.client.get("http://httpbin.org/bytes/10000")

# Run with: locust -f load_test.py --host http://localhost:8080
```

## 6. Monitoring and Operations

### 6.1 Metrics to Monitor

1. **Proxy Performance**
   - Requests per second
   - Cache hit ratio
   - Response latency (p50, p95, p99)
   - Error rate

2. **Storage Metrics**
   - S3 storage used
   - S3 request rate
   - Redis memory usage
   - PostgreSQL disk usage

3. **Application Health**
   - CPU usage
   - Memory usage
   - Network I/O
   - Container restarts

### 6.2 Alerting Rules

```yaml
# prometheus-alerts.yml
groups:
  - name: archive_proxy
    rules:
      - alert: HighErrorRate
        expr: rate(archive_errors_total[5m]) > 0.05
        for: 5m
        annotations:
          summary: "High error rate in archive proxy"
          
      - alert: LowCacheHitRate
        expr: rate(cache_hits_total[5m]) / rate(archive_requests_total[5m]) < 0.5
        for: 10m
        annotations:
          summary: "Cache hit rate below 50%"
          
      - alert: S3ArchivalFailure
        expr: rate(s3_archive_failures_total[5m]) > 0
        for: 5m
        annotations:
          summary: "S3 archival failures detected"
```

### 6.3 Operational Procedures

#### Clear Cache
```bash
# Clear Redis cache
docker exec archive-redis redis-cli FLUSHDB

# Clear specific URL
docker exec archive-redis redis-cli DEL "url:hash:abc123"
```

#### Backup and Restore
```bash
# Backup PostgreSQL
docker exec archive-postgres pg_dump -U archive_user web_archive > backup.sql

# Backup Redis
docker exec archive-redis redis-cli BGSAVE

# S3 is already durable, but can sync to another bucket
aws s3 sync s3://web-archive-prod s3://web-archive-backup
```

## 7. Security Considerations

### 7.1 Access Control
- Use API keys for management API
- Network isolation for Redis/PostgreSQL
- IAM roles for S3 access
- SSL/TLS for all external connections

### 7.2 Data Privacy
- Option to exclude sensitive headers
- PII detection and masking
- GDPR compliance with deletion support
- Audit logging for all access

## 8. Performance Tuning

### 8.1 MITMProxy Optimization
```python
# config/mitmproxy.conf
connection_strategy = lazy  # Reduce connection overhead
http2 = false  # Disable if not needed
websocket = false  # Disable if not needed
ssl_insecure = true  # Skip certificate validation for performance
stream_large_bodies = 10m  # Stream bodies larger than 10MB
```

### 8.2 Redis Optimization
```bash
# redis.conf
maxmemory 10gb
maxmemory-policy allkeys-lru
save ""  # Disable persistence for cache
tcp-keepalive 60
tcp-backlog 511
```

### 8.3 S3 Optimization
- Use S3 Transfer Acceleration for uploads
- Enable S3 Intelligent Tiering
- Use multipart uploads for large files
- Consider S3 Express One Zone for hot data

## 9. Troubleshooting Guide

### Common Issues and Solutions

1. **High Memory Usage**
   - Check for large responses being buffered
   - Enable streaming for large files
   - Increase container memory limits

2. **Slow S3 Uploads**
   - Check network connectivity
   - Use S3 Transfer Acceleration
   - Implement async uploads

3. **Redis Connection Errors**
   - Check connection pool settings
   - Verify Redis memory usage
   - Check network connectivity

4. **Cache Misses for Known URLs**
   - Verify URL normalization
   - Check Redis TTL settings
   - Ensure S3 objects exist

## 10. Implementation Checklist

### Phase 1: MVP (Week 1)
- [ ] Set up development environment
- [ ] Implement basic S3 archive addon
- [ ] Configure Redis for URL indexing
- [ ] Basic Docker setup
- [ ] Manual testing

### Phase 2: Core Features (Week 2)
- [ ] Add content compression
- [ ] Implement deduplication
- [ ] Add domain filtering
- [ ] Create management API
- [ ] Add hot cache layer

### Phase 3: Production Ready (Week 3)
- [ ] PostgreSQL integration
- [ ] Comprehensive error handling
- [ ] Monitoring and metrics
- [ ] Load testing
- [ ] Documentation

### Phase 4: Deployment (Week 4)
- [ ] Production infrastructure setup
- [ ] Security hardening
- [ ] Performance tuning
- [ ] Operational procedures
- [ ] Go-live

## Appendix A: Quick Start Commands

```bash
# Start everything
docker-compose up -d

# View logs
docker-compose logs -f mitmproxy

# Test proxy
curl -x http://localhost:8080 http://example.com

# Check cache
docker exec archive-redis redis-cli KEYS "url:hash:*"

# View S3 contents
aws s3 ls s3://web-archive-prod/content/ --recursive

# Stop everything
docker-compose down
```

## Appendix B: Environment Variables Reference

| Variable | Description | Default |
|----------|-------------|---------|
| S3_BUCKET | S3 bucket for archives | web-archive-prod |
| REDIS_HOST | Redis hostname | localhost |
| REDIS_PORT | Redis port | 6379 |
| REDIS_TTL | Cache TTL in seconds | 2592000 (30 days) |
| ALLOWED_DOMAINS | Comma-separated allowed domains | (empty = all) |
| BLOCKED_DOMAINS | Comma-separated blocked domains | (empty) |
| COMPRESS_TEXT | Enable text compression | true |
| MAX_CONTENT_SIZE | Max size to archive (bytes) | 104857600 (100MB) |

## Appendix C: API Endpoints Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Health check |
| GET | /metrics | Prometheus metrics |
| GET | /archive/check/{url_hash} | Check if URL is archived |
| POST | /archive | Archive single URL |
| POST | /archive/bulk | Archive multiple URLs |
| GET | /stats | System statistics |
| DELETE | /archive/{url_hash} | Delete archive |
| GET | /search | Search archives |