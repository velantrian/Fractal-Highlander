
import asyncio
import sys
import os
import logging
import math

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.graphiti_client import get_graphiti_client
from core.embeddings import get_embedding
from core.rate_limit_retry import with_rate_limit_retry
from core.erasure_guard import visible_node

EXPECTED_DIM = 1536
MAX_BATCHES = 10000  # hard stop: unbounded loop = unbounded embedder cost

def _valid_vec(vec) -> bool:
    return (isinstance(vec, list) and len(vec) == EXPECTED_DIM
            and all(type(v) in (int, float) and math.isfinite(v) for v in vec))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("backfill")

async def backfill_embeddings():
    print("=== STARTING BACKFILL OF EPISODIC EMBEDDINGS ===")
    
    graphiti_client = get_graphiti_client()
    graphiti = await graphiti_client.ensure_ready()
    driver = graphiti.driver
    
    batch_size = 10
    total_updated = 0
    total_failed = 0
    
    for _batch_no in range(MAX_BATCHES):
        # Find episodes with NULL embedding
        # Erased/quarantined episodes must never reach the external embedder
        # nor regain searchability via a fresh embedding (2026-12-15).
        query = """
        MATCH (e:Episodic)
        WHERE e.embedding IS NULL AND coalesce(e.content, '') <> ''
          AND e.uuid IS NOT NULL AND trim(e.uuid) <> ''
          AND """ + visible_node("e") + """
        RETURN e.uuid AS uuid, e.content AS text
        ORDER BY e.uuid
        LIMIT $batch
        """
        
        result = await driver.execute_query(query, batch=batch_size)
        records = result.records
        
        if not records:
            print("🎉 No more episodes with NULL embeddings found.")
            break
            
        print(f"Processing batch of {len(records)} episodes...")
        
        batch_updated = 0
        for record in records:
            uuid = record.get('uuid')
            text = record.get('text')
            if not isinstance(uuid, str) or not uuid.strip() or not isinstance(text, str) or not text.strip():
                total_failed += 1
                continue
            
            try:
                # Generate embedding with retry
                # Truncate text if too long (safe limit for 8k tokens is roughly 24k chars, but let's be safer with 12k chars)
                embed_text = text
                if len(text) > 12000:
                    print(f"    ⚠️ Text too long ({len(text)} chars), truncating to 12000 chars for embedding...")
                    embed_text = text[:12000]

                print(f"  Generating embedding for {uuid} (len={len(embed_text)})...")
                
                async def _gen():
                    return await get_embedding(embed_text)
                
                vec = await with_rate_limit_retry(
                    _gen, 
                    op_name=f"embed_{uuid[:8]}",
                    on_rate_limit=lambda s, a: print(f"    Rate limit hit, sleeping {s:.1f}s (attempt {a})")
                )
                
                if not _valid_vec(vec):
                    print(f"    ❌ Failed: invalid embedding for {uuid}")
                    total_failed += 1
                    continue

                # Update DB
                update_query = """
                MATCH (e:Episodic {uuid: $uuid})
                WHERE e.embedding IS NULL AND """ + visible_node("e") + """
                SET e.embedding = $vec
                RETURN count(e) AS updated
                """
                upd = await driver.execute_query(update_query, uuid=uuid, vec=vec)
                if not upd.records or not upd.records[0].get("updated"):
                    print(f"    ⚠️ Skipped {uuid}: erased/quarantined or already embedded")
                    total_failed += 1
                    continue
                print(f"    ✅ Updated {uuid}")
                total_updated += 1
                batch_updated += 1
                
            except Exception as e:
                print(f"    ❌ Error processing {uuid}: {type(e).__name__}")
                total_failed += 1
        
        # Prevent infinite loop if we can't update any in the batch
        if batch_updated == 0 and len(records) > 0:
             print("⚠️  WARNING: Could not update any episodes in this batch. Aborting to prevent infinite loop.")
             break

        # Small pause between batches to be nice to API
        await asyncio.sleep(0.5)

    print("\n=== BACKFILL COMPLETE ===")
    print(f"Total updated: {total_updated}")
    print(f"Total failed: {total_failed}")
    
    # Final Verification
    final_query = """
    MATCH (e:Episodic)
    WHERE """ + visible_node("e") + """
    RETURN count(e) AS total,
           sum(CASE WHEN e.embedding IS NOT NULL THEN 1 ELSE 0 END) AS with_embedding
    """
    res = await driver.execute_query(final_query)
    rec = res.records[0] if res.records else {"total": 0, "with_embedding": 0}
    print(f"Final Stats: Total={rec['total']}, With Embedding={rec['with_embedding']}")
    
    if rec['total'] == rec['with_embedding']:
        print("SUCCESS: 100% coverage!")
    else:
        print(f"WARNING: Still missing {rec['total'] - rec['with_embedding']} embeddings.")

if __name__ == "__main__":
    asyncio.run(backfill_embeddings())
