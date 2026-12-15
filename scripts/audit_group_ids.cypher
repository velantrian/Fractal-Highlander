// Group ID audit (read-only, aggregate counts only; labels bounded server-side)

// 1) Episodic distribution by group_id
MATCH (e:Episodic)
RETURN substring(coalesce(e.group_id,'<NULL>'),0,201) AS group_id, count(*) AS cnt
ORDER BY cnt DESC, group_id
LIMIT 100;

// 2) Episodic distribution by group_id + source_description
MATCH (e:Episodic)
RETURN substring(coalesce(e.group_id,'<NULL>'),0,201) AS group_id,
       substring(coalesce(e.source_description,'<NULL>'),0,201) AS source_description,
       count(*) AS cnt
ORDER BY cnt DESC, group_id, source_description
LIMIT 30;

// 3) Entity distribution by group_id
MATCH (e:Entity)
RETURN substring(coalesce(e.group_id,'<NULL>'),0,201) AS group_id, count(*) AS cnt
ORDER BY cnt DESC, group_id
LIMIT 100;

// 4) RELATES_TO distribution by group_id
MATCH ()-[r:RELATES_TO]->()
RETURN substring(coalesce(r.group_id,'<NULL>'),0,201) AS group_id, count(*) AS cnt
ORDER BY cnt DESC, group_id
LIMIT 100;

// 5) Missing group_id counts
CALL {
  MATCH (e:Episodic) RETURN 'Episodic' AS kind, sum(CASE WHEN e.group_id IS NULL THEN 1 ELSE 0 END) AS missing
  UNION ALL
  MATCH (e:Entity) RETURN 'Entity' AS kind, sum(CASE WHEN e.group_id IS NULL THEN 1 ELSE 0 END) AS missing
  UNION ALL
  MATCH ()-[r:RELATES_TO]->() RETURN 'RELATES_TO' AS kind, sum(CASE WHEN r.group_id IS NULL THEN 1 ELSE 0 END) AS missing
}
RETURN kind, missing
ORDER BY kind
LIMIT 10;

// 6) Index sanity (Neo4j 5)
SHOW INDEXES
YIELD name, type, entityType, labelsOrTypes, properties
WHERE type IN ['FULLTEXT','VECTOR']
RETURN substring(name,0,201) AS name, type, entityType, labelsOrTypes, properties
ORDER BY type, name
LIMIT 100;
