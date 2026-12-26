/**
 * Hybrid search engine:
 * Uses local Python Guard embeddings when online, and falls back to an offline
 * browser-native TF-IDF + cosine similarity ranker so search always works.
 */

function tokenize(text) {
  return (text || "")
    .toLowerCase()
    .replace(/[^a-z0-9\u00c0-\u024f\s]/g, " ")
    .split(/\s+/)
    .filter((t) => t.length > 1);
}

export function localSemanticRank(query, notes) {
  const qTokens = tokenize(query);
  if (!qTokens.length) return notes.map((_, i) => i);

  const docs = notes.map((n) => tokenize(`${n.title || ""} ${n.workspace || ""} ${(n.tags || []).join(" ")} ${n.body || ""}`));
  const df = new Map();
  for (const tokens of docs) {
    for (const uniq of new Set(tokens)) {
      df.set(uniq, (df.get(uniq) || 0) + 1);
    }
  }

  const N = Math.max(docs.length, 1);
  const idf = (term) => Math.log(1 + N / (1 + (df.get(term) || 0)));

  const qVec = new Map();
  for (const t of qTokens) qVec.set(t, (qVec.get(t) || 0) + 1);
  let qNorm = 0;
  for (const [t, tf] of qVec) {
    const w = tf * idf(t);
    qVec.set(t, w);
    qNorm += w * w;
  }
  qNorm = Math.sqrt(qNorm) || 1;

  const scored = docs.map((tokens, idx) => {
    const dVec = new Map();
    for (const t of tokens) dVec.set(t, (dVec.get(t) || 0) + 1);
    let dot = 0;
    let dNorm = 0;
    for (const [t, tf] of dVec) {
      const w = tf * idf(t);
      dNorm += w * w;
      if (qVec.has(t)) dot += w * qVec.get(t);
    }
    const cosine = dNorm ? dot / (Math.sqrt(dNorm) * qNorm) : 0;
    // Slight substring boost for exact phrase / prefix matches
    const hay = `${notes[idx].title || ""} ${notes[idx].body || ""}`.toLowerCase();
    const boost = hay.includes(query.toLowerCase()) ? 0.35 : 0;
    return { idx, score: cosine + boost };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored.filter((s) => s.score > 0).map((s) => s.idx);
}
