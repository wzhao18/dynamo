// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Segment prefix cache: incremental tokenization of segmented (renderer-built) prompts.
//!
//! Multi-turn chat requests re-send the whole conversation every turn. Renderers such as
//! Kimi K3 emit the prompt as a list of [`EncodeSegment`]s (control tokens with
//! `allow_special = true`, content with `allow_special = false`), and the backend encodes
//! each segment independently and concatenates the ids. For such backends
//! ([`crate::traits::Tokenizer::segment_concat_exact`]) any segment boundary is an exact
//! split point by construction:
//! `encode_segments(a ++ b) == encode_segments(a) ++ encode_segments(b)`.
//!
//! This cache keys the token ids of a segment prefix by the blake3 digest of the framed
//! segment sequence (`allow_special` flag + length + text of every segment) at each
//! *checkpoint* (the end of every `allow_special` segment, i.e. after every control
//! token). A new request finds its deepest cached checkpoint and only the segments after
//! it are encoded.
//!
//! # Memory: linear, not quadratic
//!
//! The string-level L1 cache stores a full cumulative-prefix vector per boundary (O(N x
//! boundaries) bytes for one long prompt). Here an *entry* owns the token ids of one whole
//! prompt once; the index maps each checkpoint digest to `(entry, token count)`. When the
//! next turn of a conversation is inserted it re-points every shared checkpoint to the new
//! entry; an entry no index key points to any more is dropped. A conversation therefore
//! holds about one prompt's ids (4 B/token) plus ~100 B per checkpoint, whatever its turn
//! count. Entries expire after `ttl` without use, and the least-recently-used entries are
//! evicted beyond `max_bytes`.

use std::{
    collections::{BTreeMap, HashMap},
    hash::BuildHasherDefault,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use rustc_hash::FxHasher;

use crate::{EncodeSegment, Result, TokenIdType, traits::Encoder};

type Digest = [u8; 32];
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Bytes charged per checkpoint (index slot: 32 B key + 16 B value + hashmap overhead,
/// plus the entry's copy of the key).
const CHECKPOINT_BYTES: usize = 112;
/// Fixed bytes charged per entry.
const ENTRY_BYTES: usize = 128;
/// A hit entry whose unmatched tail is at most this many tokens is superseded by the new
/// entry (the tail is typically just the previous turn's generation prompt, which the next
/// turn replaces by the assistant message) and no longer than the matched prefix (a shallow
/// hit, e.g. two conversations sharing only a system header, never supersedes). Longer tails
/// (branches, forks) are kept.
const SUPERSEDE_TAIL_TOKENS: usize = 1024;

/// Snapshot of segment-cache statistics.
#[derive(Debug, Clone, Default)]
pub struct SegCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub checkpoints: usize,
    pub memory_bytes: usize,
    pub evicted_ttl: u64,
    pub evicted_lru: u64,
    pub superseded: u64,
}

struct Entry {
    tokens: Arc<[TokenIdType]>,
    keys: Vec<Digest>,
    /// Index keys still pointing at this entry.
    live: usize,
    last_used: Instant,
    lru_tick: u64,
    bytes: usize,
}

#[derive(Default)]
struct Inner {
    index: FxMap<Digest, (u64, u32)>,
    entries: FxMap<u64, Entry>,
    lru: BTreeMap<u64, u64>,
    next_id: u64,
    tick: u64,
    bytes: usize,
    evicted_ttl: u64,
    evicted_lru: u64,
    superseded: u64,
}

impl Inner {
    fn touch(&mut self, id: u64, now: Instant) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(e) = self.entries.get_mut(&id) {
            self.lru.remove(&e.lru_tick);
            e.lru_tick = tick;
            e.last_used = now;
            self.lru.insert(tick, id);
        }
    }

    fn remove_entry(&mut self, id: u64) {
        if let Some(e) = self.entries.remove(&id) {
            self.lru.remove(&e.lru_tick);
            self.bytes -= e.bytes;
            for k in &e.keys {
                if let Some(&(owner, _)) = self.index.get(k)
                    && owner == id
                {
                    self.index.remove(k);
                }
            }
        }
    }

    fn evict(&mut self, now: Instant, ttl: Duration, max_bytes: usize) {
        while let Some((_, &id)) = self.lru.iter().next() {
            let expired = self
                .entries
                .get(&id)
                .is_some_and(|e| now.duration_since(e.last_used) > ttl);
            if expired {
                self.evicted_ttl += 1;
            } else if self.bytes > max_bytes {
                self.evicted_lru += 1;
            } else {
                break;
            }
            self.remove_entry(id);
        }
    }
}

/// A cached prefix found for a request.
pub struct SegHit {
    /// Entry the prefix came from.
    pub entry: u64,
    /// Index into the request's checkpoint list of the deepest cached checkpoint.
    pub checkpoint: usize,
    /// Token ids of the cached entry; the prefix is `tokens[..ntok]`.
    pub tokens: Arc<[TokenIdType]>,
    pub ntok: usize,
    /// Token counts at checkpoints `0..=checkpoint` (None where the index has no key).
    pub prefix_counts: Vec<Option<u32>>,
}

/// Segment-aware prefix cache (see module docs).
pub struct SegmentCache {
    inner: Mutex<Inner>,
    max_bytes: usize,
    ttl: Duration,
    hits: AtomicU64,
    misses: AtomicU64,
}

/// Checkpoints of a segment list: `(segments covered, digest of the framed prefix)` after
/// every `allow_special` segment. Single incremental blake3 pass over the prompt.
pub fn checkpoints(segments: &[EncodeSegment<'_>]) -> Vec<(usize, Digest)> {
    let mut hasher = blake3::Hasher::new();
    let mut out = Vec::new();
    for (i, s) in segments.iter().enumerate() {
        hasher.update(&[s.allow_special as u8]);
        hasher.update(&(s.text.len() as u64).to_le_bytes());
        hasher.update(s.text.as_bytes());
        if s.allow_special {
            out.push((i + 1, *hasher.finalize().as_bytes()));
        }
    }
    out
}

impl SegmentCache {
    pub fn new(max_bytes: usize, ttl: Duration) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            max_bytes,
            ttl,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Deepest cached checkpoint of `cps`, if any (expired entries are evicted first).
    pub fn lookup(&self, cps: &[(usize, Digest)]) -> Option<SegHit> {
        let now = Instant::now();
        let mut g = self.inner.lock().expect("segment cache lock poisoned");
        g.evict(now, self.ttl, self.max_bytes);
        let found = cps
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, (_, d))| g.index.get(d).map(|&(id, n)| (i, id, n)));
        let Some((i, id, n)) = found else {
            drop(g);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let tokens = g.entries.get(&id).map(|e| e.tokens.clone())?;
        let prefix_counts = cps[..=i]
            .iter()
            .map(|(_, d)| g.index.get(d).map(|&(_, n)| n))
            .collect();
        g.touch(id, now);
        drop(g);
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(SegHit {
            entry: id,
            checkpoint: i,
            tokens,
            ntok: n as usize,
            prefix_counts,
        })
    }

    /// Insert the full token ids of a prompt with its checkpoint digests and token counts.
    pub fn insert(
        &self,
        keys: Vec<(Digest, u32)>,
        tokens: Arc<[TokenIdType]>,
        supersede: Option<u64>,
    ) {
        if keys.is_empty() {
            return;
        }
        let bytes = ENTRY_BYTES
            + std::mem::size_of_val(tokens.as_ref())
            + keys.len() * CHECKPOINT_BYTES;
        if bytes > self.max_bytes {
            return;
        }
        let now = Instant::now();
        let mut g = self.inner.lock().expect("segment cache lock poisoned");
        let id = g.next_id;
        g.next_id += 1;
        g.tick += 1;
        let tick = g.tick;
        let mut live = 0usize;
        let mut dead = Vec::new();
        for (d, n) in &keys {
            match g.index.insert(*d, (id, *n)) {
                Some((old, _)) if old == id => {}
                Some((old, _)) => {
                    live += 1;
                    if let Some(e) = g.entries.get_mut(&old) {
                        e.live -= 1;
                        if e.live == 0 {
                            dead.push(old);
                        }
                    }
                }
                None => live += 1,
            }
        }
        g.entries.insert(
            id,
            Entry {
                tokens,
                keys: keys.into_iter().map(|(d, _)| d).collect(),
                live,
                last_used: now,
                lru_tick: tick,
                bytes,
            },
        );
        g.lru.insert(tick, id);
        g.bytes += bytes;
        if let Some(old) = supersede
            && old != id
            && g.entries.contains_key(&old)
            && !dead.contains(&old)
        {
            dead.push(old);
        }
        for old in dead {
            g.superseded += 1;
            g.remove_entry(old);
        }
        g.evict(now, self.ttl, self.max_bytes);
    }

    pub fn stats(&self) -> SegCacheStats {
        let g = self.inner.lock().expect("segment cache lock poisoned");
        SegCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            entries: g.entries.len(),
            checkpoints: g.index.len(),
            memory_bytes: g.bytes,
            evicted_ttl: g.evicted_ttl,
            evicted_lru: g.evicted_lru,
            superseded: g.superseded,
        }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock().expect("segment cache lock poisoned");
        *g = Inner::default();
    }

    /// Encode `segments` through the cache. Returns `(token ids, cached prefix tokens)`.
    ///
    /// The result equals `tokenizer.encode_segments(segments)` whenever the tokenizer is
    /// segment-concatenation exact (checked by the caller).
    pub fn encode<E: Encoder + ?Sized>(
        &self,
        segments: &[EncodeSegment<'_>],
        tokenizer: &E,
    ) -> Result<(Vec<TokenIdType>, usize)> {
        let cps = checkpoints(segments);
        if cps.is_empty() {
            return Ok((tokenizer.encode_segments(segments)?.token_ids().to_vec(), 0));
        }
        let hit = self.lookup(&cps);

        let mut keys: Vec<(Digest, u32)> = Vec::with_capacity(cps.len());
        let (mut tokens, start_cp, mut seg_pos, cached) = match &hit {
            Some(h) => {
                let mut v = Vec::with_capacity(h.ntok + (h.ntok >> 3) + 64);
                v.extend_from_slice(&h.tokens[..h.ntok]);
                for (j, c) in h.prefix_counts.iter().enumerate() {
                    if let Some(n) = c {
                        keys.push((cps[j].1, *n));
                    }
                }
                (v, h.checkpoint + 1, cps[h.checkpoint].0, h.ntok)
            }
            None => (Vec::new(), 0, 0, 0),
        };

        // Encode the remaining checkpoint groups one by one to learn each checkpoint's
        // token count, then the tail after the last checkpoint.
        for (end, d) in &cps[start_cp..] {
            let enc = tokenizer.encode_segments(&segments[seg_pos..*end])?;
            tokens.extend_from_slice(enc.token_ids());
            keys.push((*d, tokens.len() as u32));
            seg_pos = *end;
        }
        if seg_pos < segments.len() {
            let enc = tokenizer.encode_segments(&segments[seg_pos..])?;
            tokens.extend_from_slice(enc.token_ids());
        }

        let supersede = hit
            .as_ref()
            .filter(|h| {
                let tail = h.tokens.len() - h.ntok;
                tail <= SUPERSEDE_TAIL_TOKENS && h.ntok >= tail
            })
            .map(|h| h.entry);
        if tokens.len() <= u32::MAX as usize {
            self.insert(keys, Arc::from(tokens.as_slice()), supersede);
        }
        Ok((tokens, cached))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Encoding, traits::Encoder};

    /// Encodes every segment byte as its own id, with a marker id for special segments.
    struct ByteTok;
    impl Encoder for ByteTok {
        fn encode(&self, input: &str) -> Result<Encoding> {
            Ok(Encoding::Sp(input.bytes().map(u32::from).collect()))
        }
        fn encode_batch(&self, inputs: &[&str]) -> Result<Vec<Encoding>> {
            inputs.iter().map(|i| self.encode(i)).collect()
        }
        fn encode_segments(&self, segments: &[EncodeSegment<'_>]) -> Result<Encoding> {
            let mut v = Vec::new();
            for s in segments {
                if s.allow_special {
                    v.push(1000 + s.text.len() as u32);
                } else {
                    v.extend(s.text.bytes().map(u32::from));
                }
            }
            Ok(Encoding::Sp(v))
        }
    }

    fn conv(turns: usize) -> Vec<(String, bool)> {
        let mut v = vec![("<sys>".to_string(), true), ("system prompt".to_string(), false)];
        for t in 0..turns {
            v.push(("<user>".into(), true));
            v.push((format!("question {t}"), false));
            v.push(("<eom>".into(), true));
            v.push(("<asst>".into(), true));
            v.push((format!("answer {t}"), false));
            v.push(("<eom>".into(), true));
        }
        v.push(("<asst>".into(), true));
        v
    }

    fn segs(v: &[(String, bool)]) -> Vec<EncodeSegment<'_>> {
        v.iter().map(|(t, s)| EncodeSegment::new(t, *s)).collect()
    }

    #[test]
    fn multi_turn_hits_and_matches_full_encode() {
        let c = SegmentCache::new(1 << 20, Duration::from_secs(60));
        for t in 1..20 {
            let v = conv(t);
            let s = segs(&v);
            let (ids, cached) = c.encode(&s, &ByteTok).unwrap();
            assert_eq!(ids, ByteTok.encode_segments(&s).unwrap().token_ids());
            if t > 1 {
                assert!(cached > 0);
            }
        }
        // One live entry: every turn supersedes the previous one.
        let st = c.stats();
        assert_eq!(st.entries, 1);
        assert_eq!(st.superseded, 18);
    }

    #[test]
    fn diverging_branches_stay_exact() {
        let c = SegmentCache::new(1 << 20, Duration::from_secs(60));
        let mut a = conv(5);
        let mut b = conv(5);
        b[3].0 = "question X".into();
        a.truncate(a.len() - 1);
        for v in [&a, &b, &conv(6)] {
            let s = segs(v);
            let (ids, _) = c.encode(&s, &ByteTok).unwrap();
            assert_eq!(ids, ByteTok.encode_segments(&s).unwrap().token_ids());
        }
        // Same text but different trust flag must not hit.
        let mut d = conv(3);
        d[1].1 = true;
        let s = segs(&d);
        let (ids, _) = c.encode(&s, &ByteTok).unwrap();
        assert_eq!(ids, ByteTok.encode_segments(&s).unwrap().token_ids());
    }

    #[test]
    fn byte_cap_and_ttl_evict() {
        let c = SegmentCache::new(4096, Duration::from_secs(60));
        for k in 0..50 {
            let mut v = conv(3);
            v[1].0 = format!("system prompt {k}");
            let s = segs(&v);
            c.encode(&s, &ByteTok).unwrap();
        }
        let st = c.stats();
        assert!(st.memory_bytes <= 4096);
        assert!(st.evicted_lru > 0);
        let c = SegmentCache::new(1 << 20, Duration::from_millis(0));
        let v = conv(3);
        c.encode(&segs(&v), &ByteTok).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (_, cached) = c.encode(&segs(&conv(4)), &ByteTok).unwrap();
        assert_eq!(cached, 0);
    }
}
