// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router-side model of a global, write-through prefix store (vLLM's Mooncake store
//! connector in front of data-parallel prefill engines).
//!
//! With a cluster-wide KV store every prefill worker saves the blocks it computes and any
//! worker can load them, so a prefix hit does not depend on which worker served the earlier
//! turn. The router cannot query the store, but it sees every prompt it routes: a block chain
//! routed (to any worker) within the store's retention is resident for every worker. The
//! registry keeps that set of chained block hashes and reports, for a new prompt, the leading
//! resident blocks and the tokens they imply.
//!
//! [`GlobalPrefixSharedKvCache`] offers the registry to the routing kernel as a
//! [`SharedKvCache`]: lookups return the resident prefix as shared-cache hits (with a
//! token-precise length), and bookings record the routed prompt. The kernel books the
//! resident tokens as cached, so a prefill rank's booked uncached tokens follow the store
//! rather than its device overlap alone.
//!
//! The registry is process-wide and off by default. A worker-selection policy that models
//! the store enables it ([`enable`]; the builtin `prefill-step-cost` policy does when its
//! `store_retention_secs` is above 0), and the routing host then attaches the shared cache to
//! prefill routers that have no other shared cache.
//!
//! Limits: evictions are not modelled (only the retention), and each frontend keeps its own
//! registry, so several frontends see only the prompts they routed themselves.
//!
//! Based on Juntian Liu's global-prefix store model (Inferact dynamo-k31-vr 6d04b25141).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use async_trait::async_trait;
use dashmap::DashMap;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_indexer::KvRouterError;
use dynamo_worker_selection::SharedCacheHits;

use crate::shared_cache::SharedKvCache;

/// Registry capacity in chained block hashes; past it, the entries closest to expiry go.
const MAX_ENTRIES: usize = 4_000_000;

pub struct GlobalPrefixRegistry {
    ttl_secs: u64,
    start: Instant,
    /// Chained block hash -> (expiry in seconds since `start`, longest routed prompt in
    /// tokens that contains this block).
    entries: DashMap<u64, (u64, u32)>,
    inserts_since_prune: AtomicU64,
    queries: AtomicU64,
    query_tokens: AtomicU64,
    hit_tokens: AtomicU64,
}

/// Chain per-block content hashes into prefix hashes, so block `i` identifies the whole
/// prefix `0..=i` (equal local hashes at different depths or after different prefixes do
/// not collide).
pub fn chain_hashes(block_hashes: &[LocalBlockHash]) -> Vec<u64> {
    let mut prev: u64 = 0x5bd1_e995_9e37_79b9;
    block_hashes
        .iter()
        .map(|hash| {
            let mut x = prev.rotate_left(23) ^ hash.0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            // splitmix64 finalizer
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            prev = x;
            x
        })
        .collect()
}

impl GlobalPrefixRegistry {
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            ttl_secs,
            start: Instant::now(),
            entries: DashMap::new(),
            inserts_since_prune: AtomicU64::new(0),
            queries: AtomicU64::new(0),
            query_tokens: AtomicU64::new(0),
            hit_tokens: AtomicU64::new(0),
        }
    }

    /// Store retention in seconds.
    pub fn ttl_secs(&self) -> u64 {
        self.ttl_secs
    }

    fn now_secs(&self) -> u64 {
        self.start.elapsed().as_secs()
    }

    /// Leading blocks of `chain` resident in the store, and the resident tokens they imply
    /// for a prompt of `isl` tokens. When every full block of the prompt is resident, the
    /// prompt is assumed to extend an earlier routed prompt (agentic turns append), so the
    /// resident tokens run to that prompt's length, capped at `isl`; otherwise they stop at
    /// the last matched block.
    pub fn resident_prefix(&self, chain: &[u64], block_size: u32, isl: usize) -> (usize, usize) {
        let now = self.now_secs();
        let mut blocks = 0;
        let mut last_len = 0usize;
        for hash in chain {
            match self.entries.get(hash) {
                Some(entry) if entry.0 > now => {
                    blocks += 1;
                    last_len = entry.1 as usize;
                }
                _ => break,
            }
        }
        let block_tokens = blocks * block_size as usize;
        let tokens = if blocks > 0 && blocks == chain.len() {
            last_len.max(block_tokens).min(isl)
        } else {
            block_tokens.min(isl)
        };
        let queries = self.queries.fetch_add(1, Ordering::Relaxed) + 1;
        let total = self.query_tokens.fetch_add(isl as u64, Ordering::Relaxed) + isl as u64;
        let hit = self.hit_tokens.fetch_add(tokens as u64, Ordering::Relaxed) + tokens as u64;
        if queries.is_multiple_of(2000) {
            tracing::info!(
                queries,
                resident_token_share = hit as f64 / total.max(1) as f64,
                entries = self.entries.len(),
                "global-prefix registry"
            );
        }
        (blocks, tokens)
    }

    /// Record that `chain` (a prompt of `isl` tokens) will be computed and saved by the
    /// worker that serves it.
    pub fn insert(&self, chain: &[u64], isl: usize) {
        let expiry = self.now_secs() + self.ttl_secs;
        let isl = u32::try_from(isl).unwrap_or(u32::MAX);
        for hash in chain {
            self.entries
                .entry(*hash)
                .and_modify(|entry| {
                    entry.0 = expiry;
                    entry.1 = entry.1.max(isl);
                })
                .or_insert((expiry, isl));
        }
        let n = self
            .inserts_since_prune
            .fetch_add(chain.len() as u64, Ordering::Relaxed);
        if n > (MAX_ENTRIES / 8) as u64 {
            self.inserts_since_prune.store(0, Ordering::Relaxed);
            let now = self.now_secs();
            self.entries.retain(|_, entry| entry.0 > now);
            if self.entries.len() > MAX_ENTRIES {
                // Over capacity with live entries: drop the half closest to expiry.
                let mut expiries: Vec<u64> = self.entries.iter().map(|e| e.value().0).collect();
                expiries.sort_unstable();
                let cutoff = expiries[expiries.len() / 2];
                self.entries.retain(|_, entry| entry.0 > cutoff);
            }
        }
    }

    #[cfg(test)]
    fn expire_all(&self) {
        for mut entry in self.entries.iter_mut() {
            entry.value_mut().0 = 0;
        }
    }
}

static REGISTRY: OnceLock<GlobalPrefixRegistry> = OnceLock::new();

/// Enable the process-wide store model with the store's prefix retention (seconds; 0 leaves
/// it off). The first call wins; later calls with another retention are ignored with a warning.
pub fn enable(ttl_secs: u64) {
    if ttl_secs == 0 {
        return;
    }
    let registry = REGISTRY.get_or_init(|| {
        tracing::info!(
            ttl_secs,
            "router global-prefix (shared KV store) model enabled"
        );
        GlobalPrefixRegistry::new(ttl_secs)
    });
    if registry.ttl_secs != ttl_secs {
        tracing::warn!(
            configured = registry.ttl_secs,
            requested = ttl_secs,
            "global-prefix store model already enabled with another retention; keeping the first"
        );
    }
}

/// The process-wide registry, or `None` when no policy enabled the store model.
pub fn registry() -> Option<&'static GlobalPrefixRegistry> {
    REGISTRY.get()
}

/// The store model as the routing kernel's shared KV cache.
pub struct GlobalPrefixSharedKvCache {
    registry: &'static GlobalPrefixRegistry,
    is_eagle: bool,
}

impl GlobalPrefixSharedKvCache {
    /// The shared cache over the process-wide registry, when a policy enabled it.
    pub fn from_registry(is_eagle: bool) -> Option<Self> {
        registry().map(|registry| Self::new(registry, is_eagle))
    }

    pub fn new(registry: &'static GlobalPrefixRegistry, is_eagle: bool) -> Self {
        Self { registry, is_eagle }
    }

    fn chain(&self, tokens: &[u32], block_size: u32, cache_namespace: Option<&str>) -> Vec<u64> {
        let hashes = compute_block_hash_for_seq(
            tokens,
            block_size,
            BlockHashOptions {
                cache_namespace,
                is_eagle: Some(self.is_eagle),
                ..Default::default()
            },
        );
        chain_hashes(&hashes)
    }
}

#[async_trait]
impl SharedKvCache for GlobalPrefixSharedKvCache {
    async fn check_blocks(
        &self,
        tokens: &[u32],
        block_size: u32,
        cache_namespace: Option<&str>,
    ) -> Result<SharedCacheHits, KvRouterError> {
        if block_size == 0 {
            return Ok(SharedCacheHits::default());
        }
        let chain = self.chain(tokens, block_size, cache_namespace);
        let (blocks, resident_tokens) =
            self.registry
                .resident_prefix(&chain, block_size, tokens.len());
        if blocks == 0 {
            return Ok(SharedCacheHits::default());
        }
        let blocks = u32::try_from(blocks).unwrap_or(u32::MAX);
        #[allow(clippy::single_range_in_vec_init)]
        Ok(SharedCacheHits::from_ranges(vec![0..blocks])
            .with_resident_prefix_tokens(resident_tokens))
    }

    fn record_routed(&self, tokens: &[u32], block_size: u32, cache_namespace: Option<&str>) {
        if block_size == 0 {
            return;
        }
        let chain = self.chain(tokens, block_size, cache_namespace);
        self.registry.insert(&chain, tokens.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain(ids: &[u64]) -> Vec<u64> {
        chain_hashes(&ids.iter().map(|&id| LocalBlockHash(id)).collect::<Vec<_>>())
    }

    #[test]
    fn chained_hashes_depend_on_prefix() {
        let a = chain(&[1, 2, 3]);
        let b = chain(&[9, 2, 3]);
        assert_eq!(a.len(), 3);
        assert_ne!(a[1], b[1]);
        assert_eq!(chain(&[1, 2]), a[..2].to_vec());
    }

    #[test]
    fn resident_prefix_counts_leading_blocks_only() {
        let registry = GlobalPrefixRegistry::new(60);
        registry.insert(&chain(&[1, 2, 3]), 3 * 16 + 5);
        // All full blocks resident: extends the earlier prompt, tokens run to its length.
        assert_eq!(
            registry.resident_prefix(&chain(&[1, 2, 3]), 16, 60),
            (3, 53)
        );
        assert_eq!(
            registry.resident_prefix(&chain(&[1, 2, 3, 4]), 16, 70),
            (3, 48)
        );
        assert_eq!(
            registry.resident_prefix(&chain(&[1, 9, 3]), 16, 60),
            (1, 16)
        );
        assert_eq!(registry.resident_prefix(&chain(&[7, 1, 2]), 16, 60), (0, 0));
        // A shorter prompt than the routed one is capped at its own length.
        assert_eq!(
            registry.resident_prefix(&chain(&[1, 2, 3]), 16, 50),
            (3, 50)
        );
    }

    #[test]
    fn expired_entries_are_not_resident() {
        let registry = GlobalPrefixRegistry::new(60);
        registry.insert(&chain(&[1, 2]), 32);
        registry.expire_all();
        assert_eq!(registry.resident_prefix(&chain(&[1, 2]), 16, 32), (0, 0));
    }

    #[tokio::test]
    #[allow(clippy::single_range_in_vec_init)]
    async fn shared_cache_reports_routed_prompts_and_respects_namespaces() {
        let registry: &'static GlobalPrefixRegistry =
            Box::leak(Box::new(GlobalPrefixRegistry::new(60)));
        let cache = GlobalPrefixSharedKvCache::new(registry, false);
        let first: Vec<u32> = (0..53).collect();
        assert_eq!(
            cache
                .check_blocks(&first, 16, None)
                .await
                .unwrap()
                .total_hits(),
            0
        );

        cache.record_routed(&first, 16, None);
        // The next turn appends to the routed prompt: its three full blocks are resident and
        // the resident prefix runs to the routed prompt's 53 tokens.
        let next: Vec<u32> = (0..80).collect();
        let hits = cache.check_blocks(&next, 16, None).await.unwrap();
        assert_eq!(hits.ranges(), &[0..3]);
        assert_eq!(hits.resident_prefix_tokens(), Some(48));
        assert_eq!(hits.leading_prefix_tokens(16, next.len()), 48);
        let same = cache.check_blocks(&first, 16, None).await.unwrap();
        assert_eq!(same.resident_prefix_tokens(), Some(53));

        // Another cache namespace hashes apart.
        let other = cache
            .check_blocks(&next, 16, Some("tenant-b"))
            .await
            .unwrap();
        assert_eq!(other.total_hits(), 0);
    }
}
