// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use dynamo_slot_tracker::PrefillLoadHint;

pub trait PrefillLoadEstimator: Send + Sync {
    fn predict_prefill_duration(
        &self,
        batch_size: usize,
        effective_isl: usize,
        prefix: usize,
    ) -> anyhow::Result<Duration>;
}

pub fn effective_prefill_tokens(isl_tokens: usize, weighted_cached_tokens: usize) -> usize {
    isl_tokens.saturating_sub(weighted_cached_tokens.min(isl_tokens))
}

/// Cached tokens to book for a request's prefill: the selected worker's own cached tokens,
/// or the shared cache's resident prefix when the shared cache reports one token-precisely
/// and it is longer. Only a router-modelled write-through store (the global-prefix model)
/// reports one; every worker can load that prefix, so the booked prefill load is what the
/// worker really computes. Block-range shared caches (HiCache) keep the worker's count.
pub fn store_credited_cached_tokens(
    worker_cached_tokens: usize,
    shared_cache_hits: Option<&dynamo_worker_selection::SharedCacheHits>,
) -> usize {
    shared_cache_hits
        .and_then(|hits| hits.resident_prefix_tokens())
        .map_or(worker_cached_tokens, |resident| {
            worker_cached_tokens.max(resident)
        })
}

pub fn prefill_load_hint_from_effective_tokens(
    isl_tokens: usize,
    effective_prefill_tokens: usize,
) -> Result<PrefillLoadHint, InvalidEffectivePrefillTokens> {
    if effective_prefill_tokens > isl_tokens {
        return Err(InvalidEffectivePrefillTokens {
            effective_prefill_tokens,
            isl_tokens,
        });
    }

    Ok(PrefillLoadHint {
        initial_effective_prefill_tokens: effective_prefill_tokens,
        expected_prefill_duration: None,
    })
}

#[derive(Debug, thiserror::Error)]
#[error(
    "effective_prefill_tokens ({effective_prefill_tokens}) must not exceed isl_tokens ({isl_tokens})"
)]
pub struct InvalidEffectivePrefillTokens {
    pub effective_prefill_tokens: usize,
    pub isl_tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_credit_applies_only_to_token_precise_resident_prefixes() {
        use dynamo_worker_selection::SharedCacheHits;
        #[allow(clippy::single_range_in_vec_init)]
        let blocks = SharedCacheHits::from_ranges(vec![0..4]);
        assert_eq!(store_credited_cached_tokens(16, Some(&blocks)), 16);
        let store = blocks.clone().with_resident_prefix_tokens(70);
        assert_eq!(store_credited_cached_tokens(16, Some(&store)), 70);
        assert_eq!(store_credited_cached_tokens(96, Some(&store)), 96);
        assert_eq!(store_credited_cached_tokens(16, None), 16);
    }

    #[test]
    fn effective_prefill_clamps_weighted_cache_credit() {
        assert_eq!(effective_prefill_tokens(100, 40), 60);
        assert_eq!(effective_prefill_tokens(100, 120), 0);
    }

    #[test]
    fn direct_hint_validates_against_isl() {
        let hint = prefill_load_hint_from_effective_tokens(100, 60).unwrap();
        assert_eq!(hint.initial_effective_prefill_tokens, 60);
        assert!(prefill_load_hint_from_effective_tokens(100, 101).is_err());
    }
}
