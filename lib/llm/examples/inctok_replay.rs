// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// INCTOK verifier/benchmark: replay AgentX (aiperf weka "deltas_with_responses") conversations
// through the frontend's chat-template render + tokenization, comparing the reference full
// segmented tokenization against the segment prefix cache (incremental tokenization).
// Asserts identical token ids for every request and reports per-request timings.
//
//   cargo run --release -p dynamo-llm --example inctok_replay -- \
//       <model_dir> <aiperf_cache_dir> [--lanes 576] [--max-requests N] [--shard i/n]
//       [--seg-bytes B] [--csv out.csv] [--every-conv K]
//
// Lanes emulate AgentX closed-loop concurrency: each lane replays conversations back to back;
// its simulated clock advances by each turn's recorded delay + api time, and requests from all
// lanes are processed in simulated-time order (so cache residency sees the real interleaving).

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use dynamo_llm::{
    model_card::ModelDeploymentCard,
    preprocessor::OpenAIPreprocessor,
    protocols::openai::chat_completions::NvCreateChatCompletionRequest,
    tokenizers::{CachedTokenizer, TikTokenTokenizer, traits::Encoder, traits::Tokenizer},
};
use serde_json::{Value, json};

struct Lane {
    convs: Vec<usize>,
    next_conv: usize,
    turn: usize,
    msgs: Vec<Value>,
    clock_ms: f64,
    last_end_ms: Option<f64>,
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = PathBuf::from(args.get(1).context("model_dir")?);
    let cache_dir = PathBuf::from(args.get(2).context("aiperf cache dir")?);
    let opt = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let lanes_n: usize = opt("--lanes").map_or(576, |v| v.parse().unwrap());
    let max_requests: usize = opt("--max-requests").map_or(usize::MAX, |v| v.parse().unwrap());
    let seg_bytes: usize = opt("--seg-bytes").map_or(2 << 30, |v| v.parse().unwrap());
    let every_conv: usize = opt("--every-conv").map_or(1, |v| v.parse().unwrap());
    let (shard, nshards) = opt("--shard").map_or((0usize, 1usize), |v| {
        let (a, b) = v.split_once('/').unwrap();
        (a.parse().unwrap(), b.parse().unwrap())
    });
    let csv_path = opt("--csv");

    // --- production construction paths -------------------------------------------------
    // SAFETY: single-threaded setup, before any other thread is spawned.
    unsafe { std::env::set_var("DYN_TOKENIZER_CACHE", "0") };
    let mdc = ModelDeploymentCard::load_from_disk(&model_dir, None)?;
    let pre = OpenAIPreprocessor::new(mdc.clone())?; // reference: raw tiktoken, no cache
    unsafe {
        std::env::set_var("DYN_TOKENIZER_CACHE", "1");
        std::env::set_var("DYN_TOKENIZER_SEG_CACHE_BYTES", seg_bytes.to_string());
    }
    // Production wiring check (logs whether the segment cache was enabled).
    let _prod_new = OpenAIPreprocessor::new(mdc)?;

    // Instrumented copy of exactly what model_card builds for a tiktoken model.
    let tk = TikTokenTokenizer::from_file_auto(model_dir.join("tiktoken.model").to_str().unwrap())?;
    let specials = tk.special_tokens().to_vec();
    let raw: Arc<dyn Tokenizer> = Arc::new(tk);
    let last_cached = Arc::new(AtomicU64::new(0));
    let lc = last_cached.clone();
    let new_tok = CachedTokenizer::new(raw, specials, 64 << 20)?
        .with_extend(true)
        .with_segment_cache(seg_bytes, Duration::from_secs(1 << 30))
        .with_token_observer(Arc::new(move |u| {
            lc.store(u.cached_tokens as u64, Ordering::Relaxed)
        }));
    anyhow::ensure!(new_tok.segment_cache_enabled(), "segment cache not enabled");

    // --- dataset -----------------------------------------------------------------------
    let index: Value = serde_json::from_reader(File::open(cache_dir.join("index.dat"))?)?;
    let ids: Vec<String> = index["conversation_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let mut data = File::open(cache_dir.join("dataset.dat"))?;
    let selected: Vec<usize> = (0..ids.len())
        .filter(|i| i % every_conv == 0 && (i / every_conv) % nshards == shard)
        .collect();
    eprintln!(
        "[setup] {} conversations total, {} selected, {} lanes",
        ids.len(),
        selected.len(),
        lanes_n
    );
    let mut load = |ci: usize| -> Result<Value> {
        let o = &index["offsets"][&ids[ci]];
        let (off, size) = (o["offset"].as_u64().unwrap(), o["size"].as_u64().unwrap());
        data.seek(SeekFrom::Start(off))?;
        let mut buf = vec![0u8; size as usize];
        data.read_exact(&mut buf)?;
        Ok(serde_json::from_slice(&buf)?)
    };

    let mut lanes: Vec<Lane> = (0..lanes_n)
        .map(|l| Lane {
            convs: selected.iter().copied().skip(l).step_by(lanes_n).collect(),
            next_conv: 0,
            turn: 0,
            msgs: Vec::new(),
            clock_ms: 0.0,
            last_end_ms: None,
        })
        .collect();
    let mut conv_cache: Vec<Option<Value>> = vec![None; lanes_n];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for l in 0..lanes_n {
        if !lanes[l].convs.is_empty() {
            heap.push(Reverse((0, l)));
        }
    }

    let mut csv = csv_path
        .map(|p| File::create(p).map(BufWriter::new))
        .transpose()?;
    if let Some(w) = csv.as_mut() {
        writeln!(w, "conv,turn,sim_s,gap_s,reset,nmsgs,isl,nseg,render_ms,ref_ms,new_ms,cached,equal")?;
    }

    let (mut n, mut neq, mut nhit) = (0usize, 0usize, 0usize);
    let (mut render, mut reft, mut newt, mut isls, mut gaps) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut tok_total, mut tok_cached) = (0u64, 0u64);
    let mut peak_mem = 0usize;
    let wall = Instant::now();

    while let Some(Reverse((_, l))) = heap.pop() {
        if n >= max_requests {
            break;
        }
        // Load the lane's conversation on its first turn.
        if conv_cache[l].is_none() {
            let lane = &mut lanes[l];
            let ci = lane.convs[lane.next_conv];
            conv_cache[l] = Some(load(ci)?);
            lane.turn = 0;
            lane.msgs.clear();
            lane.last_end_ms = None;
        }
        let conv = conv_cache[l].as_ref().unwrap();
        let lane = &mut lanes[l];
        let turns = conv["turns"].as_array().unwrap();
        let t = &turns[lane.turn];
        let reset = t["reset_context"].as_bool().unwrap_or(false);
        if let Some(rm) = t["raw_messages"].as_array() {
            if reset {
                lane.msgs.clear();
            }
            lane.msgs.extend(rm.iter().cloned());
        }
        let mut messages = Vec::with_capacity(lane.msgs.len() + 2);
        if let Some(s) = conv["system_message"].as_str() {
            messages.push(json!({"role": "system", "content": s}));
        }
        if let Some(s) = conv["user_context_message"].as_str() {
            messages.push(json!({"role": "user", "content": s}));
        }
        messages.extend(lane.msgs.iter().cloned());
        let mut body = json!({
            "model": t["model"].as_str().unwrap_or("moonshotai/Kimi-K3.1-Pro"),
            "messages": messages,
            "stream": true,
            "max_tokens": t["max_tokens"].as_u64().unwrap_or(16),
        });
        if let Some(tools) = t.get("raw_tools").filter(|v| !v.is_null()) {
            body["tools"] = tools.clone();
        }
        let nmsgs = lane.msgs.len();
        let req: NvCreateChatCompletionRequest = serde_json::from_value(body)?;

        let delay = t["delay"].as_f64().unwrap_or(0.0);
        let api = t["api_time_ms"].as_f64().unwrap_or(0.0);
        let sim_start = lane.clock_ms + delay;
        let gap_s = lane.last_end_ms.map_or(f64::NAN, |e| (sim_start - e) / 1e3);

        // --- the measured path ---
        let t0 = Instant::now();
        let prompt = pre
            .apply_template(&req)?
            .context("template produced no prompt")?;
        let t1 = Instant::now();
        let segs = prompt
            .encode_segments()
            .context("Kimi renderer should produce segments")?;
        let ref_ids = pre.tokenize_rendered_prompt(&prompt)?;
        let t2 = Instant::now();
        let new_ids = new_tok.encode_segments(&segs)?;
        let t3 = Instant::now();

        let equal = ref_ids.token_ids() == new_ids.token_ids();
        let cached = last_cached.load(Ordering::Relaxed);
        if !equal {
            neq += 1;
            let (a, b) = (ref_ids.token_ids(), new_ids.token_ids());
            let first = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
            eprintln!(
                "[MISMATCH] conv={} turn={} len ref={} new={} first_diff={} cached={}",
                ids[lane.convs[lane.next_conv]],
                lane.turn,
                a.len(),
                b.len(),
                first,
                cached
            );
        }
        let isl = ref_ids.token_ids().len();
        n += 1;
        nhit += (cached > 0) as usize;
        tok_total += isl as u64;
        tok_cached += cached;
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        render.push(ms(t1 - t0));
        reft.push(ms(t2 - t1));
        newt.push(ms(t3 - t2));
        isls.push(isl as f64);
        gaps.push(gap_s);
        if let Some(w) = csv.as_mut() {
            writeln!(
                w,
                "{},{},{:.3},{:.3},{},{},{},{},{:.3},{:.3},{:.3},{},{}",
                ids[lane.convs[lane.next_conv]],
                lane.turn,
                sim_start / 1e3,
                gap_s,
                reset as u8,
                nmsgs,
                isl,
                segs.len(),
                ms(t1 - t0),
                ms(t2 - t1),
                ms(t3 - t2),
                cached,
                equal as u8
            )?;
        }
        if n % 500 == 0 {
            let st = new_tok.segment_cache_stats().unwrap();
            peak_mem = peak_mem.max(st.memory_bytes);
            eprintln!(
                "[{n}] wall {:.0}s eq_fail {neq} hit {:.3} tok_cached {:.3} mem {:.0} MB entries {} sim {:.0}s",
                wall.elapsed().as_secs_f64(),
                nhit as f64 / n as f64,
                tok_cached as f64 / tok_total as f64,
                st.memory_bytes as f64 / 1e6,
                st.entries,
                sim_start / 1e3
            );
        }

        // Advance the lane.
        lane.clock_ms = sim_start + api;
        lane.last_end_ms = Some(lane.clock_ms);
        lane.turn += 1;
        if lane.turn >= turns.len() {
            conv_cache[l] = None;
            lane.next_conv += 1;
        }
        if lane.next_conv < lane.convs.len() {
            heap.push(Reverse((lane.clock_ms as u64, l)));
        }
    }

    let st = new_tok.segment_cache_stats().unwrap();
    peak_mem = peak_mem.max(st.memory_bytes);
    let mut rn: Vec<f64> = render.iter().zip(&newt).map(|(a, b)| a + b).collect();
    let mut rr: Vec<f64> = render.iter().zip(&reft).map(|(a, b)| a + b).collect();
    println!(
        "RESULT requests={n} mismatches={neq} hit_req={:.4} cached_tok_share={:.4} isl_p50={:.0} isl_p90={:.0}",
        nhit as f64 / n.max(1) as f64,
        tok_cached as f64 / tok_total.max(1) as f64,
        pct(&mut isls.clone(), 0.5),
        pct(&mut isls.clone(), 0.9)
    );
    println!(
        "RESULT_MS render p50/p90 {:.2}/{:.2} | ref_tok {:.2}/{:.2} | new_tok {:.2}/{:.2} | render+ref {:.2}/{:.2} | render+new {:.2}/{:.2}",
        pct(&mut render.clone(), 0.5),
        pct(&mut render.clone(), 0.9),
        pct(&mut reft.clone(), 0.5),
        pct(&mut reft.clone(), 0.9),
        pct(&mut newt.clone(), 0.5),
        pct(&mut newt.clone(), 0.9),
        pct(&mut rr, 0.5),
        pct(&mut rr.clone(), 0.9),
        pct(&mut rn, 0.5),
        pct(&mut rn.clone(), 0.9)
    );
    println!(
        "RESULT_CACHE peak_mem_MB={:.0} end_mem_MB={:.0} entries={} checkpoints={} superseded={} evicted_lru={} evicted_ttl={} wall_s={:.0}",
        peak_mem as f64 / 1e6,
        st.memory_bytes as f64 / 1e6,
        st.entries,
        st.checkpoints,
        st.superseded,
        st.evicted_lru,
        st.evicted_ttl,
        wall.elapsed().as_secs_f64()
    );
    let mut g: Vec<f64> = gaps.into_iter().filter(|g| g.is_finite()).collect();
    println!(
        "RESULT_GAPS continuation gaps p50/p90/p99 {:.1}/{:.1}/{:.1} s; share<=40s {:.3} <=120s {:.3} <=330s {:.3}",
        pct(&mut g, 0.5),
        pct(&mut g, 0.9),
        pct(&mut g, 0.99),
        g.iter().filter(|x| **x <= 40.0).count() as f64 / g.len().max(1) as f64,
        g.iter().filter(|x| **x <= 120.0).count() as f64 / g.len().max(1) as f64,
        g.iter().filter(|x| **x <= 330.0).count() as f64 / g.len().max(1) as f64
    );
    if neq > 0 {
        anyhow::bail!("{neq} token-id mismatches");
    }
    Ok(())
}
