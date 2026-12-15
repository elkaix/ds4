/* Handshake for streamed DeepSeek V4.1 IQ2_XXS/Q2_K single-token decode layers.
 *
 * The ordinary streamed MoE drains the GPU at every layer (read_early or
 * routed_moe_one readback) so the CPU can read the 6 router expert ids, load
 * misses, and bind them. With the handshake, a single-token decode layer is
 * instead encoded before its routed experts are known:
 *
 *   ... router(l) | copy ids | signal arrival | shared_expert(l) || commit
 *   wait release | addr_iq2_pair_swiglu(l) | addr_q2_sum6(l)     || commit
 *
 * The CPU wakes on arrival (which fires after the 24-byte id copy, before
 * shared_expert finishes), retires command buffers committed before the
 * arrival buffer, loads any missing experts concurrently with shared_expert
 * on the GPU, populates the layer's GPU address table, and signals release.
 * All-hit layers (~74% at 95% expert hit rate) skip the loader entirely.
 *
 * Safety invariants mirror ds4_metal_stream_handshake.inc:
 * - Every cache slab up to the configured budget is pre-allocated and marked
 *   with useResource: on CB2 before CB2 is committed, so no new slab can
 *   appear after encoding.
 * - CB2 begins with waitUntilEvent(release), so it cannot read any slab cache
 *   line before the CPU finishes writing miss payloads and address entries.
 * - On arrival, only command buffers committed BEFORE CB1 are waited/retired
 *   (none waits on release; CB1 touches only locked static weights, never
 *   routed expert slabs). Layer l's released entries are marked inflight with
 *   CB2's sequence so later layers cannot evict them while CB2 runs.
 * - Any unservable condition switches the handshake off for the process with
 *   one diagnostic and falls back cleanly to the ordinary path.
 *
 * Included by ds4_metal.m before ds4_gpu_routed_moe_one_tensor. */

static id<MTLSharedEvent> g_v41_hs_arrival;  /* GPU -> CPU: router ids copied */
static id<MTLSharedEvent> g_v41_hs_release;  /* CPU -> GPU: experts bound */
static uint64_t g_v41_hs_arrival_value;
static uint64_t g_v41_hs_release_value;
static id<MTLBuffer> g_v41_hs_ids;           /* shared 24-byte router id copy */
static const char *g_v41_hs_off;             /* reason handshake switched off */
static struct {
    uint64_t layers;
    double wait_ms;
    double service_ms;
} g_v41_hs_stats;
static struct {
    int active;
    uint32_t n_slots;
    uint64_t arrival;
    uint64_t cb_seq;
    uint64_t prev_seq;
    NSUInteger prev_pending;
} g_v41_hs_armed;

static void dsv41_handshake_report(void) {
    const double n = g_v41_hs_stats.layers ? (double)g_v41_hs_stats.layers : 1.0;
    fprintf(stderr, "ds4: V4.1 decode handshake: %llu layers; per layer: CPU wait for GPU %.3f ms, "
            "service %.3f ms\n",
            (unsigned long long)g_v41_hs_stats.layers,
            g_v41_hs_stats.wait_ms / n,
            g_v41_hs_stats.service_ms / n);
}

static void dsv41_stream_handshake_disarm(void) {
    g_v41_hs_armed.active = 0;
}

static void dsv41_stream_handshake_reset(void) {
    g_v41_hs_arrival = nil;
    g_v41_hs_release = nil;
    g_v41_hs_ids = nil;
    g_v41_hs_off = NULL;
    g_v41_hs_armed.active = 0;
    g_v41_hs_stats.layers = 0;
    g_v41_hs_stats.wait_ms = 0.0;
    g_v41_hs_stats.service_ms = 0.0;
}

static void dsv41_stream_handshake_stats(uint64_t *layers, double *wait_ms, double *service_ms) {
    if (layers) *layers = __atomic_load_n(&g_v41_hs_stats.layers, __ATOMIC_RELAXED);
    if (wait_ms) *wait_ms = g_v41_hs_stats.wait_ms;
    if (service_ms) *service_ms = g_v41_hs_stats.service_ms;
}

static void dsv41_handshake_switch_off(const char *why) {
    if (g_v41_hs_off) return;
    g_v41_hs_off = why;
    fprintf(stderr, "ds4: V4.1 decode handshake off: %s; streamed layers take the ordinary path\n",
            why);
}

/* On by default for IQ2_XXS/Q2_K SSD-streaming decode; DS4_V41_STREAM_HANDSHAKE=0
 * selects the ordinary path for A/B comparison. Diagnostic/ablation envs also
 * fall back to the ordinary path so those tools remain functional. */
int ds4_gpu_dsv41_stream_handshake_enabled(void) {
    if (g_v41_hs_off || !g_ssd_streaming_mode || g_quality_mode || g_tp_split_world != 1u ||
        !ds4_gpu_stream_expert_slab_enabled() ||
        g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline == nil ||
        g_moe_mul_mv_addr_q2_k_sum6_pipeline == nil) {
        return 0;
    }
    if (ds4_gpu_env_bool("DS4_V41_STREAM_HANDSHAKE") == 0) return 0;
    if (getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_EARLY_LOAD") != NULL ||
        getenv("DS4_METAL_DISABLE_IQ2_SELECTED_EXPERT_VIEWS") != NULL ||
        getenv("DS4_METAL_DISABLE_STREAMING_EXPERT_ADDR_TABLE") != NULL ||
        getenv("DS4_METAL_ENABLE_STREAMING_FULL_EXPERT_ADDR_TABLE") != NULL ||
        getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_HIT_VALIDATOR") != NULL ||
        getenv("DS4_METAL_ENABLE_STREAMING_COMPACT_ADDR") != NULL ||
        getenv("DS4_METAL_ENABLE_STREAMING_EXPERT_MASKED_ADDR") != NULL ||
        getenv("DS4_METAL_SELECTED_PROFILE") != NULL ||
        getenv("DS4_METAL_Q4_SELECTED_PROFILE") != NULL ||
        getenv("DS4_METAL_MOE_ONE_STAGE_PROFILE") != NULL ||
        getenv("DS4_MOE_REPLAY_SELECTED_IDS") != NULL) {
        return 0;
    }
    return ds4_gpu_stream_expert_cache_configured_budget() >= 6u;
}

static int dsv41_handshake_ensure_objects(void) {
    if (g_v41_hs_release) return 1;
    if (!g_device) return 0;
    g_v41_hs_arrival = [g_device newSharedEvent];
    g_v41_hs_release = [g_device newSharedEvent];
    g_v41_hs_ids = [g_device newBufferWithLength:DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED * sizeof(int32_t)
                                         options:MTLResourceStorageModeShared];
    if (!g_v41_hs_arrival || !g_v41_hs_release || !g_v41_hs_ids) {
        g_v41_hs_arrival = nil;
        g_v41_hs_release = nil;
        g_v41_hs_ids = nil;
        return 0;
    }
    g_v41_hs_arrival_value = g_v41_hs_arrival.signaledValue;
    g_v41_hs_release_value = g_v41_hs_release.signaledValue;
    static int report_registered;
    if (!report_registered && getenv("DS4_V41_STREAM_HANDSHAKE_PROFILE")) {
        report_registered = 1;
        atexit(dsv41_handshake_report);
    }
    return 1;
}

/* Pre-allocate the remaining expert cache slabs before encoding CB2 so every
 * slab buffer can be declared resident via useResource: on CB2. */
static int dsv41_handshake_reserve_slabs(uint64_t gate_expert_bytes, uint64_t down_expert_bytes) {
    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (budget == 0 || budget > DS4_METAL_STREAM_EXPERT_CACHE_MAX_ENTRIES) return 0;
    uint64_t slot_bytes = gate_expert_bytes * 2ull + down_expert_bytes;
    const uint64_t page = (uint64_t)getpagesize();
    if (page) slot_bytes = round_up_u64(slot_bytes, page);
    if (slot_bytes == 0 || (g_stream_expert_cache_slab_slot_bytes &&
                            g_stream_expert_cache_slab_slot_bytes != slot_bytes)) return 0;
    if (g_stream_expert_cache_slab_total_slots >= budget) return 1;
    if (g_stream_expert_cache_slab_count) {
        const uint32_t last = g_stream_expert_cache_slab_count - 1u;
        while (g_stream_expert_cache_slab_slots_used[last] < g_stream_expert_cache_slab_slot_count[last])
            ds4_gpu_stream_expert_slab_push_free_slot(g_stream_expert_cache_slab_start_slot[last] +
                                                      g_stream_expert_cache_slab_slots_used[last]++);
    }
    while (g_stream_expert_cache_slab_total_slots < budget) {
        if (g_stream_expert_cache_slab_count >= DS4_METAL_STREAM_EXPERT_CACHE_MAX_SLABS) return 0;
        uint64_t slots = ds4_gpu_stream_expert_slab_target_bytes() / slot_bytes;
        if (slots == 0) slots = 1;
        if (slots > budget - g_stream_expert_cache_slab_total_slots)
            slots = budget - g_stream_expert_cache_slab_total_slots;
        id<MTLBuffer> slab = nil;
        for (; slots && !slab; slots /= 2u) {
            if (slots * slot_bytes <= (uint64_t)NSUIntegerMax)
                slab = ds4_gpu_stream_expert_alloc_slab_buffer(slots * slot_bytes, @"ds4_stream_expert_slab");
            if (slab) break;
        }
        if (!slab) return 0;
        const uint32_t i = g_stream_expert_cache_slab_count++;
        g_stream_expert_cache_slabs[i] = slab;
        g_stream_expert_cache_slab_start_slot[i] = g_stream_expert_cache_slab_total_slots;
        g_stream_expert_cache_slab_slot_count[i] = (uint32_t)slots;
        g_stream_expert_cache_slab_slots_used[i] = (uint32_t)slots;
        g_stream_expert_cache_slab_slot_bytes = slot_bytes;
        for (uint32_t k = 0; k < (uint32_t)slots; k++)
            ds4_gpu_stream_expert_slab_push_free_slot(g_stream_expert_cache_slab_total_slots + k);
        g_stream_expert_cache_slab_total_slots += (uint32_t)slots;
    }
    return 1;
}

/* Called right after the router writes `selected`, BEFORE shared_swiglu is
 * encoded into the same command buffer. Signals arrival mid-buffer so the CPU
 * wakes and loads misses while shared_expert executes on the GPU. */
int ds4_gpu_dsv41_stream_handshake_signal(const ds4_gpu_tensor *selected, uint32_t n_expert) {
    g_v41_hs_armed.active = 0;
    if (!selected || n_expert == 0 || n_expert > DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED ||
        !g_batch_cb || !ds4_gpu_dsv41_stream_handshake_enabled() ||
        g_routed_moe_selected_override_n != 0) {
        return 0;
    }
    if (!dsv41_handshake_ensure_objects()) return 0;
    id<MTLBuffer> selected_buf = ds4_gpu_tensor_buffer(selected);
    if (!selected_buf) return 0;

    ds4_gpu_close_batch_encoder();
    id<MTLBlitCommandEncoder> blit = [g_batch_cb blitCommandEncoder];
    [blit copyFromBuffer:selected_buf sourceOffset:ds4_gpu_tensor_offset(selected)
                toBuffer:g_v41_hs_ids destinationOffset:0 size:(NSUInteger)n_expert * sizeof(int32_t)];
    [blit endEncoding];
    const uint64_t arrival = ++g_v41_hs_arrival_value;
    [g_batch_cb encodeSignalEvent:g_v41_hs_arrival value:arrival];
    g_batch_has_work = YES;

    g_v41_hs_armed.active = 1;
    g_v41_hs_armed.n_slots = n_expert;
    g_v41_hs_armed.arrival = arrival;
    g_v41_hs_armed.cb_seq = g_stream_expert_cache_batch_seq;
    g_v41_hs_armed.prev_seq = g_stream_expert_cache_pending_max_seq;
    g_v41_hs_armed.prev_pending = [g_pending_cbs count];
    return 1;
}

static int dsv41_handshake_service(
        const ds4_gpu_stream_expert_table *t, uint32_t n_slots,
        uint64_t arrival, uint64_t retire_seq, NSUInteger n_retire_pending,
        ds4_gpu_stream_expert_cache_entry **entry, uint32_t *n_entries) {
    const double t0 = ds4_gpu_now_ms();
    int ok = [g_v41_hs_arrival waitUntilSignaledValue:arrival timeoutMS:60000];
    const double t1 = ds4_gpu_now_ms();
    g_v41_hs_stats.wait_ms += t1 - t0;
    if (!ok) fprintf(stderr, "ds4: timeout waiting for the V4.1 router's expert ids\n");
    if (ok) {
        if (n_retire_pending > [g_pending_cbs count]) n_retire_pending = [g_pending_cbs count];
        for (NSUInteger i = 0; i < n_retire_pending; i++) {
            id<MTLCommandBuffer> cb = g_pending_cbs[i];
            if (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError)
                [cb waitUntilCompleted];
        }
        if (retire_seq > g_stream_expert_cache_done_seq) g_stream_expert_cache_done_seq = retire_seq;
    }

    const int32_t *ids = (const int32_t *)[g_v41_hs_ids contents];
    int32_t unique[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t n_unique = 0;
    uint32_t resident_mask = 0;
    uint32_t missing_mask = 0;
    for (uint32_t i = 0; ok && i < n_slots; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= t->n_total_expert) {
            ok = 0;
            break;
        }
        int dup = 0;
        for (uint32_t j = 0; j < n_unique; j++) {
            if (unique[j] == ids[i]) { dup = 1; break; }
        }
        if (!dup) unique[n_unique++] = ids[i];
    }
    if (ok) {
        ds4_gpu_stream_expert_cache_note_selected_hotness(t->layer, ids, n_slots);
        ok = ds4_gpu_moe_selected_trace_record(ids, n_slots) &&
             ds4_gpu_moe_selected_hotlist_record(t->layer, ids, n_slots, t->n_total_expert);
    }
    for (uint32_t i = 0; ok && i < n_slots; i++) {
        const uint64_t eid = (uint64_t)(uint32_t)ids[i];
        const uint64_t gate_rel = eid * t->gate_expert_bytes;
        const uint64_t down_rel = eid * t->down_expert_bytes;
        ds4_gpu_stream_expert_cache_entry *e = ds4_gpu_stream_expert_cache_peek(
                t->model_map, t->model_size, t->layer, (uint32_t)ids[i],
                t->n_total_expert, n_slots,
                t->gate_offset + gate_rel, t->up_offset + gate_rel, t->down_offset + down_rel,
                t->gate_expert_bytes, t->down_expert_bytes);
        if (e) resident_mask |= 1u << i;
        else missing_mask |= 1u << i;
    }
    if (ok && missing_mask != 0) {
        ds4_gpu_stream_expert_pending_load_clear();
        ok = ds4_gpu_stream_expert_cache_begin_selected_load(t, unique, n_unique) &&
             ds4_gpu_stream_expert_pending_load_finish(NULL);
    }
    for (uint32_t i = 0; ok && i < n_unique; i++) {
        const uint32_t e = (uint32_t)unique[i];
        entry[i] = &g_stream_expert_cache[t->layer][e];
        if (entry[i]->valid && !entry[i]->slab_backed)
            dsv41_handshake_switch_off("an expert was loaded into an explicit buffer the kernels cannot see");
        ok = entry[i]->valid && entry[i]->slab_backed &&
             ds4_gpu_stream_expert_cache_set_addr_slot_raw(t->layer, e,
                 entry[i]->gate_buffer, entry[i]->gate_inner,
                 entry[i]->up_buffer, entry[i]->up_inner,
                 entry[i]->down_buffer, entry[i]->down_inner);
    }
    if (ok && missing_mask != 0) {
        ds4_gpu_stream_expert_cache_prune_layer(t->layer, t->n_total_expert, n_slots, unique, n_unique);
        ds4_gpu_stream_expert_cache_prune_global(t->layer, unique, n_unique);
    }
    *n_entries = ok ? n_unique : 0;
    g_v41_hs_release.signaledValue = g_v41_hs_release_value;
    if (!ok) {
        (void)ds4_gpu_synchronize();
        ds4_gpu_stream_expert_cache_clear_layer(t->layer);
    }
    const double service_ms = ds4_gpu_now_ms() - t1;
    g_v41_hs_stats.service_ms += service_ms;
    if (ds4_gpu_stream_expert_timing_summary_enabled()) {
        ds4_gpu_stream_expert_timing_note_cache_class(resident_mask, missing_mask);
        ds4_gpu_stream_expert_timing_note_selected(t1 - t0, 0.0, service_ms);
    }
    return ok;
}

/* Encodes one streamed single-token V4.1 IQ2_XXS/Q2_K MoE layer with the
 * handshake. Returns 0 when the layer does not qualify (ordinary path runs),
 * else 1 with *ok set as the ordinary path would set it. */
static int dsv41_stream_handshake_layer(
        int *ok,
        const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_mul_mv_id_args *gate_args,
        const ds4_gpu_mul_mv_id_args *down_args,
        uint32_t expert_mid_dim,
        float clamp,
        NSUInteger gate_smem,
        NSUInteger down_smem,
        const ds4_gpu_tensor *x,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *out,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_expert) {
    const int pre_armed = g_v41_hs_armed.active &&
                          g_v41_hs_armed.cb_seq == g_stream_expert_cache_batch_seq &&
                          g_v41_hs_armed.n_slots == n_expert;
    const uint64_t armed_arrival = g_v41_hs_armed.arrival;
    const uint64_t armed_prev_seq = g_v41_hs_armed.prev_seq;
    const NSUInteger armed_prev_pending = g_v41_hs_armed.prev_pending;
    g_v41_hs_armed.active = 0;

    const uint32_t budget = ds4_gpu_stream_expert_cache_configured_budget();
    if (!g_batch_cb || !ds4_gpu_dsv41_stream_handshake_enabled() ||
        n_expert != 6u || table->n_total_expert == 0 || table->n_total_expert > 384u ||
        g_routed_moe_selected_override_n != 0 || g_parallel_q8_pending ||
        !ds4_gpu_stream_expert_cache_note_expert_size(table->gate_expert_bytes, table->down_expert_bytes) ||
        budget < n_expert ||
        ds4_gpu_stream_expert_cache_effective_cap(table->layer, table->n_total_expert, n_expert) == 0) {
        return 0;
    }
    if (g_stream_expert_cache_slab_total_slots < budget &&
        !dsv41_handshake_reserve_slabs(table->gate_expert_bytes, table->down_expert_bytes)) {
        dsv41_handshake_switch_off("the expert cache budget's slabs could not be allocated");
        return 0;
    }
    if (g_stream_expert_cache_slab_count == 0) return 0;
    {
        const uint32_t last = g_stream_expert_cache_slab_count - 1u;
        const uint64_t slots = (uint64_t)g_stream_expert_cache_free_slot_count +
            g_stream_expert_cache_slab_slot_count[last] - g_stream_expert_cache_slab_slots_used[last] +
            g_stream_expert_cache_entry_count +
            (g_stream_expert_pending_load.active ? g_stream_expert_pending_load.n_loads : 0u);
        if (slots < budget) {
            dsv41_handshake_switch_off("the expert cache lost slab slots");
            return 0;
        }
    }
    if (!dsv41_handshake_ensure_objects()) return 0;
    if (!ds4_gpu_stream_expert_cache_ensure_addr_buffers(table->layer)) {
        *ok = 0;
        return 1;
    }

    uint64_t arrival = armed_arrival;
    uint64_t retire_seq = armed_prev_seq;
    NSUInteger n_retire_pending = armed_prev_pending;
    if (!pre_armed) {
        ds4_gpu_close_batch_encoder();
        id<MTLBlitCommandEncoder> blit = [g_batch_cb blitCommandEncoder];
        [blit copyFromBuffer:ds4_gpu_tensor_buffer(selected) sourceOffset:ds4_gpu_tensor_offset(selected)
                    toBuffer:g_v41_hs_ids destinationOffset:0 size:(NSUInteger)n_expert * sizeof(int32_t)];
        [blit endEncoding];
        arrival = ++g_v41_hs_arrival_value;
        [g_batch_cb encodeSignalEvent:g_v41_hs_arrival value:arrival];
        g_batch_has_work = YES;
        retire_seq = g_stream_expert_cache_batch_seq;
    }

    ds4_gpu_stream_expert_cache_entry *entries[DS4_METAL_STREAM_EXPERT_CACHE_MAX_SELECTED];
    uint32_t n_entries = 0;
    uint64_t experts_seq = 0;
    *ok = ds4_gpu_flush_commands();
    if (*ok) {
        if (!pre_armed) n_retire_pending = [g_pending_cbs count];
        [g_batch_cb encodeWaitForEvent:g_v41_hs_release value:++g_v41_hs_release_value];
        g_batch_has_work = YES;
        __atomic_add_fetch(&g_v41_hs_stats.layers, 1u, __ATOMIC_RELAXED);

        const ds4_gpu_dsv4_moe_swiglu_weight_args act_args = {
            .width = expert_mid_dim,
            .rows = n_expert,
            .gate_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
            .up_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
            .mid_row_stride = (uint64_t)expert_mid_dim * sizeof(float),
            .weight_stride = sizeof(float),
            .write_clamped = 0,
            .clamp_value = clamp,
        };
        id<MTLBuffer> gate_addrs = g_stream_expert_cache_gate_addr_buffers[table->layer];
        id<MTLBuffer> up_addrs = g_stream_expert_cache_up_addr_buffers[table->layer];
        id<MTLBuffer> down_addrs = g_stream_expert_cache_down_addr_buffers[table->layer];

        const NSUInteger gate_rpg = (NSUInteger)gate_args->nr0 * 2u;
        const NSUInteger gate_groups = ((NSUInteger)gate_args->ne01 + gate_rpg - 1u) / gate_rpg;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
        [enc setComputePipelineState:g_moe_mul_mv_addr_iq2_xxs_pair_swiglu_pipeline];
        [enc setBytes:gate_args length:sizeof(*gate_args) atIndex:0];
        [enc setBytes:&act_args length:sizeof(act_args)  atIndex:1];
        [enc setBuffer:gate_addrs offset:0 atIndex:2];
        [enc setBuffer:up_addrs   offset:0 atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(x)        offset:ds4_gpu_tensor_offset(x)        atIndex:4];
        [enc setBuffer:ds4_gpu_tensor_buffer(gate)     offset:ds4_gpu_tensor_offset(gate)     atIndex:5];
        [enc setBuffer:ds4_gpu_tensor_buffer(up)       offset:ds4_gpu_tensor_offset(up)       atIndex:6];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid)      offset:ds4_gpu_tensor_offset(mid)      atIndex:7];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:8];
        [enc setBuffer:ds4_gpu_tensor_buffer(weights)  offset:ds4_gpu_tensor_offset(weights)  atIndex:9];
        for (uint32_t s = 0; s < g_stream_expert_cache_slab_count; s++)
            [enc useResource:g_stream_expert_cache_slabs[s] usage:MTLResourceUsageRead];
        if (gate_smem != 0) [enc setThreadgroupMemoryLength:gate_smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(gate_groups, 1, n_expert)
            threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        ds4_gpu_end_compute_encoder(g_batch_cb, enc);

        const NSUInteger down_rpg = (NSUInteger)down_args->nr0 * 2u;
        const NSUInteger down_groups = ((NSUInteger)down_args->ne01 + down_rpg - 1u) / down_rpg;
        enc = ds4_gpu_compute_encoder(g_batch_cb);
        [enc setComputePipelineState:g_moe_mul_mv_addr_q2_k_sum6_pipeline];
        [enc setBytes:down_args length:sizeof(*down_args) atIndex:0];
        [enc setBuffer:down_addrs offset:0 atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(mid)      offset:ds4_gpu_tensor_offset(mid)      atIndex:2];
        [enc setBuffer:ds4_gpu_tensor_buffer(out)      offset:ds4_gpu_tensor_offset(out)      atIndex:3];
        [enc setBuffer:ds4_gpu_tensor_buffer(selected) offset:ds4_gpu_tensor_offset(selected) atIndex:4];
        for (uint32_t s = 0; s < g_stream_expert_cache_slab_count; s++)
            [enc useResource:g_stream_expert_cache_slabs[s] usage:MTLResourceUsageRead];
        if (down_smem != 0) [enc setThreadgroupMemoryLength:down_smem atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(down_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
        ds4_gpu_end_compute_encoder(g_batch_cb, enc);

        experts_seq = g_stream_expert_cache_batch_seq;
        ds4_gpu_parallel_ffn_reset_state(YES);
        ds4_gpu_commit_batch_commands();
    }
    if (*ok && !dsv41_handshake_service(table, n_expert, arrival, retire_seq, n_retire_pending,
                                        entries, &n_entries)) {
        *ok = 0;
    }
    if (!g_batch_cb && !ds4_gpu_begin_commands()) *ok = 0;
    for (uint32_t i = 0; *ok && i < n_entries; i++) entries[i]->inflight_seq = experts_seq;
    return 1;
}
