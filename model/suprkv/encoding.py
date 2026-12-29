"""Reusable materializations of the resident, compressed video prefix."""
import torch
import weakref

from .attention import EncodeLayer, EncodingKV
from .packed_attention import HeadwiseRotaryCache
from .encoding_attention import EncodingSegments, CachedLayerEncodingPlan
from .rotary import mrope_section_of, rotate_at


def _part_nbytes(part):
    total = 0
    for t in part:
        if t is not None:
            total += t.untyped_storage().nbytes()
    return total


class EncodingPrefix:
    def __init__(self):
        self.entries = {}
        self.working_bytes = 0
        self._by_frame = {}
        self._dirty = set()
        self._frames = None
        # Stashed unchanged per-head tensors across budget-only mixed-precision updates:
        # key=(frame_id, layer) -> (head_gens: tuple[int, ...], parts_by_head: dict[int, tuple], total_bytes: int)
        self._stashed = {}
        self._stashed_by_frame = {}
        self._sink_cache = None  # (id(sink), tuple[tuple[(sk_h, sv_h), ...], ...])
        self._cache_ref = None
        # Incremental per-(layer, head) ordered maps: dict[fid, (k, v)] and cached raw copy metadata
        # (kp, vp, n, kt, kd, vt, vd) for O(1) CachedLayerEncodingPlan assembly.
        self._lh_maps: list[list[dict]] = []
        self._lh_meta: list[list[dict]] = []
        self._layer_seg_dirty: list[bool] = []
        self._layer_seg_cache: list[object] = []
        self._lh_noncompact: set[int] = set()  # frame_ids whose entries are non-compact
        self._lh_last_fid = -1
        self._lh_needs_sort = False
        # 1D RoPE encoding-view rollover state: keeps encoding attention within
        # max_position_embeddings without mutating persistent cache rope_start.
        self._enc_rebased = False
        self._enc_anchor_fid = 0
        self._enc_anchor_pos = 0
        self._enc_plan_mode = None  # None | 'frame' | 'head'
        self._enc_frame_deltas: dict[int, int] = {}
        self._enc_head_plan: dict[tuple[int, int, int], tuple[str, int]] = {}

    def _reset_materialized(self):
        self._dirty.clear()
        self._by_frame.clear()
        self.entries.clear()
        self._stashed.clear()
        self._stashed_by_frame.clear()
        self._lh_maps.clear()
        self._lh_meta.clear()
        self._layer_seg_dirty.clear()
        self._layer_seg_cache.clear()
        self._lh_noncompact.clear()
        self._lh_last_fid = -1
        self._lh_needs_sort = False
        self.working_bytes = 0

    def _reset_encoding_epoch(self):
        self._enc_rebased = False
        self._enc_anchor_fid = 0
        self._enc_anchor_pos = 0
        self._enc_plan_mode = None
        self._enc_frame_deltas.clear()
        self._enc_head_plan.clear()

    def clear(self):
        frames = self._frames() if self._frames is not None else None
        if frames is not None:
            frames.unwatch(self._changed)
        self._frames = None
        self._cache_ref = None
        self._sink_cache = None
        self._reset_materialized()
        self._reset_encoding_epoch()

    def _lh_remove_frame(self, frame_id):
        self._lh_noncompact.discard(frame_id)
        for l_idx, layer_maps in enumerate(self._lh_maps):
            meta_maps = self._lh_meta[l_idx]
            changed = False
            for h, hmap in enumerate(layer_maps):
                if hmap.pop(frame_id, None) is not None:
                    meta_maps[h].pop(frame_id, None)
                    changed = True
            if changed:
                self._layer_seg_dirty[l_idx] = True

    def _lh_ensure_shape(self, layer, num_heads):
        while len(self._lh_maps) <= layer:
            self._lh_maps.append([{} for _ in range(num_heads)])
            self._lh_meta.append([{} for _ in range(num_heads)])
            self._layer_seg_dirty.append(True)
            self._layer_seg_cache.append(None)
        if len(self._lh_maps[layer]) < num_heads:
            extra = num_heads - len(self._lh_maps[layer])
            self._lh_maps[layer].extend({} for _ in range(extra))
            self._lh_meta[layer].extend({} for _ in range(extra))
            self._layer_seg_dirty[layer] = True

    def _lh_update(self, frame_id, layer, entry, parts):
        num_heads = entry.heads
        self._lh_ensure_shape(layer, num_heads)
        layer_maps = self._lh_maps[layer]
        meta_maps = self._lh_meta[layer]
        is_new_fid = frame_id not in layer_maps[0] and all(frame_id not in m for m in layer_maps)
        if is_new_fid:
            if frame_id < self._lh_last_fid:
                self._lh_needs_sort = True
            elif frame_id > self._lh_last_fid:
                self._lh_last_fid = frame_id
        changed = False
        if entry.high_offsets is None:
            self._lh_noncompact.add(frame_id)
            k, v, _ = parts[0]
            n = k.shape[1]
            if n > 0:
                for h in range(num_heads):
                    kh, vh = k[h:h+1], v[h:h+1]
                    layer_maps[h][frame_id] = (kh, vh)
                    meta_maps[h][frame_id] = (
                        kh.data_ptr(), vh.data_ptr(), n,
                        kh.stride(-2), kh.stride(-1), vh.stride(-2), vh.stride(-1),
                    )
                changed = True
            else:
                for h in range(num_heads):
                    if layer_maps[h].pop(frame_id, None) is not None:
                        meta_maps[h].pop(frame_id, None)
                        changed = True
        else:
            self._lh_noncompact.discard(frame_id)
            for h in range(num_heads):
                k, v, _ = parts[h]
                n = k.shape[1]
                if n > 0:
                    prev = layer_maps[h].get(frame_id)
                    if prev is None or prev[0] is not k or prev[1] is not v:
                        layer_maps[h][frame_id] = (k, v)
                        meta_maps[h][frame_id] = (
                            k.data_ptr(), v.data_ptr(), n,
                            k.stride(-2), k.stride(-1), v.stride(-2), v.stride(-1),
                        )
                        changed = True
                else:
                    if layer_maps[h].pop(frame_id, None) is not None:
                        meta_maps[h].pop(frame_id, None)
                        changed = True
        if changed:
            self._layer_seg_dirty[layer] = True

    def _drop_stashed(self, key):
        st = self._stashed.pop(key, None)
        if st is not None:
            self.working_bytes -= st[2]
            fset = self._stashed_by_frame.get(key[0])
            if fset is not None:
                fset.discard(key)
                if not fset:
                    del self._stashed_by_frame[key[0]]

    def _drop_stashed_frame(self, frame_id):
        fset = self._stashed_by_frame.pop(frame_id, None)
        if fset:
            for key in fset:
                st = self._stashed.pop(key, None)
                if st is not None:
                    self.working_bytes -= st[2]

    def _changed(self, mapping, key, previous, value):
        if previous is None or value is None or previous.layers is not value.layers:
            self._dirty.add(key)

    def prune(self, frames):
        # Compare immutable layer payloads, not Frame identities: QA can update
        # hit counts without changing KV. Removed/offloaded frames are excluded.
        bound = self._frames() if self._frames is not None else None
        if not hasattr(frames, 'watch'):
            if bound is not None:
                bound.unwatch(self._changed)
            self._frames = None
            self._cache_ref = None
            self._dirty.clear()
            dirty = tuple(set(self._by_frame) | set(self._stashed_by_frame))
        elif bound is not frames:
            if bound is not None:
                bound.unwatch(self._changed)
            self._frames = weakref.ref(frames)
            frames.watch(self._changed)
            dirty = tuple(set(self._by_frame) | set(self._stashed_by_frame))
            self._dirty.clear()
            self._reset_encoding_epoch()
        else:
            dirty, self._dirty = self._dirty, set()
        cache = self._cache_ref() if self._cache_ref is not None else None
        head_gens = None if cache is None else cache._head_gen
        for frame_id in dirty:
            frame = frames.get(frame_id)
            if frame is None:
                self._drop_stashed_frame(frame_id)
                self._lh_remove_frame(frame_id)
            by_f = self._by_frame.get(frame_id)
            if by_f:
                for key in tuple(by_f):
                    entry, parts, size, old_gens = self.entries[key]
                    if frame is None or frame.layers[key[1]] is not entry:
                        del self.entries[key]
                        by_f.remove(key)
                        self.working_bytes -= size
                        self._drop_stashed(key)
                        if (frame is not None and head_gens is not None and old_gens is not None
                                and entry.high_offsets is not None and frame.layers[key[1]].high_offsets is not None):
                            cur_gens = head_gens.get(key)
                            if cur_gens is not None and len(cur_gens) == len(old_gens) == len(parts):
                                kept = {}
                                kept_bytes = 0
                                for h, (og, cg) in enumerate(zip(old_gens, cur_gens)):
                                    if og == cg and og > 0:
                                        p = parts[h]
                                        kept[h] = p
                                        kept_bytes += _part_nbytes(p)
                                if kept:
                                    self._stashed[key] = (tuple(cur_gens), kept, kept_bytes)
                                    self._stashed_by_frame.setdefault(frame_id, set()).add(key)
                                    self.working_bytes += kept_bytes
                if not by_f:
                    del self._by_frame[frame_id]
            elif frame is not None and frame_id in self._stashed_by_frame:
                for key in tuple(self._stashed_by_frame.get(frame_id, ())):
                    st = self._stashed.get(key)
                    if st is None:
                        continue
                    cur_gens = None if head_gens is None else head_gens.get(key)
                    if cur_gens is None or len(cur_gens) != len(st[0]):
                        self._drop_stashed(key)
                        continue
                    old_g, kept, old_bytes = st
                    new_kept = {}
                    new_bytes = 0
                    for h, p in kept.items():
                        if old_g[h] == cur_gens[h] and cur_gens[h] > 0:
                            new_kept[h] = p
                            new_bytes += _part_nbytes(p)
                    self.working_bytes += new_bytes - old_bytes
                    if new_kept:
                        self._stashed[key] = (tuple(cur_gens), new_kept, new_bytes)
                    else:
                        self._stashed.pop(key, None)
                        fset = self._stashed_by_frame.get(frame_id)
                        if fset is not None:
                            fset.discard(key)
                            if not fset:
                                del self._stashed_by_frame[frame_id]

    def _current_gens(self, cache, fid, layer, entry):
        if cache is None or entry.high_offsets is None:
            return None
        return tuple(cache._ensure_head_gen(fid, layer, entry.heads))

    def _enc_head_spec(self, frame, layer, head, frame_tokens):
        """Return epoch placement spec for one (frame, layer, head): ('scalar', delta), ('compact', start), or None."""
        if not self._enc_rebased:
            return ('scalar', 0)
        fid = frame.frame_id
        if fid >= self._enc_anchor_fid:
            target_start = self._enc_anchor_pos + (fid - self._enc_anchor_fid) * frame_tokens
            return ('scalar', target_start - frame.rope_start)
        if self._enc_plan_mode == 'frame':
            delta = self._enc_frame_deltas.get(fid)
            return None if delta is None else ('scalar', delta)
        return self._enc_head_plan.get((fid, layer, head))

    def _rotate_part(self, frame, k, v, ids, spec, position_bias):
        if spec is None:
            empty_k = torch.empty((*k.shape[:-2], 0, k.shape[-1]), dtype=k.dtype, device=k.device)
            empty_v = torch.empty((*v.shape[:-2], 0, v.shape[-1]), dtype=v.dtype, device=v.device)
            return (empty_k, empty_v, None)
        kind, value = spec
        if kind == 'scalar':
            if value == 0 or k.shape[1] == 0:
                return (k, v, ids)
            delta = torch.tensor(value, dtype=torch.long, device=k.device)
            return (rotate_at(k, delta, position_bias), v, ids)
        # Compact surviving-token placement: token j sits at target_start + j.
        n = k.shape[1]
        if n == 0:
            return (k, v, ids)
        target = torch.arange(value, value + n, dtype=torch.long, device=k.device)
        delta = target - (ids.long() + frame.rope_start)
        return (rotate_at(k, delta, position_bias), v, ids)

    def _apply_enc_rotation(self, frame, layer, entry, parts, position_bias, frame_tokens):
        if not self._enc_rebased or position_bias is None:
            return parts
        if entry.high_offsets is None:
            k, v, ids = parts[0]
            spec = self._enc_head_spec(frame, layer, 0, frame_tokens)
            return (self._rotate_part(frame, k, v, ids, spec, position_bias),)
        out = []
        for h, (k, v, ids) in enumerate(parts):
            spec = self._enc_head_spec(frame, layer, h, frame_tokens)
            out.append(self._rotate_part(frame, k, v, ids, spec, position_bias))
        return tuple(out)

    def _rebase_encoding_epoch(self, cache, frames, sink_len, frame_tokens, max_position_embeddings):
        """Compact resident 1D RoPE encoding view into [sink_len, max_position_embeddings - frame_tokens)."""
        max_hist = max_position_embeddings - sink_len - frame_tokens
        if max_hist < 0:
            return
        self._reset_materialized()
        self._enc_frame_deltas.clear()
        self._enc_head_plan.clear()
        self._enc_rebased = True
        self._enc_anchor_fid = cache.next_id

        if not frames or max_hist == 0:
            self._enc_plan_mode = 'frame'
            self._enc_anchor_pos = sink_len
            return

        tier1_headroom = min(16 * frame_tokens, max_hist // 4)
        tier1_cap = max_hist - tier1_headroom
        total_full = sum(max(1, f.token_count) for f in frames)
        if total_full <= tier1_cap:
            cursor = sink_len
            for f in frames:
                self._enc_frame_deltas[f.frame_id] = cursor - f.rope_start
                cursor += max(1, f.token_count)
            self._enc_plan_mode = 'frame'
            self._enc_anchor_pos = cursor
            return

        tier2_headroom = min(8 * frame_tokens, max_hist // 4)
        target_cap = max(0, max_hist - tier2_headroom)
        num_layers = len(cache.sink)
        # Keep the newest resident frames whose surviving tokens fit within target_cap,
        # right-aligned against enc_anchor_pos so recent frames stay contiguous with the incoming frame.
        # Scan reversed(frames) once per layer across all heads, skipping 0-bit empty layers.
        selected_by_lh: list[list[list[tuple[object, bool, int]]]] = []
        max_used = 0
        rev_frames = list(reversed(frames))
        for layer in range(num_layers):
            num_heads = cache.sink[layer][0].shape[0]
            chosen_per_h = [[] for _ in range(num_heads)]
            used_per_h = [0] * num_heads
            active_heads = list(range(num_heads))
            for f in rev_frames:
                if not active_heads:
                    break
                entry = f.layers[layer]
                has_low = bool(entry.low_indices.numel())
                if not has_low and f.closed and entry.bits == 0:
                    continue
                keep_full_slot = has_low or not f.closed
                if keep_full_slot:
                    need_full = max(1, f.token_count)
                    next_active = []
                    for h in active_heads:
                        u = used_per_h[h]
                        if u + need_full <= target_cap:
                            chosen_per_h[h].append((f, True, need_full))
                            used_per_h[h] = u + need_full
                            next_active.append(h)
                    active_heads = next_active
                else:
                    offs = entry.high_offsets
                    if offs is not None:
                        next_active = []
                        for h in active_heads:
                            need = offs[h + 1] - offs[h]
                            if need <= 0:
                                next_active.append(h)
                                continue
                            u = used_per_h[h]
                            if u + need <= target_cap:
                                chosen_per_h[h].append((f, False, need))
                                used_per_h[h] = u + need
                                next_active.append(h)
                        active_heads = next_active
                    else:
                        need = entry.high_indices.numel()
                        if need > 0:
                            next_active = []
                            for h in active_heads:
                                u = used_per_h[h]
                                if u + need <= target_cap:
                                    chosen_per_h[h].append((f, False, need))
                                    used_per_h[h] = u + need
                                    next_active.append(h)
                            active_heads = next_active
            selected_by_lh.append(chosen_per_h)
            layer_max = max(used_per_h, default=0)
            if layer_max > max_used:
                max_used = layer_max

        anchor_pos = sink_len + max_used
        head_plan = self._enc_head_plan
        for layer, layer_sel in enumerate(selected_by_lh):
            for h, chosen in enumerate(layer_sel):
                pos = anchor_pos
                for f, has_low, need in chosen:
                    pos -= need
                    if has_low:
                        head_plan[(f.frame_id, layer, h)] = ('scalar', pos - f.rope_start)
                    else:
                        head_plan[(f.frame_id, layer, h)] = ('compact', pos)
        self._enc_plan_mode = 'head'
        self._enc_anchor_pos = anchor_pos

    def _materialize(self, frame, layer, cache=None, *, position_bias=None, frame_tokens=0):
        key = (frame.frame_id, layer)
        entry = frame.layers[layer]
        cached = self.entries.get(key)
        if cached is not None and cached[0] is entry:
            return cached[1]
        self._drop_stashed(key)
        if entry.high_offsets is None:
            if entry.bits == 16 and not entry.low_indices.numel():
                # Full frames already own suitable dense tensors. Do not copy.
                parts = ((entry.high_k, entry.high_v, entry.high_indices),)
                parts = self._apply_enc_rotation(frame, layer, entry, parts, position_bias, frame_tokens)
                size = 0 if parts[0][0] is entry.high_k else (
                    parts[0][0].untyped_storage().nbytes() if parts[0][0].numel() else 0)
            else:
                parts = (entry.materialize(),)
                parts = self._apply_enc_rotation(frame, layer, entry, parts, position_bias, frame_tokens)
                size = _part_nbytes(parts[0])
        else:
            parts = tuple(entry.materialize_head(h) for h in range(entry.heads))
            parts = self._apply_enc_rotation(frame, layer, entry, parts, position_bias, frame_tokens)
            size = sum(_part_nbytes(part) for part in parts)
        gens = self._current_gens(cache, frame.frame_id, layer, entry)
        self._install(frame, layer, parts, size, gens)
        return parts

    def _install(self, frame, layer, parts, size, gens=None):
        key = (frame.frame_id, layer)
        entry = frame.layers[layer]
        cached = self.entries.get(key)
        if cached is not None:
            self.working_bytes -= cached[2]
        self.entries[key] = (entry, parts, size, gens)
        self._by_frame.setdefault(frame.frame_id, set()).add(key)
        self.working_bytes += size
        self._lh_update(frame.frame_id, layer, entry, parts)

    def _prepare(self, frames, cache=None, *, position_bias=None, frame_tokens=0):
        from .prefix_batch import supported, materialize_many
        head_gens = None if cache is None else cache._head_gen
        pending = []
        pending_subsets = []
        pending_reused = []
        pending_rot_specs = []
        entries_dict = self.entries
        by_frame = self._by_frame
        rebased = self._enc_rebased
        can_fused_rot = (
            rebased and position_bias is not None and mrope_section_of(position_bias) is None
            and hasattr(position_bias, 'inv_freq') and position_bias.inv_freq.ndim == 1
        )
        need_indices = rebased and self._enc_plan_mode == 'head' and not can_fused_rot

        def _encode_rot_spec(frame, spec):
            if spec is None:
                return (0, 0)
            kind, val = spec
            if kind == 'scalar':
                return (0, 0) if val == 0 else (1, int(val))
            return (2, int(val) - int(frame.rope_start))

        for frame in frames:
            fid = frame.frame_id
            layers = frame.layers
            f_cached = by_frame.get(fid)
            if f_cached is not None and len(f_cached) == len(layers):
                continue
            for layer, entry in enumerate(layers):
                key = (fid, layer)
                if key in entries_dict:
                    continue
                if rebased:
                    if entry.high_offsets is None:
                        if self._enc_head_spec(frame, layer, 0, frame_tokens) is None:
                            dim = entry.representative.shape[-1]
                            empty = torch.empty((entry.heads, 0, dim), dtype=entry.dtype,
                                                device=entry.high_indices.device)
                            gens = self._current_gens(cache, fid, layer, entry)
                            self._install(frame, layer, ((empty, empty, None),), 0, gens)
                            continue
                    else:
                        if all(self._enc_head_spec(frame, layer, h, frame_tokens) is None for h in range(entry.heads)):
                            dim = entry.representative.shape[-1]
                            empty = torch.empty((1, 0, dim), dtype=entry.dtype,
                                                device=entry.high_indices.device)
                            gens = self._current_gens(cache, fid, layer, entry)
                            self._install(frame, layer, tuple((empty, empty, None) for _ in range(entry.heads)),
                                          0, gens)
                            continue
                is_zero_copy_full = (entry.high_offsets is None and entry.bits == 16
                                     and not entry.low_indices.numel())
                if is_zero_copy_full and rebased and can_fused_rot:
                    spec0 = self._enc_head_spec(frame, layer, 0, frame_tokens)
                    needs_rot_full = spec0 is not None and not (spec0[0] == 'scalar' and spec0[1] == 0)
                else:
                    needs_rot_full = False
                if supported(entry) and (not is_zero_copy_full or needs_rot_full):
                    st = self._stashed.get(key)
                    reused = None
                    subset = None
                    if st is not None and entry.high_offsets is not None:
                        cur_gens = None if head_gens is None else head_gens.get(key)
                        if cur_gens is not None and len(cur_gens) == len(st[0]):
                            reused = {h: p for h, p in st[1].items() if st[0][h] == cur_gens[h] and cur_gens[h] > 0}
                            if reused:
                                subset = {h for h in range(entry.heads) if h not in reused}
                        self._drop_stashed(key)
                    elif st is not None:
                        self._drop_stashed(key)
                    if reused and not subset:
                        parts = tuple(reused[h] for h in range(entry.heads))
                        size = sum(_part_nbytes(p) for p in parts)
                        gens = self._current_gens(cache, fid, layer, entry)
                        self._install(frame, layer, parts, size, gens)
                    else:
                        if rebased and entry.high_offsets is not None:
                            active = {h for h in range(entry.heads)
                                      if (reused is None or h not in reused)
                                      and self._enc_head_spec(frame, layer, h, frame_tokens) is not None}
                            subset = active
                        if can_fused_rot:
                            if entry.high_offsets is None:
                                rspec = (_encode_rot_spec(frame, self._enc_head_spec(frame, layer, 0, frame_tokens)),)
                            else:
                                rspec = tuple(
                                    _encode_rot_spec(frame, self._enc_head_spec(frame, layer, h, frame_tokens))
                                    for h in range(entry.heads)
                                )
                            pending_rot_specs.append(rspec)
                        pending.append((frame, layer))
                        pending_subsets.append(subset)
                        pending_reused.append(reused)
                else:
                    self._materialize(frame, layer, cache, position_bias=position_bias, frame_tokens=frame_tokens)
        if pending:
            has_subsets = any(s is not None for s in pending_subsets)
            if can_fused_rot:
                restored = materialize_many(
                    [f.layers[l] for f, l in pending],
                    need_indices=False,
                    head_subsets=pending_subsets if has_subsets else None,
                    rot_specs=pending_rot_specs,
                    rope=position_bias,
                )
            else:
                restored = materialize_many(
                    [f.layers[l] for f, l in pending],
                    need_indices=need_indices,
                    head_subsets=pending_subsets if has_subsets else None,
                )
            for (frame, layer), parts, reused in zip(pending, restored, pending_reused):
                entry = frame.layers[layer]
                if can_fused_rot:
                    if entry.high_offsets is not None and (reused or any(p is None for p in parts)):
                        dim = entry.representative.shape[-1]
                        dev = entry.high_indices.device
                        empty = None
                        out_parts = []
                        for h, part in enumerate(parts):
                            if part is None:
                                if reused is not None and h in reused:
                                    out_parts.append(reused[h])
                                else:
                                    if empty is None:
                                        empty = torch.empty((1, 0, dim), dtype=entry.dtype, device=dev)
                                    out_parts.append((empty, empty, None))
                            else:
                                out_parts.append(part)
                        parts = tuple(out_parts)
                elif rebased and position_bias is not None:
                    if entry.high_offsets is None:
                        parts = self._apply_enc_rotation(frame, layer, entry, parts, position_bias, frame_tokens)
                    else:
                        out_parts = []
                        dim = entry.representative.shape[-1]
                        dev = entry.high_indices.device
                        for h, part in enumerate(parts):
                            if part is None:
                                if reused is not None and h in reused:
                                    out_parts.append(reused[h])
                                else:
                                    empty = torch.empty((1, 0, dim), dtype=entry.dtype, device=dev)
                                    out_parts.append((empty, empty, None))
                            else:
                                spec = self._enc_head_spec(frame, layer, h, frame_tokens)
                                k, v, _ = self._rotate_part(frame, part[0], part[1], part[2], spec, position_bias)
                                out_parts.append((k, v, None))
                        parts = tuple(out_parts)
                elif reused:
                    parts = tuple(reused[h] if parts[h] is None else parts[h] for h in range(len(parts)))
                size = sum(_part_nbytes(part) for part in parts)
                gens = self._current_gens(cache, frame.frame_id, layer, entry)
                self._install(frame, layer, parts, size, gens)

    def _sink_heads(self, sink):
        if self._sink_cache is not None and self._sink_cache[0] == id(sink):
            return self._sink_cache[1], self._sink_cache[2]
        cached = tuple(
            tuple((sk[h:h+1], sv[h:h+1]) for h in range(sk.shape[0]))
            for sk, sv in sink
        )
        meta = tuple(
            tuple(
                (sk_h.data_ptr(), sv_h.data_ptr(), sk_h.shape[-2],
                 sk_h.stride(-2), sk_h.stride(-1), sv_h.stride(-2), sv_h.stride(-1))
                for sk_h, sv_h in layer_heads
            )
            for layer_heads in cached
        )
        self._sink_cache = (id(sink), cached, meta)
        for l_idx in range(len(self._layer_seg_dirty)):
            self._layer_seg_dirty[l_idx] = True
        return cached, meta

    def _resort_lh_maps(self):
        for l_idx, layer_maps in enumerate(self._lh_maps):
            meta_maps = self._lh_meta[l_idx]
            changed = False
            for h, hmap in enumerate(layer_maps):
                if len(hmap) > 1:
                    keys = sorted(hmap)
                    layer_maps[h] = {k: hmap[k] for k in keys}
                    mmap = meta_maps[h]
                    meta_maps[h] = {k: mmap[k] for k in keys}
                    changed = True
            if changed:
                self._layer_seg_dirty[l_idx] = True
        self._lh_needs_sort = False

    def _get_layer_segments_cache(self, layer, sink_k, sink_h, sink_meta_l, cur_frame_tokens):
        cached = self._layer_seg_cache[layer]
        if (not self._layer_seg_dirty[layer] and cached is not None
                and cached[0].frame_tokens == cur_frame_tokens):
            return cached[1]
        num_heads = sink_k.shape[0]
        layer_maps = self._lh_maps[layer]
        meta_maps = self._lh_meta[layer]
        head_descs = []
        hist_descs = []
        offset = 0
        longest = 0
        for h in range(num_heads):
            start = offset
            kp, vp, n, kt, kd, vt, vd = sink_meta_l[h]
            if n:
                hist_descs.append((kp, vp, n, offset, kt, kd, vt, vd))
                offset += n
                if n > longest:
                    longest = n
            for kp, vp, n, kt, kd, vt, vd in meta_maps[h].values():
                if n:
                    hist_descs.append((kp, vp, n, offset, kt, kd, vt, vd))
                    offset += n
                    if n > longest:
                        longest = n
            head_descs.append((0, 0, offset - start, start, 0, 0, 0, 0))
            offset += cur_frame_tokens
        device = sink_k.device
        head_desc_t = torch.tensor(head_descs, dtype=torch.int64, device=device)
        hist_desc_t = (
            torch.tensor(hist_descs, dtype=torch.int64, device=device)
            if hist_descs else torch.empty((0, 8), dtype=torch.int64, device=device)
        )
        plan = CachedLayerEncodingPlan(
            head_desc=head_desc_t,
            hist_desc=hist_desc_t,
            num_hist=len(hist_descs),
            num_kv_heads=num_heads,
            total_tokens=offset,
            longest=longest,
            frame_tokens=cur_frame_tokens,
            device=device,
            dtype=sink_k.dtype,
            dim=sink_k.shape[-1],
            sink_tokens=int(sink_k.shape[1]),
        )
        past = HeadwiseRotaryCache(
            tuple(EncodingSegments((sink_h[h],) + tuple(layer_maps[h].values())) for h in range(num_heads)),
            encoding_plan=plan,
        )
        self._layer_seg_cache[layer] = (plan, past)
        self._layer_seg_dirty[layer] = False
        return past

    def contexts(self, cache, *, capture_scores, capture_frame_query, positions=None,
                 max_position_embeddings=None, position_bias=None,
                 capture_query_stats=False, capture_prefix_surprise=False):
        if hasattr(cache, '_head_gen'):
            self._cache_ref = weakref.ref(cache)
        self.prune(cache.frames)
        frames = sorted(cache.frames.values(), key=lambda f: f.frame_id)
        sink_len = cache.sink[0][0].shape[1]
        frame_tokens = cache.frame_tokens
        base_next_pos = None
        store_pos = None
        if positions is None:
            natural_pos = sink_len + cache.next_id * frame_tokens
            is_1d_rope = (position_bias is not None and mrope_section_of(position_bias) is None)
            if (is_1d_rope and max_position_embeddings is not None
                    and max_position_embeddings >= sink_len + frame_tokens):
                enc_pos = (self._enc_anchor_pos + (cache.next_id - self._enc_anchor_fid) * frame_tokens
                           if self._enc_rebased else natural_pos)
                if enc_pos + frame_tokens > max_position_embeddings:
                    self._rebase_encoding_epoch(cache, frames, sink_len, frame_tokens, max_position_embeddings)
                    enc_pos = self._enc_anchor_pos
                base_next_pos = enc_pos
                store_pos = natural_pos if enc_pos != natural_pos else None
            else:
                base_next_pos = natural_pos
        self._prepare(frames, cache if hasattr(cache, '_head_gen') else None,
                      position_bias=position_bias, frame_tokens=frame_tokens or 0)
        if self._lh_needs_sort:
            self._resort_lh_maps()
        entries_dict = self.entries
        sink_heads_all, sink_meta_all = self._sink_heads(cache.sink)
        fids = [f.frame_id for f in frames]
        contexts = []
        has_any_compact = bool(frames) and len(self._lh_noncompact) < len(frames)
        cur_frame_tokens = (int(positions.shape[-1]) if positions is not None else frame_tokens)
        for layer, (sink_k, sink_v) in enumerate(cache.sink):
            want_batched_surprise = (
                capture_prefix_surprise
                and sink_k.is_cuda
                and sink_k.dtype in (torch.float16, torch.bfloat16)
                and sink_k.shape[-1] in (16, 32, 64, 128)
                and cur_frame_tokens is not None and cur_frame_tokens > 0
            )
            use_segments = (
                sink_k.is_cuda
                and sink_k.dtype in (torch.float16, torch.bfloat16)
                and (
                    (has_any_compact and layer < len(self._lh_maps)
                     and any(f.layers[layer].high_offsets is not None for f in frames))
                    or want_batched_surprise
                )
            )
            if use_segments:
                if want_batched_surprise:
                    self._lh_ensure_shape(layer, sink_k.shape[0])
                if cur_frame_tokens is not None and cur_frame_tokens > 0:
                    past = self._get_layer_segments_cache(
                        layer, sink_k, sink_heads_all[layer], sink_meta_all[layer], cur_frame_tokens)
                else:
                    sink_h = sink_heads_all[layer]
                    layer_maps = self._lh_maps[layer]
                    past = HeadwiseRotaryCache(tuple(
                        EncodingSegments((sink_h[h],) + tuple(layer_maps[h].values()))
                        for h in range(sink_k.shape[0])
                    ))
            else:
                materialized = [entries_dict[(fid, layer)][1] for fid in fids]
                compact_flags = [f.layers[layer].high_offsets is not None for f in frames]
                headwise = any(compact_flags)
                if headwise:
                    sink_h = sink_heads_all[layer]
                    head_pasts = []
                    for h in range(sink_k.shape[0]):
                        sk, sv = sink_h[h]
                        ks, vs = [sk], [sv]
                        for is_c, row in zip(compact_flags, materialized):
                            if is_c:
                                k, v, _ = row[h]
                            else:
                                k, v, _ = row[0]
                                k, v = k[h:h+1], v[h:h+1]
                            ks.append(k)
                            vs.append(v)
                        head_pasts.append(EncodingKV(torch.cat(ks, 1)[None], torch.cat(vs, 1)[None]))
                    past = HeadwiseRotaryCache(tuple(head_pasts))
                else:
                    ks = [sink_k] + [row[0][0] for row in materialized]
                    vs = [sink_v] + [row[0][1] for row in materialized]
                    past = EncodingKV(torch.cat(ks, 1)[None], torch.cat(vs, 1)[None])
            if positions is not None:
                contexts.append(EncodeLayer(
                    past, capture_scores=capture_scores,
                    capture_frame_query=capture_frame_query,
                    capture_query_stats=capture_query_stats,
                    capture_prefix_surprise=capture_prefix_surprise,
                    positions=positions,
                    sink_tokens=sink_len,
                ))
            else:
                contexts.append(EncodeLayer(
                    past, capture_scores=capture_scores,
                    capture_frame_query=capture_frame_query,
                    capture_query_stats=capture_query_stats,
                    capture_prefix_surprise=capture_prefix_surprise,
                    next_position=base_next_pos,
                    store_position=store_pos,
                    sink_tokens=sink_len,
                ))
        return contexts
