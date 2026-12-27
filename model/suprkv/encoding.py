"""Reusable materializations of the resident, compressed video prefix."""
import torch
import weakref

from .attention import EncodeLayer, EncodingKV
from .packed_attention import HeadwiseRotaryCache
from .encoding_attention import EncodingSegments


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
        # Incremental per-(layer, head) ordered maps: dict[fid, (k, v)] for O(1) EncodingSegments assembly.
        self._lh_maps: list[list[dict]] = []
        self._lh_noncompact: set[int] = set()  # frame_ids whose entries are non-compact
        self._lh_last_fid = -1
        self._lh_needs_sort = False

    def clear(self):
        frames = self._frames() if self._frames is not None else None
        if frames is not None:
            frames.unwatch(self._changed)
        self._frames = None
        self._cache_ref = None
        self._dirty.clear()
        self._by_frame.clear()
        self.entries.clear()
        self._stashed.clear()
        self._stashed_by_frame.clear()
        self._sink_cache = None
        self._lh_maps.clear()
        self._lh_noncompact.clear()
        self._lh_last_fid = -1
        self._lh_needs_sort = False
        self.working_bytes = 0

    def _lh_remove_frame(self, frame_id):
        self._lh_noncompact.discard(frame_id)
        for layer_maps in self._lh_maps:
            for hmap in layer_maps:
                hmap.pop(frame_id, None)

    def _lh_ensure_shape(self, layer, num_heads):
        while len(self._lh_maps) <= layer:
            self._lh_maps.append([{} for _ in range(num_heads)])
        if len(self._lh_maps[layer]) < num_heads:
            self._lh_maps[layer].extend({} for _ in range(num_heads - len(self._lh_maps[layer])))

    def _lh_update(self, frame_id, layer, entry, parts):
        num_heads = entry.heads
        self._lh_ensure_shape(layer, num_heads)
        layer_maps = self._lh_maps[layer]
        is_new_fid = frame_id not in layer_maps[0] and all(frame_id not in m for m in layer_maps)
        if is_new_fid:
            if frame_id < self._lh_last_fid:
                self._lh_needs_sort = True
            elif frame_id > self._lh_last_fid:
                self._lh_last_fid = frame_id
        if entry.high_offsets is None:
            self._lh_noncompact.add(frame_id)
            k, v, _ = parts[0]
            if k.shape[1] > 0:
                for h in range(num_heads):
                    layer_maps[h][frame_id] = (k[h:h+1], v[h:h+1])
            else:
                for h in range(num_heads):
                    layer_maps[h].pop(frame_id, None)
        else:
            self._lh_noncompact.discard(frame_id)
            for h in range(num_heads):
                k, v, _ = parts[h]
                if k.shape[1] > 0:
                    layer_maps[h][frame_id] = (k, v)
                else:
                    layer_maps[h].pop(frame_id, None)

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

    def _materialize(self, frame, layer, cache=None):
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
                size = 0
            else:
                parts = (entry.materialize(),)
                size = _part_nbytes(parts[0])
        else:
            parts = tuple(entry.materialize_head(h) for h in range(entry.heads))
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

    def _prepare(self, frames, cache=None):
        from .prefix_batch import supported, materialize_many
        head_gens = None if cache is None else cache._head_gen
        pending = []
        pending_subsets = []
        pending_reused = []
        entries_dict = self.entries
        by_frame = self._by_frame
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
                if (supported(entry) and not (entry.high_offsets is None and entry.bits == 16
                                              and not entry.low_indices.numel())):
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
                        pending.append((frame, layer))
                        pending_subsets.append(subset)
                        pending_reused.append(reused)
                else:
                    self._materialize(frame, layer, cache)
        if pending:
            has_subsets = any(s is not None for s in pending_subsets)
            restored = materialize_many(
                [f.layers[l] for f, l in pending],
                need_indices=False,
                head_subsets=pending_subsets if has_subsets else None,
            )
            for (frame, layer), parts, reused in zip(pending, restored, pending_reused):
                if reused:
                    parts = tuple(reused[h] if parts[h] is None else parts[h] for h in range(len(parts)))
                size = sum(_part_nbytes(part) for part in parts)
                gens = self._current_gens(cache, frame.frame_id, layer, frame.layers[layer])
                self._install(frame, layer, parts, size, gens)

    def _sink_heads(self, sink):
        if self._sink_cache is not None and self._sink_cache[0] == id(sink):
            return self._sink_cache[1]
        cached = tuple(
            tuple((sk[h:h+1], sv[h:h+1]) for h in range(sk.shape[0]))
            for sk, sv in sink
        )
        self._sink_cache = (id(sink), cached)
        return cached

    def _resort_lh_maps(self):
        for layer_maps in self._lh_maps:
            for h, hmap in enumerate(layer_maps):
                if len(hmap) > 1:
                    layer_maps[h] = {k: hmap[k] for k in sorted(hmap)}
        self._lh_needs_sort = False

    def contexts(self, cache, *, capture_scores, capture_frame_query, positions=None):
        if hasattr(cache, '_head_gen'):
            self._cache_ref = weakref.ref(cache)
        self.prune(cache.frames)
        frames = sorted(cache.frames.values(), key=lambda f: f.frame_id)
        self._prepare(frames, cache if hasattr(cache, '_head_gen') else None)
        if self._lh_needs_sort:
            self._resort_lh_maps()
        entries_dict = self.entries
        sink_heads_all = self._sink_heads(cache.sink)
        fids = [f.frame_id for f in frames]
        contexts = []
        base_next_pos = None if positions is not None else cache.sink[0][0].shape[1] + cache.next_id * cache.frame_tokens
        has_any_compact = bool(frames) and len(self._lh_noncompact) < len(frames)
        for layer, (sink_k, sink_v) in enumerate(cache.sink):
            use_segments = (has_any_compact and sink_k.is_cuda
                            and sink_k.dtype in (torch.float16, torch.bfloat16)
                            and layer < len(self._lh_maps))
            if use_segments and any(f.layers[layer].high_offsets is not None for f in frames):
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
                contexts.append(EncodeLayer(past, capture_scores=capture_scores,
                    capture_frame_query=capture_frame_query, positions=positions))
            else:
                contexts.append(EncodeLayer(past, capture_scores=capture_scores,
                    capture_frame_query=capture_frame_query,
                    next_position=base_next_pos))
        return contexts
