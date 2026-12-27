"""Incremental accounting for the cache's immutable object graphs.

Nodes contain identities, sizes and edges, never strong references to tensors.
Reference counts deduplicate Python objects and underlying tensor storages
independently. Replacing a frame visits only newly owned subtrees; unchanged
layers and tensors are shared with the old record and snapshots.
"""
from dataclasses import dataclass, is_dataclass
import sys
import weakref

import torch

try:
    from ._accounting_ext import FastMemoryLedger as _FastMemoryLedger
except ImportError:
    _FastMemoryLedger = None


def fp16_kv_bytes_per_token(layer_kv):
    """Combined FP16 key and value bytes for one token across all decoder layers."""
    return 4 * sum(key.shape[-3] * key.shape[-1] for key, _ in layer_kv)


_ATOMIC_TYPES = frozenset((int, float, str, bool, bytes, type(None), torch.dtype))
_SLOTTED_FIELDS: dict[type, tuple[str, ...]] = {}
_HAS_DICT_CLASS: dict[type, bool] = {}
_IS_DC_CLASS: dict[type, bool] = {}


@dataclass(slots=True)
class _Node:
    size: int
    refs: int = 1
    children: object = ()
    storage: object = None
    owner_type: object = None


class _PyMemoryLedger:
    def __init__(self, *, fallback=None):
        self.nodes = {}
        self.storages = {}
        self.total = self.tensor_bytes = self.cuda_bytes = 0
        self._class_dicts = {}
        self._fallback_nodes = None if fallback is None else fallback.nodes

    def add(self, value):
        nodes = self.nodes
        root_id = id(value)
        root_node = nodes.get(root_id)
        if root_node is not None:
            root_node.refs += 1
            return root_id
        getsizeof = sys.getsizeof
        atomic = _ATOMIC_TYPES
        storages = self.storages
        class_dicts = self._class_dicts
        slotted_fields = _SLOTTED_FIELDS
        has_dict_cls = _HAS_DICT_CLASS
        is_dc_cls = _IS_DC_CLASS
        Node = _Node
        Tensor = torch.Tensor
        total_delta = 0
        tensor_delta = 0
        cuda_delta = 0

        stack = [value]
        while stack:
            cur = stack.pop()
            cid = id(cur)
            node = nodes.get(cid)
            if node is not None:
                node.refs += 1
                continue
            size = getsizeof(cur)
            node = Node(size)
            nodes[cid] = node
            total_delta += size
            t = type(cur)
            if t in atomic:
                continue
            if t is tuple or t is list or t is set:
                children = []
                append_c = children.append
                for v in cur:
                    vid = id(v)
                    vn = nodes.get(vid)
                    if vn is not None:
                        vn.refs += 1
                    elif type(v) in atomic:
                        vsz = getsizeof(v)
                        nodes[vid] = Node(vsz)
                        total_delta += vsz
                    else:
                        stack.append(v)
                    append_c(vid)
                node.children = children
            elif t is dict or isinstance(cur, dict):
                children_d = {}
                for k, v in cur.items():
                    kid = id(k)
                    kn = nodes.get(kid)
                    if kn is not None:
                        kn.refs += 1
                    elif type(k) in atomic:
                        ksz = getsizeof(k)
                        nodes[kid] = Node(ksz)
                        total_delta += ksz
                    else:
                        stack.append(k)
                    vid = id(v)
                    vn = nodes.get(vid)
                    if vn is not None:
                        vn.refs += 1
                    elif type(v) in atomic:
                        vsz = getsizeof(v)
                        nodes[vid] = Node(vsz)
                        total_delta += vsz
                    else:
                        stack.append(v)
                    children_d[k] = (kid, vid)
                node.children = children_d
            elif t is Tensor or isinstance(cur, Tensor):
                fb = None if self._fallback_nodes is None else self._fallback_nodes.get(cid)
                if fb is not None and fb.storage is not None:
                    key = fb.storage
                    dev = key[0]
                    nbytes = key[2]
                else:
                    storage = cur.untyped_storage()
                    dev = cur.device
                    nbytes = storage.nbytes()
                    key = (dev, storage.data_ptr(), nbytes)
                node.storage = key
                refs = storages.get(key, 0)
                storages[key] = refs + 1
                if not refs:
                    total_delta += nbytes
                    tensor_delta += nbytes
                    if dev.type == 'cuda':
                        cuda_delta += nbytes
            else:
                dc = is_dc_cls.get(t)
                if dc is None:
                    dc = is_dataclass(t)
                    is_dc_cls[t] = dc
                if dc:
                    hd = has_dict_cls.get(t)
                    if hd is None:
                        hd = hasattr(cur, '__dict__')
                        has_dict_cls[t] = hd
                        if not hd:
                            slotted_fields[t] = tuple(t.__dataclass_fields__)
                    if hd:
                        attributes = vars(cur)
                        aid = id(attributes)
                        node.children = (aid,)
                        an = nodes.get(aid)
                        if an is not None:
                            an.refs += 1
                        else:
                            # Process attributes dict directly so owner_type is set immediately.
                            asz = getsizeof(attributes)
                            anode = Node(asz, owner_type=t)
                            nodes[aid] = anode
                            total_delta += asz
                            class_dicts.setdefault(t, {})[aid] = weakref.ref(cur)
                            children_d = {}
                            for k, v in attributes.items():
                                kid = id(k)
                                kn = nodes.get(kid)
                                if kn is not None:
                                    kn.refs += 1
                                elif type(k) in atomic:
                                    ksz = getsizeof(k)
                                    nodes[kid] = Node(ksz)
                                    total_delta += ksz
                                else:
                                    stack.append(k)
                                vid = id(v)
                                vn = nodes.get(vid)
                                if vn is not None:
                                    vn.refs += 1
                                elif type(v) in atomic:
                                    vsz = getsizeof(v)
                                    nodes[vid] = Node(vsz)
                                    total_delta += vsz
                                else:
                                    stack.append(v)
                                children_d[k] = (kid, vid)
                            anode.children = children_d
                    else:
                        children = []
                        append_c = children.append
                        for name in slotted_fields[t]:
                            v = getattr(cur, name)
                            vid = id(v)
                            vn = nodes.get(vid)
                            if vn is not None:
                                vn.refs += 1
                            elif type(v) in atomic:
                                vsz = getsizeof(v)
                                nodes[vid] = Node(vsz)
                                total_delta += vsz
                            else:
                                stack.append(v)
                            append_c(vid)
                        node.children = children
                elif isinstance(cur, (tuple, list, set)):
                    children = []
                    append_c = children.append
                    for v in cur:
                        vid = id(v)
                        vn = nodes.get(vid)
                        if vn is not None:
                            vn.refs += 1
                        elif type(v) in atomic:
                            vsz = getsizeof(v)
                            nodes[vid] = Node(vsz)
                            total_delta += vsz
                        else:
                            stack.append(v)
                        append_c(vid)
                    node.children = children

        self.total += total_delta
        self.tensor_bytes += tensor_delta
        self.cuda_bytes += cuda_delta
        return root_id

    def remove(self, identity):
        nodes = self.nodes
        root = nodes[identity]
        refs = root.refs - 1
        if refs:
            root.refs = refs
            return
        storages = self.storages
        class_dicts = self._class_dicts
        total_delta = 0
        tensor_delta = 0
        cuda_delta = 0
        stack = [identity]
        pop_stack = stack.pop
        push_stack = stack.append
        while stack:
            cid = pop_stack()
            node = nodes[cid]
            refs = node.refs - 1
            if refs:
                node.refs = refs
                continue
            del nodes[cid]
            total_delta += node.size
            key = node.storage
            if key is not None:
                srefs = storages[key] - 1
                if srefs:
                    storages[key] = srefs
                else:
                    del storages[key]
                    nbytes = key[2]
                    total_delta += nbytes
                    tensor_delta += nbytes
                    if key[0].type == 'cuda':
                        cuda_delta += nbytes
            owner_type = node.owner_type
            if owner_type is not None:
                members = class_dicts[owner_type]
                del members[cid]
                if not members:
                    del class_dicts[owner_type]
            children = node.children
            if children:
                if type(children) is dict:
                    for k_id, v_id in children.values():
                        kn = nodes[k_id]
                        if kn.refs > 1:
                            kn.refs -= 1
                        else:
                            push_stack(k_id)
                        vn = nodes[v_id]
                        if vn.refs > 1:
                            vn.refs -= 1
                        else:
                            push_stack(v_id)
                else:
                    for ch_id in children:
                        cn = nodes[ch_id]
                        if cn.refs > 1:
                            cn.refs -= 1
                        else:
                            push_stack(ch_id)
        self.total -= total_delta
        self.tensor_bytes -= tensor_delta
        self.cuda_bytes -= cuda_delta

    def resize(self, value):
        node = self.nodes.get(id(value))
        if node is not None:
            size = sys.getsizeof(value)
            self.total += size-node.size
            node.size = size

    def mapping_changed(self, mapping, key):
        """Refresh one edge after insertion, replacement or deletion."""
        node = self.nodes.get(id(mapping))
        if node is None:
            return
        previous = node.children.get(key)
        if key in mapping:
            value = mapping[key]
            if previous is None:
                node.children[key] = (self.add(key), self.add(value))
            elif previous[1] != id(value):
                # Register shared descendants before releasing the old version.
                node.children[key] = (previous[0], self.add(value))
                self.remove(previous[1])
        elif previous is not None:
            del node.children[key]
            self.remove(previous[0])
            self.remove(previous[1])
        self.resize(mapping)

    def refresh_metadata_sizes(self):
        # CPython shared-key instance dictionaries shrink while the first few
        # instances of a class are created, including instances outside this
        # ledger. Probe one live instance per class; revisit its dictionaries
        # only when that class's allocation size changes (bounded warmup).
        for members in self._class_dicts.values():
            for identity, ref in members.items():
                value = ref()
                if value is not None:
                    size = sys.getsizeof(vars(value))
                    if size != self.nodes[identity].size:
                        for child, other in members.items():
                            instance = other()
                            if instance is not None:
                                self.resize(vars(instance))
                    break

    def delta_bytes(self, other):
        other_nodes = other.nodes
        other_storages = other.storages
        delta = 0
        for nid, node in self.nodes.items():
            if nid not in other_nodes:
                delta += node.size
        for key in self.storages:
            if key not in other_storages:
                delta += key[2]
        return delta


MemoryLedger = _FastMemoryLedger if _FastMemoryLedger is not None else _PyMemoryLedger


_MISSING = object()


class TrackedDict(dict):
    """dict-compatible mutation notifications, including public cache edits."""
    def __init__(self, values=(), *, changed):
        super().__init__(values)
        # A bound callback must not create cache -> table -> cache cycles: reset
        # should release GPU tensors immediately, without waiting for Python GC.
        self._changed = weakref.WeakMethod(changed)
        self._listeners = []
        self.key_version = 0

    def watch(self, callback):
        listener = weakref.WeakMethod(callback)
        self._listeners = [ref for ref in self._listeners if ref() is not None]
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unwatch(self, callback):
        listener = weakref.WeakMethod(callback)
        self._listeners = [ref for ref in self._listeners if ref != listener and ref() is not None]

    def _notify(self, key, previous, value):
        changed = self._changed()
        if changed is not None:
            changed(self, key, previous, value)
        for listener in self._listeners:
            callback = listener()
            if callback is not None:
                callback(self, key, previous, value)

    def __setitem__(self, key, value):
        previous = self.get(key, _MISSING)
        if previous is value:
            return
        super().__setitem__(key, value)
        if previous is _MISSING:
            self.key_version += 1
        self._notify(key, None if previous is _MISSING else previous, value)

    def __delitem__(self, key):
        previous = self[key]
        super().__delitem__(key)
        self.key_version += 1
        self._notify(key, previous, None)

    def pop(self, key, default=_MISSING):
        if key not in self:
            if default is _MISSING:
                raise KeyError(key)
            return default
        value = self[key]
        del self[key]
        return value

    def popitem(self):
        if not self:
            raise KeyError('popitem(): dictionary is empty')
        key = next(reversed(self))
        return key, self.pop(key)

    def clear(self):
        for key in list(self):
            del self[key]

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self
