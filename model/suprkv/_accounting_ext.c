/* Fast CPython C-API implementation of MemoryLedger with exact sys.getsizeof() parity.
 *
 * Holds zero strong references to user tensors or frames (tracks uintptr_t object IDs
 * and weakrefs for CPython split-dict warmup size refreshes).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Cached Python symbols ---------------- */
static PyObject *g_fn_getsizeof = NULL;
static PyObject *g_fn_is_dataclass = NULL;
static PyObject *g_tensor_type = NULL;
static PyObject *g_dtype_type = NULL;

static PyObject *g_str_untyped_storage = NULL;
static PyObject *g_str_data_ptr = NULL;
static PyObject *g_str_nbytes = NULL;
static PyObject *g_str_is_cuda = NULL;
static PyObject *g_str_is_cpu = NULL;
static PyObject *g_str_get_device = NULL;
static PyObject *g_str_device = NULL;
static PyObject *g_str_type = NULL;
static PyObject *g_str_index = NULL;
static PyObject *g_str_dc_fields = NULL;
static PyObject *g_str_dict = NULL;

/* Exact sys.getsizeof constants calibrated once at module init */
static int64_t g_sz_none = -1;
static int64_t g_sz_bool = -1;
static int64_t g_sz_float = -1;
static int64_t g_sz_small_int = -1;
static int64_t g_sz_dtype = -1;
static int64_t g_sz_tensor = -1;
static int64_t g_sz_tuple_base = -1;
static int64_t g_sz_tuple_item = -1;

/* ---------------- Non-GC mutable (kid, vid) edge value for children_map ---------------- */
typedef struct LedgerEdge {
    PyObject_HEAD
    uintptr_t kid;
    uintptr_t vid;
} LedgerEdge;

static PyTypeObject LedgerEdgeType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_accounting_ext._LedgerEdge",
    .tp_basicsize = sizeof(LedgerEdge),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Internal (kid, vid) edge pair",
};

static inline LedgerEdge *ledger_edge_new(uintptr_t kid, uintptr_t vid) {
    LedgerEdge *e = PyObject_New(LedgerEdge, &LedgerEdgeType);
    if (e) {
        e->kid = kid;
        e->vid = vid;
    }
    return e;
}

/* ---------------- Per-type dataclass cache ---------------- */
typedef struct TypeCacheEntry {
    PyTypeObject *type;
    uint8_t is_dc;
    uint8_t has_dict;
    int64_t fixed_size;      /* exact sys.getsizeof for fixed-size type, -1 if dynamic */
    Py_ssize_t n_fields;
    PyObject **field_names;  /* owned refs to interned str field names */
    Py_ssize_t *slot_offsets;/* >= 0 for T_OBJECT_EX member slot offset, -1 otherwise */
} TypeCacheEntry;

static TypeCacheEntry *g_type_cache = NULL;
static size_t g_type_cache_cap = 0;
static size_t g_type_cache_len = 0;

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static TypeCacheEntry *type_cache_get(PyTypeObject *tp, PyObject *sample_obj) {
    for (size_t i = 0; i < g_type_cache_len; i++) {
        if (g_type_cache[i].type == tp) {
            return &g_type_cache[i];
        }
    }
    if (g_type_cache_len == g_type_cache_cap) {
        size_t new_cap = g_type_cache_cap ? g_type_cache_cap * 2 : 32;
        TypeCacheEntry *nc = (TypeCacheEntry *)realloc(g_type_cache, new_cap * sizeof(TypeCacheEntry));
        if (!nc) {
            PyErr_NoMemory();
            return NULL;
        }
        g_type_cache = nc;
        g_type_cache_cap = new_cap;
    }
    TypeCacheEntry *e = &g_type_cache[g_type_cache_len];
    memset(e, 0, sizeof(*e));
    e->type = tp;

    PyObject *res = PyObject_CallOneArg(g_fn_is_dataclass, (PyObject *)tp);
    if (!res) return NULL;
    int is_dc = PyObject_IsTrue(res);
    Py_DECREF(res);
    if (is_dc < 0) return NULL;
    e->is_dc = (uint8_t)is_dc;
    e->fixed_size = -1;

    if (is_dc) {
        /* Exact instance shell size (separate from vars(cur)) is constant when tp_itemsize == 0 */
        if (tp->tp_itemsize == 0) {
            PyObject *sz_obj = PyObject_CallOneArg(g_fn_getsizeof, sample_obj);
            if (!sz_obj) return NULL;
            e->fixed_size = PyLong_AsLongLong(sz_obj);
            Py_DECREF(sz_obj);
            if (e->fixed_size < 0 && PyErr_Occurred()) return NULL;
        }
        int has_dict = PyObject_HasAttr(sample_obj, g_str_dict);
        e->has_dict = (uint8_t)(has_dict > 0);
        if (!e->has_dict) {
            PyObject *fields_dict = PyObject_GetAttr((PyObject *)tp, g_str_dc_fields);
            if (!fields_dict) return NULL;
            if (!PyDict_Check(fields_dict)) {
                Py_DECREF(fields_dict);
                PyErr_SetString(PyExc_TypeError, "__dataclass_fields__ must be a dict");
                return NULL;
            }
            Py_ssize_t n = PyDict_Size(fields_dict);
            PyObject **names = NULL;
            Py_ssize_t *offsets = NULL;
            if (n > 0) {
                names = (PyObject **)malloc((size_t)n * sizeof(PyObject *));
                offsets = (Py_ssize_t *)malloc((size_t)n * sizeof(Py_ssize_t));
                if (!names || !offsets) {
                    free(names);
                    free(offsets);
                    Py_DECREF(fields_dict);
                    PyErr_NoMemory();
                    return NULL;
                }
                PyObject *k, *v;
                Py_ssize_t pos = 0, idx = 0;
                while (PyDict_Next(fields_dict, &pos, &k, &v)) {
                    Py_INCREF(k);
                    names[idx] = k;
                    Py_ssize_t off = -1;
                    PyObject *descr = _PyType_Lookup(tp, k);
                    if (descr != NULL && Py_IS_TYPE(descr, &PyMemberDescr_Type)) {
                        PyMemberDef *mdef = ((PyMemberDescrObject *)descr)->d_member;
                        if (mdef != NULL && mdef->type == T_OBJECT_EX) {
                            off = mdef->offset;
                        }
                    }
                    offsets[idx] = off;
                    idx++;
                }
            }
            Py_DECREF(fields_dict);
            e->n_fields = n;
            e->field_names = names;
            e->slot_offsets = offsets;
        }
    }
    g_type_cache_len++;
    return e;
}

/* ---------------- Storage key & hash table ---------------- */
typedef struct StorageKey {
    uint64_t dev_hash;
    int32_t dev_index;
    uint8_t is_cuda;
    uintptr_t data_ptr;
    int64_t nbytes;
} StorageKey;

typedef struct StorageSlot {
    uint8_t occupied;
    StorageKey key;
    int64_t refs;
} StorageSlot;

static inline uint64_t storage_key_hash(const StorageKey *k) {
    uint64_t h = hash_u64(k->data_ptr);
    h ^= hash_u64((uint64_t)k->nbytes + 0x9e3779b97f4a7c15ULL);
    h ^= hash_u64(k->dev_hash ^ ((uint64_t)(uint32_t)k->dev_index << 32));
    return h;
}

static inline int storage_key_eq(const StorageKey *a, const StorageKey *b) {
    return a->data_ptr == b->data_ptr &&
           a->nbytes == b->nbytes &&
           a->dev_hash == b->dev_hash &&
           a->dev_index == b->dev_index;
}

/* ---------------- Node & hash table ---------------- */
typedef struct Node {
    uintptr_t id;          /* 0 = empty slot */
    int64_t size;
    int64_t refs;
    uint8_t has_storage;
    uint8_t has_owner;
    StorageKey storage;
    PyTypeObject *owner_type;  /* borrowed while weakref entry exists in class_dicts */
    uintptr_t *children;       /* flat child id array for seq / slotted dc / vars(dc) */
    uint32_t n_children;
    PyObject *children_map;    /* Python dict {key: (kid, vid)} ONLY for dict nodes */
} Node;

typedef struct FastMemoryLedger {
    PyObject_HEAD
    Node *nodes;
    size_t node_cap;
    size_t node_len;

    StorageSlot *storages;
    size_t storage_cap;
    size_t storage_len;

    int64_t total;
    int64_t tensor_bytes;
    int64_t cuda_bytes;

    PyObject *class_dicts;             /* {type: {id_int: weakref}} */
    struct FastMemoryLedger *fallback; /* optional fallback ledger for tensor storage lookup */
} FastMemoryLedger;

static PyTypeObject FastMemoryLedgerType;

/* --- Node table helpers (linear probing with backward-shift delete) --- */
static int node_table_grow(FastMemoryLedger *self, size_t new_cap) {
    Node *old_nodes = self->nodes;
    size_t old_cap = self->node_cap;
    Node *new_nodes = (Node *)calloc(new_cap, sizeof(Node));
    if (!new_nodes) {
        PyErr_NoMemory();
        return -1;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < old_cap; i++) {
        if (old_nodes[i].id != 0) {
            size_t idx = (size_t)hash_u64((uint64_t)old_nodes[i].id) & mask;
            while (new_nodes[idx].id != 0) {
                idx = (idx + 1) & mask;
            }
            new_nodes[idx] = old_nodes[i];
        }
    }
    free(old_nodes);
    self->nodes = new_nodes;
    self->node_cap = new_cap;
    return 0;
}

static inline Node *node_get(FastMemoryLedger *self, uintptr_t id) {
    if (self->node_len == 0) return NULL;
    size_t mask = self->node_cap - 1;
    size_t idx = (size_t)hash_u64((uint64_t)id) & mask;
    Node *nodes = self->nodes;
    for (;;) {
        uintptr_t cur = nodes[idx].id;
        if (cur == id) return &nodes[idx];
        if (cur == 0) return NULL;
        idx = (idx + 1) & mask;
    }
}

static Node *node_insert_new(FastMemoryLedger *self, uintptr_t id, int64_t size) {
    if ((self->node_len + 1) * 10 >= self->node_cap * 7) {
        size_t new_cap = self->node_cap ? self->node_cap * 2 : 256;
        if (node_table_grow(self, new_cap) < 0) return NULL;
    }
    size_t mask = self->node_cap - 1;
    size_t idx = (size_t)hash_u64((uint64_t)id) & mask;
    Node *nodes = self->nodes;
    while (nodes[idx].id != 0) {
        idx = (idx + 1) & mask;
    }
    Node *n = &nodes[idx];
    memset(n, 0, sizeof(*n));
    n->id = id;
    n->size = size;
    n->refs = 1;
    self->node_len++;
    return n;
}

static void node_delete_slot(FastMemoryLedger *self, size_t idx) {
    Node *nodes = self->nodes;
    size_t mask = self->node_cap - 1;
    self->node_len--;
    size_t cur = idx;
    size_t next = (cur + 1) & mask;
    while (nodes[next].id != 0) {
        size_t home = (size_t)hash_u64((uint64_t)nodes[next].id) & mask;
        if (((cur - home) & mask) < ((next - home) & mask)) {
            nodes[cur] = nodes[next];
            cur = next;
        }
        next = (next + 1) & mask;
    }
    nodes[cur].id = 0;
    nodes[cur].children = NULL;
    nodes[cur].children_map = NULL;
}

/* --- Storage table helpers (linear probing with backward-shift delete) --- */
static int storage_table_grow(FastMemoryLedger *self, size_t new_cap) {
    StorageSlot *old_s = self->storages;
    size_t old_cap = self->storage_cap;
    StorageSlot *new_s = (StorageSlot *)calloc(new_cap, sizeof(StorageSlot));
    if (!new_s) {
        PyErr_NoMemory();
        return -1;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < old_cap; i++) {
        if (old_s[i].occupied) {
            size_t idx = (size_t)storage_key_hash(&old_s[i].key) & mask;
            while (new_s[idx].occupied) {
                idx = (idx + 1) & mask;
            }
            new_s[idx] = old_s[i];
        }
    }
    free(old_s);
    self->storages = new_s;
    self->storage_cap = new_cap;
    return 0;
}

static inline int storage_contains(FastMemoryLedger *self, const StorageKey *key) {
    if (self->storage_len == 0) return 0;
    size_t mask = self->storage_cap - 1;
    size_t idx = (size_t)storage_key_hash(key) & mask;
    StorageSlot *s = self->storages;
    for (;;) {
        if (!s[idx].occupied) return 0;
        if (storage_key_eq(&s[idx].key, key)) return 1;
        idx = (idx + 1) & mask;
    }
}

static int storage_inc(FastMemoryLedger *self, const StorageKey *key, int *is_new_out) {
    if ((self->storage_len + 1) * 10 >= self->storage_cap * 7) {
        size_t new_cap = self->storage_cap ? self->storage_cap * 2 : 128;
        if (storage_table_grow(self, new_cap) < 0) return -1;
    }
    size_t mask = self->storage_cap - 1;
    size_t idx = (size_t)storage_key_hash(key) & mask;
    StorageSlot *s = self->storages;
    for (;;) {
        if (!s[idx].occupied) {
            s[idx].occupied = 1;
            s[idx].key = *key;
            s[idx].refs = 1;
            self->storage_len++;
            *is_new_out = 1;
            return 0;
        }
        if (storage_key_eq(&s[idx].key, key)) {
            s[idx].refs++;
            *is_new_out = 0;
            return 0;
        }
        idx = (idx + 1) & mask;
    }
}

static int storage_dec(FastMemoryLedger *self, const StorageKey *key) {
    size_t mask = self->storage_cap - 1;
    size_t idx = (size_t)storage_key_hash(key) & mask;
    StorageSlot *s = self->storages;
    for (;;) {
        if (!s[idx].occupied) return 0;
        if (storage_key_eq(&s[idx].key, key)) {
            if (s[idx].refs > 1) {
                s[idx].refs--;
                return 0;
            }
            /* Backward-shift delete */
            self->storage_len--;
            size_t cur = idx;
            size_t next = (cur + 1) & mask;
            while (s[next].occupied) {
                size_t home = (size_t)storage_key_hash(&s[next].key) & mask;
                if (((cur - home) & mask) < ((next - home) & mask)) {
                    s[cur] = s[next];
                    cur = next;
                }
                next = (next + 1) & mask;
            }
            s[cur].occupied = 0;
            return 1;
        }
        idx = (idx + 1) & mask;
    }
}

/* ---------------- Helper: exact sys.getsizeof & atomic check ---------------- */
static inline int is_atomic_obj(PyObject *obj) {
    PyTypeObject *tp = Py_TYPE(obj);
    return tp == &PyLong_Type ||
           tp == &PyFloat_Type ||
           tp == &PyUnicode_Type ||
           tp == &PyBool_Type ||
           obj == Py_None ||
           tp == &PyBytes_Type ||
           (PyObject *)tp == g_dtype_type;
}

static inline int64_t py_getsizeof_slow(PyObject *obj) {
    PyObject *res = PyObject_CallOneArg(g_fn_getsizeof, obj);
    if (!res) return -1;
    int64_t sz = PyLong_AsLongLong(res);
    Py_DECREF(res);
    return sz;
}

static inline int64_t py_getsizeof(PyObject *obj) {
    if (obj == Py_None) return g_sz_none;
    PyTypeObject *tp = Py_TYPE(obj);
    if (tp == &PyLong_Type && g_sz_small_int >= 0) {
        int overflow = 0;
        long v = PyLong_AsLongAndOverflow(obj, &overflow);
        if (!overflow && v > -(1L << 30) && v < (1L << 30)) {
            return g_sz_small_int;
        }
        return py_getsizeof_slow(obj);
    }
    if (tp == &PyFloat_Type) return g_sz_float;
    if (tp == &PyBool_Type) return g_sz_bool;
    if (tp == &PyTuple_Type) {
        return g_sz_tuple_base + (int64_t)PyTuple_GET_SIZE(obj) * g_sz_tuple_item;
    }
    if ((PyObject *)tp == g_tensor_type) return g_sz_tensor;
    if ((PyObject *)tp == g_dtype_type) return g_sz_dtype;
    /* Check cached dataclass fixed_size */
    for (size_t i = 0; i < g_type_cache_len; i++) {
        if (g_type_cache[i].type == tp) {
            if (g_type_cache[i].fixed_size >= 0) {
                return g_type_cache[i].fixed_size;
            }
            break;
        }
    }
    return py_getsizeof_slow(obj);
}

static int extract_tensor_storage(FastMemoryLedger *self, PyObject *tensor, uintptr_t cid, StorageKey *out) {
    if (self->fallback != NULL) {
        Node *fb = node_get(self->fallback, cid);
        if (fb != NULL && fb->has_storage) {
            *out = fb->storage;
            return 0;
        }
    }
    PyObject *storage = PyObject_CallMethodNoArgs(tensor, g_str_untyped_storage);
    if (!storage) return -1;
    PyObject *ptr_obj = PyObject_CallMethodNoArgs(storage, g_str_data_ptr);
    if (!ptr_obj) { Py_DECREF(storage); return -1; }
    PyObject *nbytes_obj = PyObject_CallMethodNoArgs(storage, g_str_nbytes);
    Py_DECREF(storage);
    if (!nbytes_obj) { Py_DECREF(ptr_obj); return -1; }
    uintptr_t ptr = (uintptr_t)PyLong_AsUnsignedLongLong(ptr_obj);
    int64_t nbytes = PyLong_AsLongLong(nbytes_obj);
    Py_DECREF(ptr_obj);
    Py_DECREF(nbytes_obj);
    if (PyErr_Occurred()) return -1;

    uint8_t is_cuda = 0;
    uint64_t dev_hash = 0;
    int32_t dev_index = -1;

    PyObject *is_cuda_obj = PyObject_GetAttr(tensor, g_str_is_cuda);
    if (!is_cuda_obj) return -1;
    int cuda_flag = PyObject_IsTrue(is_cuda_obj);
    Py_DECREF(is_cuda_obj);
    if (cuda_flag < 0) return -1;

    if (cuda_flag) {
        PyObject *dev_idx_obj = PyObject_CallMethodNoArgs(tensor, g_str_get_device);
        if (!dev_idx_obj) return -1;
        long di = PyLong_AsLong(dev_idx_obj);
        Py_DECREF(dev_idx_obj);
        if (di == -1 && PyErr_Occurred()) return -1;
        is_cuda = 1;
        dev_hash = 1;
        dev_index = (int32_t)di;
    } else {
        PyObject *is_cpu_obj = PyObject_GetAttr(tensor, g_str_is_cpu);
        if (!is_cpu_obj) return -1;
        int cpu_flag = PyObject_IsTrue(is_cpu_obj);
        Py_DECREF(is_cpu_obj);
        if (cpu_flag < 0) return -1;
        if (cpu_flag) {
            is_cuda = 0;
            dev_hash = 0;
            dev_index = -1;
        } else {
            PyObject *dev = PyObject_GetAttr(tensor, g_str_device);
            if (!dev) return -1;
            PyObject *dev_type_obj = PyObject_GetAttr(dev, g_str_type);
            if (!dev_type_obj) { Py_DECREF(dev); return -1; }
            PyObject *dev_idx_obj = PyObject_GetAttr(dev, g_str_index);
            Py_DECREF(dev);
            if (!dev_idx_obj) { Py_DECREF(dev_type_obj); return -1; }

            const char *dt_str = PyUnicode_AsUTF8(dev_type_obj);
            if (!dt_str) { Py_DECREF(dev_type_obj); Py_DECREF(dev_idx_obj); return -1; }
            uint64_t h = 1469598103934665603ULL;
            for (const unsigned char *p = (const unsigned char *)dt_str; *p; p++) {
                h ^= (uint64_t)(*p);
                h *= 1099511628211ULL;
            }
            dev_hash = h | 2ULL;
            if (dev_idx_obj != Py_None) {
                dev_index = (int32_t)PyLong_AsLong(dev_idx_obj);
            }
            Py_DECREF(dev_type_obj);
            Py_DECREF(dev_idx_obj);
            if (PyErr_Occurred()) return -1;
        }
    }

    out->dev_hash = dev_hash;
    out->dev_index = dev_index;
    out->is_cuda = is_cuda;
    out->data_ptr = ptr;
    out->nbytes = nbytes;
    return 0;
}

/* ---------------- Dynamic stack for iterative add/remove ---------------- */
typedef struct ObjStack {
    PyObject **data;
    size_t len;
    size_t cap;
    PyObject *inline_buf[128];
} ObjStack;

static inline void obj_stack_init(ObjStack *st) {
    st->data = st->inline_buf;
    st->len = 0;
    st->cap = 128;
}

static inline void obj_stack_free(ObjStack *st) {
    for (size_t i = 0; i < st->len; i++) {
        Py_DECREF(st->data[i]);
    }
    if (st->data != st->inline_buf) {
        free(st->data);
    }
}

static inline int obj_stack_push(ObjStack *st, PyObject *obj) {
    if (st->len == st->cap) {
        size_t new_cap = st->cap * 2;
        PyObject **nd;
        if (st->data == st->inline_buf) {
            nd = (PyObject **)malloc(new_cap * sizeof(PyObject *));
            if (!nd) { PyErr_NoMemory(); return -1; }
            memcpy(nd, st->inline_buf, st->len * sizeof(PyObject *));
        } else {
            nd = (PyObject **)realloc(st->data, new_cap * sizeof(PyObject *));
            if (!nd) { PyErr_NoMemory(); return -1; }
        }
        st->data = nd;
        st->cap = new_cap;
    }
    Py_INCREF(obj);
    st->data[st->len++] = obj;
    return 0;
}

/* Helper to handle a child PyObject inside add(): inline hit / atomic, else push to stack */
static inline int handle_child(FastMemoryLedger *self, ObjStack *st, PyObject *v,
                               int64_t *total_delta, uintptr_t *out_id) {
    uintptr_t vid = (uintptr_t)v;
    *out_id = vid;
    Node *vn = node_get(self, vid);
    if (vn != NULL) {
        vn->refs++;
        return 0;
    }
    if (is_atomic_obj(v)) {
        int64_t vsz = py_getsizeof(v);
        if (vsz < 0) return -1;
        if (!node_insert_new(self, vid, vsz)) return -1;
        *total_delta += vsz;
        return 0;
    }
    return obj_stack_push(st, v);
}

/* ---------------- Core add_internal ---------------- */
static int ledger_add_internal(FastMemoryLedger *self, PyObject *value, uintptr_t *root_id_out) {
    uintptr_t root_id = (uintptr_t)value;
    *root_id_out = root_id;
    Node *root = node_get(self, root_id);
    if (root != NULL) {
        root->refs++;
        return 0;
    }
    if (is_atomic_obj(value)) {
        int64_t sz = py_getsizeof(value);
        if (sz < 0) return -1;
        if (!node_insert_new(self, root_id, sz)) return -1;
        self->total += sz;
        return 0;
    }

    ObjStack st;
    obj_stack_init(&st);
    int64_t total_delta = 0;
    int64_t tensor_delta = 0;
    int64_t cuda_delta = 0;

    if (obj_stack_push(&st, value) < 0) {
        obj_stack_free(&st);
        return -1;
    }

    while (st.len > 0) {
        PyObject *cur = st.data[--st.len];
        uintptr_t cid = (uintptr_t)cur;
        Node *existing = node_get(self, cid);
        if (existing != NULL) {
            existing->refs++;
            Py_DECREF(cur);
            continue;
        }
        int64_t sz = py_getsizeof(cur);
        if (sz < 0) { Py_DECREF(cur); goto error; }
        if (!node_insert_new(self, cid, sz)) { Py_DECREF(cur); goto error; }
        total_delta += sz;

        if (is_atomic_obj(cur)) {
            Py_DECREF(cur);
            continue;
        }

        PyTypeObject *tp = Py_TYPE(cur);
        if (tp == &PyTuple_Type) {
            Py_ssize_t n = PyTuple_GET_SIZE(cur);
            if (n > 0) {
                uintptr_t *ch = (uintptr_t *)malloc((size_t)n * sizeof(uintptr_t));
                if (!ch) { Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                for (Py_ssize_t i = 0; i < n; i++) {
                    PyObject *v = PyTuple_GET_ITEM(cur, i);
                    if (handle_child(self, &st, v, &total_delta, &ch[i]) < 0) {
                        free(ch);
                        Py_DECREF(cur);
                        goto error;
                    }
                }
                Node *nptr = node_get(self, cid);
                nptr->children = ch;
                nptr->n_children = (uint32_t)n;
            }
        } else if (tp == &PyList_Type) {
            Py_ssize_t n = PyList_GET_SIZE(cur);
            if (n > 0) {
                uintptr_t *ch = (uintptr_t *)malloc((size_t)n * sizeof(uintptr_t));
                if (!ch) { Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                for (Py_ssize_t i = 0; i < n; i++) {
                    PyObject *v = PyList_GET_ITEM(cur, i);
                    if (handle_child(self, &st, v, &total_delta, &ch[i]) < 0) {
                        free(ch);
                        Py_DECREF(cur);
                        goto error;
                    }
                }
                Node *nptr = node_get(self, cid);
                nptr->children = ch;
                nptr->n_children = (uint32_t)n;
            }
        } else if (tp == &PyDict_Type || PyDict_Check(cur)) {
            PyObject *cmap = PyDict_New();
            if (!cmap) { Py_DECREF(cur); goto error; }
            PyObject *k, *v;
            Py_ssize_t pos = 0;
            while (PyDict_Next(cur, &pos, &k, &v)) {
                uintptr_t kid, vid;
                if (handle_child(self, &st, k, &total_delta, &kid) < 0 ||
                    handle_child(self, &st, v, &total_delta, &vid) < 0) {
                    Py_DECREF(cmap);
                    Py_DECREF(cur);
                    goto error;
                }
                LedgerEdge *edge = ledger_edge_new(kid, vid);
                if (!edge) {
                    Py_DECREF(cmap);
                    Py_DECREF(cur);
                    goto error;
                }
                int rc = PyDict_SetItem(cmap, k, (PyObject *)edge);
                Py_DECREF(edge);
                if (rc < 0) { Py_DECREF(cmap); Py_DECREF(cur); goto error; }
            }
            Node *nptr = node_get(self, cid);
            nptr->children_map = cmap;
        } else if (PyObject_TypeCheck(cur, (PyTypeObject *)g_tensor_type)) {
            StorageKey sk;
            if (extract_tensor_storage(self, cur, cid, &sk) < 0) {
                Py_DECREF(cur);
                goto error;
            }
            int is_new = 0;
            if (storage_inc(self, &sk, &is_new) < 0) {
                Py_DECREF(cur);
                goto error;
            }
            Node *nptr = node_get(self, cid);
            nptr->has_storage = 1;
            nptr->storage = sk;
            if (is_new) {
                total_delta += sk.nbytes;
                tensor_delta += sk.nbytes;
                if (sk.is_cuda) {
                    cuda_delta += sk.nbytes;
                }
            }
        } else {
            TypeCacheEntry *tce = type_cache_get(tp, cur);
            if (!tce) { Py_DECREF(cur); goto error; }
            if (tce->is_dc) {
                if (tce->has_dict) {
                    PyObject *attrs = PyObject_GenericGetDict(cur, NULL);
                    if (!attrs) { Py_DECREF(cur); goto error; }
                    uintptr_t aid = (uintptr_t)attrs;
                    uintptr_t *ch = (uintptr_t *)malloc(sizeof(uintptr_t));
                    if (!ch) { Py_DECREF(attrs); Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                    ch[0] = aid;
                    Node *nptr = node_get(self, cid);
                    nptr->children = ch;
                    nptr->n_children = 1;

                    Node *an = node_get(self, aid);
                    if (an != NULL) {
                        an->refs++;
                    } else {
                        int64_t asz = py_getsizeof(attrs);
                        if (asz < 0) { Py_DECREF(attrs); Py_DECREF(cur); goto error; }
                        Node *anode = node_insert_new(self, aid, asz);
                        if (!anode) { Py_DECREF(attrs); Py_DECREF(cur); goto error; }
                        anode->has_owner = 1;
                        anode->owner_type = tp;
                        total_delta += asz;

                        /* Register weakref in self->class_dicts[tp][aid] */
                        PyObject *members = PyDict_GetItemWithError(self->class_dicts, (PyObject *)tp);
                        if (!members) {
                            if (PyErr_Occurred()) { Py_DECREF(attrs); Py_DECREF(cur); goto error; }
                            members = PyDict_New();
                            if (!members) { Py_DECREF(attrs); Py_DECREF(cur); goto error; }
                            if (PyDict_SetItem(self->class_dicts, (PyObject *)tp, members) < 0) {
                                Py_DECREF(members); Py_DECREF(attrs); Py_DECREF(cur); goto error;
                            }
                            Py_DECREF(members);
                        }
                        PyObject *wr = PyWeakref_NewRef(cur, NULL);
                        if (!wr) { Py_DECREF(attrs); Py_DECREF(cur); goto error; }
                        PyObject *aid_obj = PyLong_FromUnsignedLongLong((unsigned long long)aid);
                        if (!aid_obj) { Py_DECREF(wr); Py_DECREF(attrs); Py_DECREF(cur); goto error; }
                        int rc = PyDict_SetItem(members, aid_obj, wr);
                        Py_DECREF(aid_obj);
                        Py_DECREF(wr);
                        if (rc < 0) { Py_DECREF(attrs); Py_DECREF(cur); goto error; }

                        Py_ssize_t nd = PyDict_Size(attrs);
                        if (nd > 0) {
                            uintptr_t *ach = (uintptr_t *)malloc((size_t)(2 * nd) * sizeof(uintptr_t));
                            if (!ach) { Py_DECREF(attrs); Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                            PyObject *k, *v;
                            Py_ssize_t pos = 0, idx = 0;
                            while (PyDict_Next(attrs, &pos, &k, &v)) {
                                if (handle_child(self, &st, k, &total_delta, &ach[idx]) < 0 ||
                                    handle_child(self, &st, v, &total_delta, &ach[idx + 1]) < 0) {
                                    free(ach); Py_DECREF(attrs); Py_DECREF(cur); goto error;
                                }
                                idx += 2;
                            }
                            Node *aptr = node_get(self, aid);
                            aptr->children = ach;
                            aptr->n_children = (uint32_t)idx;
                        }
                    }
                    Py_DECREF(attrs);
                } else {
                    Py_ssize_t nf = tce->n_fields;
                    if (nf > 0) {
                        uintptr_t *ch = (uintptr_t *)malloc((size_t)nf * sizeof(uintptr_t));
                        if (!ch) { Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                        for (Py_ssize_t i = 0; i < nf; i++) {
                            Py_ssize_t off = tce->slot_offsets[i];
                            PyObject *v = NULL;
                            int borrowed = 0;
                            if (off >= 0) {
                                v = *(PyObject **)((char *)cur + off);
                                if (v != NULL) {
                                    borrowed = 1;
                                }
                            }
                            if (!borrowed) {
                                v = PyObject_GetAttr(cur, tce->field_names[i]);
                                if (!v) { free(ch); Py_DECREF(cur); goto error; }
                            }
                            int rc = handle_child(self, &st, v, &total_delta, &ch[i]);
                            if (!borrowed) Py_DECREF(v);
                            if (rc < 0) { free(ch); Py_DECREF(cur); goto error; }
                        }
                        Node *nptr = node_get(self, cid);
                        nptr->children = ch;
                        nptr->n_children = (uint32_t)nf;
                    }
                }
            } else if (PyTuple_Check(cur) || PyList_Check(cur) || PyAnySet_Check(cur)) {
                PyObject *it = PyObject_GetIter(cur);
                if (!it) { Py_DECREF(cur); goto error; }
                Py_ssize_t cap = 8, len = 0;
                uintptr_t *ch = (uintptr_t *)malloc((size_t)cap * sizeof(uintptr_t));
                if (!ch) { Py_DECREF(it); Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                PyObject *item;
                while ((item = PyIter_Next(it)) != NULL) {
                    if (len == cap) {
                        cap *= 2;
                        uintptr_t *nch = (uintptr_t *)realloc(ch, (size_t)cap * sizeof(uintptr_t));
                        if (!nch) { Py_DECREF(item); free(ch); Py_DECREF(it); Py_DECREF(cur); PyErr_NoMemory(); goto error; }
                        ch = nch;
                    }
                    int rc = handle_child(self, &st, item, &total_delta, &ch[len]);
                    Py_DECREF(item);
                    if (rc < 0) { free(ch); Py_DECREF(it); Py_DECREF(cur); goto error; }
                    len++;
                }
                Py_DECREF(it);
                if (PyErr_Occurred()) { free(ch); Py_DECREF(cur); goto error; }
                if (len > 0) {
                    Node *nptr = node_get(self, cid);
                    nptr->children = ch;
                    nptr->n_children = (uint32_t)len;
                } else {
                    free(ch);
                }
            }
        }
        Py_DECREF(cur);
    }

    self->total += total_delta;
    self->tensor_bytes += tensor_delta;
    self->cuda_bytes += cuda_delta;
    obj_stack_free(&st);
    return 0;

error:
    self->total += total_delta;
    self->tensor_bytes += tensor_delta;
    self->cuda_bytes += cuda_delta;
    obj_stack_free(&st);
    return -1;
}

/* ---------------- Core remove_internal ---------------- */
typedef struct IdStack {
    uintptr_t *data;
    size_t len;
    size_t cap;
    uintptr_t inline_buf[256];
} IdStack;

static inline void id_stack_init(IdStack *st) {
    st->data = st->inline_buf;
    st->len = 0;
    st->cap = 256;
}

static inline void id_stack_free(IdStack *st) {
    if (st->data != st->inline_buf) free(st->data);
}

static inline int id_stack_push(IdStack *st, uintptr_t id) {
    if (st->len == st->cap) {
        size_t new_cap = st->cap * 2;
        uintptr_t *nd;
        if (st->data == st->inline_buf) {
            nd = (uintptr_t *)malloc(new_cap * sizeof(uintptr_t));
            if (!nd) { PyErr_NoMemory(); return -1; }
            memcpy(nd, st->inline_buf, st->len * sizeof(uintptr_t));
        } else {
            nd = (uintptr_t *)realloc(st->data, new_cap * sizeof(uintptr_t));
            if (!nd) { PyErr_NoMemory(); return -1; }
        }
        st->data = nd;
        st->cap = new_cap;
    }
    st->data[st->len++] = id;
    return 0;
}

static int ledger_remove_internal(FastMemoryLedger *self, uintptr_t identity) {
    Node *root = node_get(self, identity);
    if (!root) {
        PyErr_SetString(PyExc_KeyError, "Node identity not found in MemoryLedger");
        return -1;
    }
    if (root->refs > 1) {
        root->refs--;
        return 0;
    }

    IdStack st;
    id_stack_init(&st);
    if (id_stack_push(&st, identity) < 0) {
        id_stack_free(&st);
        return -1;
    }

    int64_t total_delta = 0;
    int64_t tensor_delta = 0;
    int64_t cuda_delta = 0;

    while (st.len > 0) {
        uintptr_t cid = st.data[--st.len];
        size_t mask = self->node_cap - 1;
        size_t idx = (size_t)hash_u64((uint64_t)cid) & mask;
        Node *nodes = self->nodes;
        while (nodes[idx].id != cid && nodes[idx].id != 0) {
            idx = (idx + 1) & mask;
        }
        if (nodes[idx].id == 0) continue;
        Node *n = &nodes[idx];
        if (n->refs > 1) {
            n->refs--;
            continue;
        }
        /* Copy fields before deleting slot */
        int64_t nsz = n->size;
        uint8_t has_storage = n->has_storage;
        StorageKey sk = n->storage;
        uint8_t has_owner = n->has_owner;
        PyTypeObject *owner_type = n->owner_type;
        uintptr_t *ch = n->children;
        uint32_t n_ch = n->n_children;
        PyObject *cmap = n->children_map;

        node_delete_slot(self, idx);
        total_delta += nsz;

        if (has_storage) {
            if (storage_dec(self, &sk)) {
                total_delta += sk.nbytes;
                tensor_delta += sk.nbytes;
                if (sk.is_cuda) cuda_delta += sk.nbytes;
            }
        }
        if (has_owner) {
            PyObject *members = PyDict_GetItemWithError(self->class_dicts, (PyObject *)owner_type);
            if (members) {
                PyObject *cid_obj = PyLong_FromUnsignedLongLong((unsigned long long)cid);
                if (cid_obj) {
                    PyDict_DelItem(members, cid_obj);
                    Py_DECREF(cid_obj);
                    if (PyDict_Size(members) == 0) {
                        PyDict_DelItem(self->class_dicts, (PyObject *)owner_type);
                    }
                }
                PyErr_Clear();
            }
        }
        if (ch != NULL) {
            for (uint32_t i = 0; i < n_ch; i++) {
                uintptr_t child_id = ch[i];
                Node *cn = node_get(self, child_id);
                if (cn != NULL) {
                    if (cn->refs > 1) {
                        cn->refs--;
                    } else if (id_stack_push(&st, child_id) < 0) {
                        free(ch);
                        Py_XDECREF(cmap);
                        id_stack_free(&st);
                        return -1;
                    }
                }
            }
            free(ch);
        }
        if (cmap != NULL) {
            PyObject *k, *edge_obj;
            Py_ssize_t pos = 0;
            while (PyDict_Next(cmap, &pos, &k, &edge_obj)) {
                LedgerEdge *edge = (LedgerEdge *)edge_obj;
                uintptr_t kid = edge->kid;
                uintptr_t vid = edge->vid;
                Node *kn = node_get(self, kid);
                if (kn != NULL) {
                    if (kn->refs > 1) kn->refs--;
                    else if (id_stack_push(&st, kid) < 0) {
                        Py_DECREF(cmap);
                        id_stack_free(&st);
                        return -1;
                    }
                }
                Node *vn = node_get(self, vid);
                if (vn != NULL) {
                    if (vn->refs > 1) vn->refs--;
                    else if (id_stack_push(&st, vid) < 0) {
                        Py_DECREF(cmap);
                        id_stack_free(&st);
                        return -1;
                    }
                }
            }
            Py_DECREF(cmap);
        }
    }

    self->total -= total_delta;
    self->tensor_bytes -= tensor_delta;
    self->cuda_bytes -= cuda_delta;
    id_stack_free(&st);
    return 0;
}

/* ---------------- Python methods ---------------- */
static int ledger_init(FastMemoryLedger *self, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"fallback", NULL};
    PyObject *fb = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|O", kwlist, &fb)) {
        return -1;
    }
    if (self->nodes) {
        /* Re-init cleanup */
        for (size_t i = 0; i < self->node_cap; i++) {
            if (self->nodes[i].id != 0) {
                free(self->nodes[i].children);
                Py_XDECREF(self->nodes[i].children_map);
            }
        }
        free(self->nodes);
        self->nodes = NULL;
    }
    free(self->storages);
    self->storages = NULL;
    Py_XDECREF(self->class_dicts);
    Py_XDECREF((PyObject *)self->fallback);

    self->node_cap = 0;
    self->node_len = 0;
    self->storage_cap = 0;
    self->storage_len = 0;
    self->total = 0;
    self->tensor_bytes = 0;
    self->cuda_bytes = 0;
    self->class_dicts = PyDict_New();
    if (!self->class_dicts) return -1;
    if (fb != Py_None) {
        if (!PyObject_TypeCheck(fb, &FastMemoryLedgerType)) {
            PyErr_SetString(PyExc_TypeError, "fallback must be a MemoryLedger or None");
            return -1;
        }
        Py_INCREF(fb);
        self->fallback = (FastMemoryLedger *)fb;
    } else {
        self->fallback = NULL;
    }
    return 0;
}

static void ledger_dealloc(FastMemoryLedger *self) {
    if (self->nodes) {
        for (size_t i = 0; i < self->node_cap; i++) {
            if (self->nodes[i].id != 0) {
                free(self->nodes[i].children);
                Py_XDECREF(self->nodes[i].children_map);
            }
        }
        free(self->nodes);
    }
    free(self->storages);
    Py_XDECREF(self->class_dicts);
    Py_XDECREF((PyObject *)self->fallback);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *ledger_add(FastMemoryLedger *self, PyObject *value) {
    uintptr_t root_id = 0;
    if (ledger_add_internal(self, value, &root_id) < 0) return NULL;
    return PyLong_FromUnsignedLongLong((unsigned long long)root_id);
}

static PyObject *ledger_remove(FastMemoryLedger *self, PyObject *id_obj) {
    unsigned long long uid = PyLong_AsUnsignedLongLong(id_obj);
    if (PyErr_Occurred()) return NULL;
    if (ledger_remove_internal(self, (uintptr_t)uid) < 0) return NULL;
    Py_RETURN_NONE;
}

static int ledger_resize_internal(FastMemoryLedger *self, PyObject *value) {
    Node *n = node_get(self, (uintptr_t)value);
    if (n != NULL) {
        int64_t sz = py_getsizeof(value);
        if (sz < 0) return -1;
        self->total += sz - n->size;
        n->size = sz;
    }
    return 0;
}

static PyObject *ledger_resize(FastMemoryLedger *self, PyObject *value) {
    if (ledger_resize_internal(self, value) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *ledger_mapping_changed(FastMemoryLedger *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "mapping_changed takes exactly 2 arguments (mapping, key)");
        return NULL;
    }
    PyObject *mapping = args[0];
    PyObject *key = args[1];
    Node *node = node_get(self, (uintptr_t)mapping);
    if (node == NULL || node->children_map == NULL) {
        Py_RETURN_NONE;
    }
    PyObject *cmap = node->children_map;
    Py_INCREF(cmap); /* keep alive across potential node_table_grow */

    PyObject *prev = PyDict_GetItemWithError(cmap, key);
    if (!prev && PyErr_Occurred()) { Py_DECREF(cmap); return NULL; }
    Py_XINCREF(prev);

    int has_key = 0;
    PyObject *val = NULL;
    if (PyDict_Check(mapping)) {
        val = PyDict_GetItemWithError(mapping, key);
        if (!val && PyErr_Occurred()) { Py_XDECREF(prev); Py_DECREF(cmap); return NULL; }
        if (val != NULL) {
            has_key = 1;
            Py_INCREF(val);
        }
    } else {
        has_key = PyMapping_HasKey(mapping, key);
        if (has_key > 0) {
            val = PyObject_GetItem(mapping, key);
            if (!val) { Py_XDECREF(prev); Py_DECREF(cmap); return NULL; }
        }
    }

    if (has_key) {
        if (prev == NULL) {
            uintptr_t kid = 0, vid = 0;
            if (ledger_add_internal(self, key, &kid) < 0 ||
                ledger_add_internal(self, val, &vid) < 0) {
                Py_DECREF(val); Py_DECREF(cmap); return NULL;
            }
            LedgerEdge *edge = ledger_edge_new(kid, vid);
            if (!edge) { Py_DECREF(val); Py_DECREF(cmap); return NULL; }
            int rc = PyDict_SetItem(cmap, key, (PyObject *)edge);
            Py_DECREF(edge);
            if (rc < 0) { Py_DECREF(val); Py_DECREF(cmap); return NULL; }
        } else {
            LedgerEdge *edge = (LedgerEdge *)prev;
            uintptr_t prev_vid = edge->vid;
            if (prev_vid != (uintptr_t)val) {
                uintptr_t vid = 0;
                if (ledger_add_internal(self, val, &vid) < 0) {
                    Py_DECREF(val); Py_DECREF(prev); Py_DECREF(cmap); return NULL;
                }
                /* Update edge in-place: zero allocation, zero dict re-hash */
                edge->vid = vid;
                if (ledger_remove_internal(self, prev_vid) < 0) {
                    Py_DECREF(val); Py_DECREF(prev); Py_DECREF(cmap); return NULL;
                }
            }
        }
        Py_DECREF(val);
    } else if (prev != NULL) {
        LedgerEdge *edge = (LedgerEdge *)prev;
        uintptr_t prev_kid = edge->kid;
        uintptr_t prev_vid = edge->vid;
        if (PyDict_DelItem(cmap, key) < 0) {
            Py_DECREF(prev); Py_DECREF(cmap); return NULL;
        }
        if (ledger_remove_internal(self, prev_kid) < 0 ||
            ledger_remove_internal(self, prev_vid) < 0) {
            Py_DECREF(prev); Py_DECREF(cmap); return NULL;
        }
    }

    Py_XDECREF(prev);
    Py_DECREF(cmap);
    if (ledger_resize_internal(self, mapping) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *ledger_refresh_metadata_sizes(FastMemoryLedger *self, PyObject *Py_UNUSED(ignored)) {
    PyObject *cls, *members;
    Py_ssize_t pos = 0;
    while (PyDict_Next(self->class_dicts, &pos, &cls, &members)) {
        PyObject *id_obj, *ref;
        Py_ssize_t mpos = 0;
        while (PyDict_Next(members, &mpos, &id_obj, &ref)) {
            PyObject *value = PyWeakref_GetObject(ref);
            if (value != NULL && value != Py_None) {
                Py_INCREF(value);
                PyObject *d = PyObject_GenericGetDict(value, NULL);
                Py_DECREF(value);
                if (!d) return NULL;
                int64_t sz = py_getsizeof(d);
                Py_DECREF(d);
                if (sz < 0) return NULL;
                uintptr_t aid = (uintptr_t)PyLong_AsUnsignedLongLong(id_obj);
                Node *an = node_get(self, aid);
                if (an != NULL && sz != an->size) {
                    PyObject *cid_obj, *oref;
                    Py_ssize_t opos = 0;
                    while (PyDict_Next(members, &opos, &cid_obj, &oref)) {
                        PyObject *inst = PyWeakref_GetObject(oref);
                        if (inst != NULL && inst != Py_None) {
                            Py_INCREF(inst);
                            PyObject *od = PyObject_GenericGetDict(inst, NULL);
                            Py_DECREF(inst);
                            if (!od) return NULL;
                            int rc = ledger_resize_internal(self, od);
                            Py_DECREF(od);
                            if (rc < 0) return NULL;
                        }
                    }
                }
                break;
            }
        }
    }
    Py_RETURN_NONE;
}

static PyObject *ledger_delta_bytes(FastMemoryLedger *self, PyObject *other_obj) {
    if (!PyObject_TypeCheck(other_obj, &FastMemoryLedgerType)) {
        PyErr_SetString(PyExc_TypeError, "Expected FastMemoryLedger");
        return NULL;
    }
    FastMemoryLedger *other = (FastMemoryLedger *)other_obj;
    int64_t delta = 0;
    for (size_t i = 0; i < self->node_cap; i++) {
        uintptr_t id = self->nodes[i].id;
        if (id != 0 && node_get(other, id) == NULL) {
            delta += self->nodes[i].size;
        }
    }
    for (size_t i = 0; i < self->storage_cap; i++) {
        if (self->storages[i].occupied && !storage_contains(other, &self->storages[i].key)) {
            delta += self->storages[i].key.nbytes;
        }
    }
    return PyLong_FromLongLong(delta);
}

/* ---------------- Properties ---------------- */
static PyObject *get_total(FastMemoryLedger *self, void *closure) {
    (void)closure;
    return PyLong_FromLongLong(self->total);
}
static PyObject *get_tensor_bytes(FastMemoryLedger *self, void *closure) {
    (void)closure;
    return PyLong_FromLongLong(self->tensor_bytes);
}
static PyObject *get_cuda_bytes(FastMemoryLedger *self, void *closure) {
    (void)closure;
    return PyLong_FromLongLong(self->cuda_bytes);
}
static PyObject *get_node_count(FastMemoryLedger *self, void *closure) {
    (void)closure;
    return PyLong_FromSize_t(self->node_len);
}
static PyObject *get_storage_count(FastMemoryLedger *self, void *closure) {
    (void)closure;
    return PyLong_FromSize_t(self->storage_len);
}

static PyGetSetDef ledger_getset[] = {
    {"total", (getter)get_total, NULL, "Total tracked bytes", NULL},
    {"tensor_bytes", (getter)get_tensor_bytes, NULL, "Total tensor storage bytes", NULL},
    {"cuda_bytes", (getter)get_cuda_bytes, NULL, "Total CUDA tensor storage bytes", NULL},
    {"node_count", (getter)get_node_count, NULL, "Tracked object node count", NULL},
    {"storage_count", (getter)get_storage_count, NULL, "Tracked unique storage count", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyMethodDef ledger_methods[] = {
    {"add", (PyCFunction)ledger_add, METH_O, "Add object subtree to ledger"},
    {"remove", (PyCFunction)ledger_remove, METH_O, "Remove object subtree by identity"},
    {"resize", (PyCFunction)ledger_resize, METH_O, "Refresh tracked size of one object"},
    {"mapping_changed", (PyCFunction)(void (*)(void))ledger_mapping_changed, METH_FASTCALL, "Refresh one mapping key"},
    {"refresh_metadata_sizes", (PyCFunction)ledger_refresh_metadata_sizes, METH_NOARGS, "Refresh split-dict sizes"},
    {"delta_bytes", (PyCFunction)ledger_delta_bytes, METH_O, "Exact bytes in self not in other ledger"},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject FastMemoryLedgerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_accounting_ext.FastMemoryLedger",
    .tp_basicsize = sizeof(FastMemoryLedger),
    .tp_dealloc = (destructor)ledger_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "C-accelerated exact MemoryLedger",
    .tp_methods = ledger_methods,
    .tp_getset = ledger_getset,
    .tp_init = (initproc)ledger_init,
    .tp_new = PyType_GenericNew,
};

static PyModuleDef ext_module = {
    PyModuleDef_HEAD_INIT,
    "_accounting_ext",
    "C-accelerated MemoryLedger for SuPr-KV",
    -1,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__accounting_ext(void) {
    PyObject *sys_mod = PyImport_ImportModule("sys");
    if (!sys_mod) return NULL;
    g_fn_getsizeof = PyObject_GetAttrString(sys_mod, "getsizeof");
    Py_DECREF(sys_mod);
    if (!g_fn_getsizeof) return NULL;

    PyObject *dc_mod = PyImport_ImportModule("dataclasses");
    if (!dc_mod) return NULL;
    g_fn_is_dataclass = PyObject_GetAttrString(dc_mod, "is_dataclass");
    Py_DECREF(dc_mod);
    if (!g_fn_is_dataclass) return NULL;

    PyObject *torch_mod = PyImport_ImportModule("torch");
    if (!torch_mod) return NULL;
    g_tensor_type = PyObject_GetAttrString(torch_mod, "Tensor");
    g_dtype_type = PyObject_GetAttrString(torch_mod, "dtype");
    PyObject *sample_dtype = PyObject_GetAttrString(torch_mod, "float16");
    PyObject *empty_fn = PyObject_GetAttrString(torch_mod, "empty");
    Py_DECREF(torch_mod);
    if (!g_tensor_type || !g_dtype_type || !sample_dtype || !empty_fn) {
        Py_XDECREF(sample_dtype);
        Py_XDECREF(empty_fn);
        return NULL;
    }

    /* Calibrate exact sys.getsizeof constants for CPython build */
    g_sz_none = py_getsizeof_slow(Py_None);
    g_sz_bool = py_getsizeof_slow(Py_True);
    PyObject *f1 = PyFloat_FromDouble(1.0);
    PyObject *i0 = PyLong_FromLong(0);
    PyObject *i1 = PyLong_FromLong(1);
    PyObject *im1 = PyLong_FromLong(-1);
    PyObject *t0 = PyTuple_New(0);
    PyObject *t1 = PyTuple_Pack(1, Py_None);
    PyObject *sample_tensor = PyObject_CallOneArg(empty_fn, i0);
    Py_DECREF(empty_fn);
    if (!f1 || !i0 || !i1 || !im1 || !t0 || !t1 || !sample_tensor) {
        Py_XDECREF(f1); Py_XDECREF(i0); Py_XDECREF(i1); Py_XDECREF(im1);
        Py_XDECREF(t0); Py_XDECREF(t1); Py_XDECREF(sample_tensor); Py_DECREF(sample_dtype);
        return NULL;
    }
    g_sz_float = py_getsizeof_slow(f1);
    int64_t sz_i0 = py_getsizeof_slow(i0);
    int64_t sz_i1 = py_getsizeof_slow(i1);
    int64_t sz_im1 = py_getsizeof_slow(im1);
    g_sz_small_int = (sz_i0 == sz_i1 && sz_i1 == sz_im1) ? sz_i1 : -1;
    g_sz_tuple_base = py_getsizeof_slow(t0);
    g_sz_tuple_item = py_getsizeof_slow(t1) - g_sz_tuple_base;
    g_sz_dtype = py_getsizeof_slow(sample_dtype);
    g_sz_tensor = py_getsizeof_slow(sample_tensor);
    Py_DECREF(f1); Py_DECREF(i0); Py_DECREF(i1); Py_DECREF(im1);
    Py_DECREF(t0); Py_DECREF(t1); Py_DECREF(sample_tensor); Py_DECREF(sample_dtype);
    if (g_sz_none < 0 || g_sz_bool < 0 || g_sz_float < 0 || g_sz_tuple_base < 0 ||
        g_sz_tuple_item < 0 || g_sz_dtype < 0 || g_sz_tensor < 0) {
        return NULL;
    }

    g_str_untyped_storage = PyUnicode_InternFromString("untyped_storage");
    g_str_data_ptr = PyUnicode_InternFromString("data_ptr");
    g_str_nbytes = PyUnicode_InternFromString("nbytes");
    g_str_is_cuda = PyUnicode_InternFromString("is_cuda");
    g_str_is_cpu = PyUnicode_InternFromString("is_cpu");
    g_str_get_device = PyUnicode_InternFromString("get_device");
    g_str_device = PyUnicode_InternFromString("device");
    g_str_type = PyUnicode_InternFromString("type");
    g_str_index = PyUnicode_InternFromString("index");
    g_str_dc_fields = PyUnicode_InternFromString("__dataclass_fields__");
    g_str_dict = PyUnicode_InternFromString("__dict__");

    if (PyType_Ready(&LedgerEdgeType) < 0) return NULL;
    if (PyType_Ready(&FastMemoryLedgerType) < 0) return NULL;
    PyObject *m = PyModule_Create(&ext_module);
    if (!m) return NULL;
    Py_INCREF(&FastMemoryLedgerType);
    if (PyModule_AddObject(m, "FastMemoryLedger", (PyObject *)&FastMemoryLedgerType) < 0) {
        Py_DECREF(&FastMemoryLedgerType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
