// Slot metadata only. The caller owns the payloads and serializes access.
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    uint32_t layer, expert;
    uint64_t nbytes, pin_epoch;
    int32_t prev, next;
} Slot;

typedef struct {
    uint64_t max_bytes, cur_bytes;
    uint32_t capacity, mask;
    int32_t head, tail, free_head;
    int32_t *table;
    Slot *slots;
} Pool;

static uint32_t home(const Pool *p, uint32_t layer, uint32_t expert) {
    // SplitMix64 finalizer: both halves of the key affect the low bits.
    uint64_t x = ((uint64_t)layer << 32) | expert;
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (uint32_t)(x ^ (x >> 31)) & p->mask;
}

static uint32_t bucket(const Pool *p, uint32_t layer, uint32_t expert) {
    uint32_t i = home(p, layer, expert);
    while (p->table[i] >= 0) {
        const Slot *s = &p->slots[p->table[i]];
        if (s->layer == layer && s->expert == expert) break;
        i = (i + 1) & p->mask;
    }
    return i;
}

// Close the probe chain after deletion. Tombstones would eventually fill the
// table during long decodes, even with very few resident experts.
static void erase(Pool *p, const Slot *s) {
    uint32_t hole = bucket(p, s->layer, s->expert);
    for (uint32_t i = (hole + 1) & p->mask; p->table[i] >= 0; i = (i + 1) & p->mask) {
        Slot *next = &p->slots[p->table[i]];
        uint32_t start = home(p, next->layer, next->expert);
        if (((hole - start) & p->mask) < ((i - start) & p->mask)) {
            p->table[hole] = p->table[i];
            hole = i;
        }
    }
    p->table[hole] = -1;
}

static void detach(Pool *p, Slot *s) {
    if (s->prev >= 0) p->slots[s->prev].next = s->next;
    else p->head = s->next;
    if (s->next >= 0) p->slots[s->next].prev = s->prev;
    else p->tail = s->prev;
}

static void prepend(Pool *p, int32_t id) {
    Slot *s = &p->slots[id];
    s->prev = -1;
    s->next = p->head;
    if (p->head >= 0) p->slots[p->head].prev = id;
    else p->tail = id;
    p->head = id;
}

void lru_clear(Pool *p) {
    p->head = p->tail = -1;
    p->cur_bytes = 0;
    p->free_head = 0;
    memset(p->table, 0xff, ((size_t)p->mask + 1) * sizeof(*p->table));
    for (uint32_t i = 0; i < p->capacity; i++) {
        p->slots[i].next = i + 1 == p->capacity ? -1 : (int32_t)(i + 1);
    }
}

void lru_destroy(Pool *p) {
    if (!p) return;
    free(p->slots);
    free(p->table);
    free(p);
}

Pool *lru_create(uint64_t max_bytes, uint32_t max_slots) {
    if (!max_slots || max_slots > INT32_MAX) return NULL;
    Pool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    size_t size = 2;
    while (size < (size_t)max_slots * 2) size *= 2;
    p->max_bytes = max_bytes;
    p->capacity = max_slots;
    p->mask = (uint32_t)(size - 1);
    p->slots = calloc(max_slots, sizeof(*p->slots));
    p->table = calloc(size, sizeof(*p->table));
    if (!p->slots || !p->table) {
        lru_destroy(p);
        return NULL;
    }
    lru_clear(p);
    return p;
}

uint64_t lru_bytes(const Pool *p) { return p->cur_bytes; }

int32_t lru_lookup(Pool *p, uint32_t layer, uint32_t expert, uint64_t pin_epoch) {
    int32_t id = p->table[bucket(p, layer, expert)];
    if (id >= 0) {
        Slot *s = &p->slots[id];
        s->pin_epoch = pin_epoch;
        detach(p, s);
        prepend(p, id);
    }
    return id;
}

int32_t lru_prepare_insert(Pool *p, uint32_t layer, uint32_t expert, uint64_t nbytes,
                           uint64_t pin_epoch, int32_t *evicted, int32_t max_evict,
                           int32_t *num_evicted) {
    *num_evicted = 0;
    if (nbytes > p->max_bytes) return -1;
    int32_t hit = lru_lookup(p, layer, expert, pin_epoch);
    if (hit >= 0) return hit;
    while (p->free_head < 0 || p->cur_bytes > p->max_bytes - nbytes) {
        int32_t id = p->tail;
        if (id < 0 || *num_evicted >= max_evict) return -1;
        Slot *s = &p->slots[id];
        // Every lookup/insert promotes to head. With monotonically increasing
        // epochs, a pinned tail implies every remaining entry is pinned.
        if (pin_epoch && s->pin_epoch == pin_epoch) return -1;
        erase(p, s);
        detach(p, s);
        p->cur_bytes -= s->nbytes;
        s->next = p->free_head;
        p->free_head = id;
        evicted[(*num_evicted)++] = id;
    }
    int32_t id = p->free_head;
    Slot *s = &p->slots[id];
    p->free_head = s->next;
    *s = (Slot){.layer = layer, .expert = expert, .nbytes = nbytes,
                .pin_epoch = pin_epoch};
    p->table[bucket(p, layer, expert)] = id;
    prepend(p, id);
    p->cur_bytes += nbytes;
    return id;
}

int lru_pread_exact(int fd, void *dst, uint64_t nbytes, uint64_t offset) {
    if (offset > INT64_MAX || nbytes > INT64_MAX - offset) {
        errno = EOVERFLOW;
        return -1;
    }
    while (nbytes) {
        size_t want = nbytes > INT_MAX ? INT_MAX : (size_t)nbytes;
        ssize_t got = pread(fd, dst, want, (off_t)offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            if (!got) errno = EIO;
            return -1;
        }
        dst = (uint8_t *)dst + got;
        offset += got;
        nbytes -= got;
    }
    return 0;
}

int lru_set_nocache(int fd, int enable) {
#ifdef __APPLE__
    int result = fcntl(fd, F_NOCACHE, !!enable);
    if (fcntl(fd, F_RDAHEAD, !enable) < 0) return -1;
    return result;
#else
    (void)fd;
    (void)enable;
    return 0;
#endif
}
