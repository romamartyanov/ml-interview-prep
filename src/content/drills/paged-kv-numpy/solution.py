import numpy as np


class BlockAllocator:
    """Hands out fixed-size KV blocks by id from a free list."""

    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.free_list = list(range(num_blocks))   # ids of free blocks

    def allocate(self):
        if not self.free_list:
            raise MemoryError("out of KV blocks")
        return self.free_list.pop()

    def free(self, block_id):
        self.free_list.append(block_id)

    def num_free(self):
        return len(self.free_list)


class PagedKVCache:
    """K and V for many sequences, stored in blocks of `block_size` tokens."""

    def __init__(self, num_blocks, block_size, d):
        self.block_size = block_size
        self.k_pool = np.zeros((num_blocks, block_size, d))   # physical blocks
        self.v_pool = np.zeros((num_blocks, block_size, d))
        self.allocator = BlockAllocator(num_blocks)
        self.block_tables = {}   # seq_id -> list of physical block ids, in order
        self.lengths = {}        # seq_id -> number of tokens stored

    def append_token(self, seq_id, k, v):
        table = self.block_tables.get(seq_id, [])
        n = self.lengths.get(seq_id, 0)
        offset = n % self.block_size
        if offset == 0:                       # last block full (or no block yet)
            table = table + [self.allocator.allocate()]   # may raise; nothing changed yet
        block = table[-1]
        self.k_pool[block, offset] = k
        self.v_pool[block, offset] = v
        self.block_tables[seq_id] = table
        self.lengths[seq_id] = n + 1

    def gather(self, seq_id):
        n = self.lengths[seq_id]
        table = self.block_tables[seq_id]
        K = self.k_pool[table].reshape(-1, self.k_pool.shape[-1])[:n]
        V = self.v_pool[table].reshape(-1, self.v_pool.shape[-1])[:n]
        return K, V

    def free(self, seq_id):
        for b in self.block_tables.pop(seq_id, []):
            self.allocator.free(b)
        self.lengths.pop(seq_id, None)

    def waste_ratio(self):
        slots = sum(len(t) for t in self.block_tables.values()) * self.block_size
        if slots == 0:
            return 0.0
        return (slots - sum(self.lengths.values())) / slots
