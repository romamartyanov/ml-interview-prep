import numpy as np


class BlockAllocator:
    """Hands out fixed-size KV blocks by id from a free list."""

    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.free_list = list(range(num_blocks))   # ids of free blocks

    def allocate(self):
        # return a free block id; raise MemoryError when none is left
        raise NotImplementedError

    def free(self, block_id):
        # give the block back so it can be reused
        raise NotImplementedError

    def num_free(self):
        raise NotImplementedError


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
        # k, v: (d,). Write them at the next position of seq_id.
        # Take a new block only when the last one is full (or the sequence is new).
        # If no block is free, raise MemoryError and leave the cache unchanged.
        raise NotImplementedError

    def gather(self, seq_id):
        # return (K, V), each (length, d), in token order, read through the block table
        raise NotImplementedError

    def free(self, seq_id):
        # give all blocks of seq_id back to the allocator and forget the sequence
        raise NotImplementedError

    def waste_ratio(self):
        # empty slots in allocated blocks / all slots in allocated blocks (0.0 if nothing is allocated)
        raise NotImplementedError
