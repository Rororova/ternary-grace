import torch


class _SeqInfo:
    def __init__(self, seqlen):
        self.seqlen = torch.tensor(seqlen, dtype=torch.int32)

    def to(self, device):
        self.seqlen = self.seqlen.to(device)
        return self


class BlockDiagonalCausalWithOffsetPaddedKeysMask:
    def __init__(self, q, k, pad):
        self.q_seqinfo, self.k_seqinfo, self.kv_padding = _SeqInfo(q), _SeqInfo(k), pad

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen, kv_padding):
        assert len(q_seqlen) == 1, "shim supports batch size 1"
        return cls(list(q_seqlen), list(kv_seqlen), kv_padding)
