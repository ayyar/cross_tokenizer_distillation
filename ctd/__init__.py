"""Cross-tokenizer distillation study core library.

Modules:
    bpb        - bits-per-byte scoring of causal LMs over documents
    tokenspans - exact byte spans of byte-level-BPE tokens; common-boundary detection
    data       - deterministic document splits, byte budgets, sequence packing
    stats      - paired per-document BPB differences with bootstrap CIs
"""
