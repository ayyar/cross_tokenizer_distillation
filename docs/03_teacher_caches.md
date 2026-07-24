# Teacher caches: one per arm, sized by teacher tokens

![teacher caches](diagrams/teacher_caches.svg)

*Source: [diagrams/teacher_caches.dot](diagrams/teacher_caches.dot). Full
detail in [the proposal](../cross_tokenizer_distillation_proposal.md) §3.1.*

## Why not one shared top-k cache?

The original v1 plan cached top-32 logprobs + one scalar remainder for all
arms. Review showed that single cache is mathematically insufficient — the
losses need *different sufficient statistics*:

| Arm | Why top-k + scalar remainder fails | What it needs instead |
|---|---|---|
| A2 ULD | Wasserstein over **sorted full distributions**: the tail's *shape* matters, not just its mass | sorted top-256 + quantized tail profile |
| A3 shared-string KL | remainder doesn't say how much omitted mass is shared-vocab vs not; unnormalized "restricted KL" isn't a KL | byte-string-mapped top-k + explicit OTHER event |
| A4 ALM | debiasing needs the total probability of boundary-byte-starting tokens at chunk endpoints — a separate statistic | observed-token logprobs + byte offsets + endpoint boundary-start mass |
| temperature ablations | re-temperaturing a truncated distribution needs the tail's composition for the new normalizer | exact only where the cache suffices; error measured otherwise |

## The gate

A transient full-logit subset (~50k tokens) lets every cache's approximation
error be *measured* against exact values before the 100M-token grid runs.
Any arm over tolerance gets a bigger cache or moves to online teacher
computation (the diamond in the diagram). No silent approximations.

## Engineering rule

The scoring pass writes fixed-width records (int32 ids, fp16 logprobs, fp32
offsets) straight into memory-mapped shards with checksums — never through
per-token Python objects (100M tokens × 32 entries = billions of dict
allocations). Cache sizes are budgeted by **teacher** token count, which the
byte budget determines per tokenizer (measured by `eval_bpb.py` as
tokens/byte on the held-out set).

## Slice status

No caches exist yet — the slice deliberately stops at CE + evals. This
document and diagram exist so the cache work starts from the reviewed design
rather than the v1 single-cache plan.
