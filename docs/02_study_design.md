# Study design: models, arms, controls

![study design](diagrams/study_design.svg)

*Source: [diagrams/study_design.dot](diagrams/study_design.dot). Full detail in
[the proposal](../cross_tokenizer_distillation_proposal.md), sections 1–2.*

## The question

How much of the same-tokenizer knowledge-distillation benefit can each
cross-tokenizer method recover, at matched raw-text byte budgets, and at what
implementation cost?

## Reading the diagram

- **Left (blue):** teachers. Qwen3-4B-Base is the main teacher; its tokenizer
  (151,669 tokens; head padded to 151,936) differs from the students' SmolLM
  BPE (49,152) in vocabulary, merges, and pre-tokenization — notably digit
  splitting. SmolLM2-1.7B is a second, same-family teacher used only for the
  A5s control.
- **Middle (red):** the four cross-tokenizer arms, ordered by how much
  structure they extract from the teacher: generated text only (A1 SeqKD),
  identity-free sorted distributions (A2 ULD), shared-support token KL
  (A3), and faithful chunk-likelihood matching (A4 ALM — the primary object
  of study).
- **Green edges:** the two same-tokenizer controls (truncated forward KD).
  They are *differently confounded* — A5q shares the teacher but not the
  student family; A5s shares the student but uses a weaker teacher.
- **A0** is every student's no-teacher CE baseline; all gains are measured
  against it.

## The interpretive rule (worth repeating)

Neither control is an upper bound on the "cross-tokenizer tax": the pairs
differ in architecture, initialization, pretraining corpus, and head size,
not just tokenization. The study reports absolute BPB gains, gains normalized
by each student's teacher–student BPB gap, and both same-tokenizer reference
gains — and interprets ratios descriptively, never causally.

## Slice status

The vertical slice implements A0 (at 135M pilot scale) plus the BPB eval
substrate for all listed checkpoints. All distillation arms are future work
gated on the pilot (proposal §5).
