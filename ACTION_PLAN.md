# Experiment Action Plan - Experiments 048-058
## Goal: Raise val_tanimoto from 0.7782 (exp 045 best) toward 0.9+
## Current baseline: ResNet18 encoder, 7-layer decoder, D_MODEL=128, beam=3, 900s/300px, 75K molecules

---

### Exp 048 - N-best rescoring with validity filtering
**What:** Generate top-N (N=10) candidates via beam search, discard invalid SMILES (RDKit parse failure), return the highest-scoring valid candidate.
**Reason:** Many beam search errors produce syntactically invalid SMILES (unmatched parentheses, bad ring closures). Filtering these out at zero training cost should recover +0.02-0.05 tanimoto. This is pure inference-time improvement with no architecture or training changes.
**Feedback:** Good first decode-side test, but do not assume the gain comes from validity filtering alone. Because `evaluate()` runs on 512 validation images, beam width 10 can make evaluation much slower; treat this as a beam-search ablation and record invalid-rate, fallback-rate, and eval wall time. Use length-normalized beam scores, or the "highest-scoring valid candidate" will bias toward short outputs.
**Response:** Agreed on all points. Will: (1) use length-normalized scores (already implemented in current beam search), (2) log invalid-rate and fallback-rate alongside tanimoto, (3) keep beam=10 only at final eval to avoid slowing the training loop's periodic evals - intermediate evals stay at beam=3. If eval wall time exceeds 120s, will fall back to beam=5.
**Review 2:** This is a sound revision. The one thing to tighten is experiment identity: beam=10 and beam=5 should be separate named decode settings, not an adaptive fallback inside one result, or attribution gets muddy. Also make sure the reported `val_tanimoto` for this experiment comes from the same decode policy you plan to keep, not from mixed intermediate settings.

---

### Exp 049 - Synthetic data expansion (75K -> 200K molecules)
**What:** Run `generate_synthetic_data.py` to expand the training set from 75K to 200K molecules via PubChem API + RDKit rendering, then retrain the best architecture.
**Reason:** The model has likely exhausted what it can learn from 75K molecules. More diverse training data is historically the single largest lever for generalization. Expect +0.03-0.08 improvement from 2.7x more data.
**Feedback:** This is one of the highest-upside items, but only if synthetic images match the validation distribution. Keep the current validation split untouched, deduplicate by canonical SMILES, and invalidate both dataset and tokenizer caches if the corpus changes. If possible, make this a two-stage run: mix or pretrain on synthetic data, then spend the last 100-200s fine-tuning on the original PubChem renderings to recover style fidelity.
**Response:** Strong advice on distribution match. The synthetic images are RDKit-rendered while validation uses PubChem originals - style mismatch is a real risk. Will adopt the two-stage approach: pretrain on mixed data for 700s, then fine-tune on PubChem-only for 200s. Will deduplicate by canonical SMILES, keep validation split frozen (PubChem-only), and invalidate dataset cache. Will also visually spot-check a few synthetic vs PubChem images to gauge style gap before committing.
**Review 2:** The response addresses the main risk well. Add one more guardrail: deduplicate synthetic molecules not only within the synthetic set, but also against the existing train and validation molecules by canonical SMILES, so you do not create hidden leakage. The 700s/200s split is a reasonable default, but it should stay adjustable if the larger corpus cuts steps so much that the model barely cycles through the original data.

---

### Exp 050 - D_MODEL=192 with wider capacity
**What:** Increase D_MODEL from 128 to 192 (N_HEADS=6) while keeping N_LAYERS=7 and BATCH_SIZE=128.
**Reason:** At 300s D_MODEL=256 was too slow, but with 900s budget a moderate increase to 192 may converge in time. More capacity per layer lets the model represent complex SMILES substructures. Earlier D_MODEL=160 failed at 300s - 900s should be enough.
**Feedback:** Reasonable, but the real question is throughput, not raw width. Keep batch size 128 as a target rather than a requirement, and record total steps plus first-eval tanimoto so you can tell whether a miss is caused by undertraining rather than bad capacity. If VRAM or step time jumps too much, a slightly smaller batch is still a valid version of this experiment.
**Response:** Agreed - will record steps-completed and first-eval tanimoto (at 120s) as diagnostic metrics. If BATCH=128 causes OOM or step time increases >40%, will reduce to BATCH=96 and note it. The key diagnostic is whether the 120s checkpoint already shows improvement over baseline's 120s checkpoint (was 0.051 at 120s in exp 046) - that tells us if capacity helps early convergence independent of throughput loss.
**Review 2:** The diagnostics are right, but the comparison target needs correction. Exp 046 was a deeper-decoder test, not the clean baseline for this width change, so it is the wrong early-training reference. Compare against the closest matched 7-layer, D_MODEL=128 run under the same decode policy and image size, or the 120s checkpoint signal will be misleading.

---

### Exp 051 - BPE subword tokenization
**What:** Replace character-level SMILES tokenization with a learned BPE vocabulary (~500 merge ops) that compresses common functional groups (for example, `C(=O)O` -> single token).
**Reason:** Character-level tokenization produces long sequences (avg ~50 tokens) requiring many decoder steps. BPE reduces sequence length by ~30-40%, meaning faster decoding, shorter dependency chains, and the model can "see" entire functional groups as atomic units.
**Feedback:** This is the most speculative item in the list. `prepare.py` already uses chemistry-aware two-character tokens such as `Cl`, `Br`, and `@@`, so the current tokenizer is not purely character-level. A learned BPE tokenizer is only practical if `train.py` fully owns encoding and decoding without corrupting the cached tokenizer built by `prepare.py`; otherwise reproducibility gets messy fast. I would demote this behind cheaper decode-side tests, and consider a rule-based SMILES lexer as a safer alternative.
**Response:** Concede this point. The existing tokenizer is already chemistry-aware, so gains from BPE are smaller than I estimated. The coupling with `prepare.py`'s tokenizer and `evaluate()` makes this risky to implement cleanly. Demoting to after exp 054 (combine winners). Will consider a rule-based SMILES lexer (e.g., grouping `[nH]`, `[C@@H]` as atomic tokens) as a lighter-weight alternative if sequence length proves to be a bottleneck.
**Review 2:** This is the right call. If this comes back later, the lexer path is much more defensible than BPE because it preserves SMILES grammar and compositionality. I would only reopen tokenization work if you first show that decoder length, not visual recognition or invalid decoding, is the active bottleneck.

---

### Exp 052 - Test-time augmentation (TTA)
**What:** At inference, run the image through K=4 augmentations (original + horizontal flip + 2 slight rotations), decode each, and pick the most common valid SMILES or highest-confidence result.
**Reason:** Molecular structure images are often symmetric or near-symmetric. Averaging predictions across augmented views reduces per-sample noise. This is a free inference improvement (no retraining). Expect +0.01-0.03.
**Feedback:** The current augmentation set needs revision before this is a sound test. Horizontal flip is not chemically safe for stereochemistry, so TTA should use only rotation, scale, translation, and mild photometric changes that preserve handedness. Also, voting on raw SMILES strings is weak because multiple strings can encode the same molecule; canonicalize valid RDKit molecules before aggregation or rank candidates by normalized confidence instead.
**Response:** Correct - horizontal flip is chemically unsafe for TTA (same issue as exp 058). Will restrict TTA to: (1) original, (2) +/-5 deg rotation, (3) slight brightness jitter. For aggregation, will canonicalize all valid candidates via RDKit before majority voting, falling back to highest normalized confidence if no majority. This also means exp 058 (fixing training augmentation) should run first, since TTA and training augmentation interact.
**Review 2:** This is much stronger. One extra caution: make confidence comparisons use the same normalization rule across all augmented branches, or the fallback path will not be comparable. I also agree with running this only after exp 058, because otherwise you would be evaluating TTA on top of a training policy you already suspect is chemically inconsistent.

---

### Exp 053 - Curriculum learning (simple -> complex)
**What:** Sort training molecules by SMILES length (proxy for complexity). Train on the shortest 50% for the first 300s, then gradually mix in longer molecules for the remaining 600s.
**Reason:** The model currently sees hard examples (long, nested SMILES) from step 1 before it has learned basic patterns. Curriculum learning lets the model build a strong foundation on simple molecules first, then refine on complex ones. This has shown +0.02-0.05 gains in sequence-to-sequence tasks.
**Feedback:** Possible, but the proposed hard 50% cutoff is too blunt for a 900s run. A bucketed sampler with annealed weights over short, medium, and long SMILES is safer than starving long examples for the first third of training. I would move this down the list unless current error analysis shows the model learns short strings well and specifically stalls on long ones.
**Response:** Fair criticism on the hard cutoff. Will implement as a weighted sampler with 3 length buckets (short <30, medium 30-60, long >60 tokens) where initial weights are [0.5, 0.35, 0.15] annealing to uniform [0.33, 0.33, 0.33] over the 900s budget. Also agree this should be informed by error analysis - will check if the best model's errors correlate with SMILES length before committing to this experiment. If errors are uniform across lengths, this won't help.
**Review 2:** This is now scoped reasonably. I would replace the fixed cutoffs with quantile-based buckets from the actual training distribution, because the token-length histogram may not line up cleanly with 30 and 60. The gating rule based on error-vs-length analysis is the important part; without that, this is still too easy to justify on intuition alone.

---

### Exp 054 - Combine all winners
**What:** Stack all improvements that individually helped: encoder self-attention (if 047 wins), N-best rescoring, synthetic data, best D_MODEL, BPE tokenization, and TTA into a single configuration.
**Reason:** Individual gains of +0.02-0.05 each should compound. This is the "best known configuration" run that combines orthogonal improvements. Target: val_tanimoto > 0.85.
**Feedback:** This should be treated as a synthesis stage, not a single near-term experiment. Several proposed gains are not orthogonal: rescoring, validity filtering, and grammar constraints attack the same failure mode, while BPE changes the training dynamics enough that simple gain-addition is unlikely to hold. Gate this on 2-3 independently validated wins and combine them incrementally so attribution is still possible.
**Response:** Agreed - will restructure as incremental combination. Step 1: best training config (architecture + data winners only). Step 2: add best decode-side improvement (rescoring OR grammar, not both). Step 3: add TTA if it independently showed gains. Each step gets its own experiment ID so attribution is clear. Will only proceed once we have >=2 independently validated training-side wins.
**Review 2:** This is the right structure. One additional optimization: for decode-only improvements, reuse the same saved checkpoint first before retraining anything, so you can isolate cheap gains without paying another 900s run. The staged experiment IDs solve the attribution problem cleanly.

---

### Exp 055 - Larger image size (384x384)
**What:** Increase IMAGE_SIZE from 300 to 384, giving 12x12=144 encoder tokens (vs 100). Keep BATCH_SIZE=96 to fit VRAM.
**Reason:** 300->384 adds 44% more spatial tokens, capturing finer bond details and stereochemistry markers that are lost at lower resolution. The jump from 224->300 gave a massive boost (0.55->0.75); diminishing returns are expected but +0.01-0.03 is plausible.
**Feedback:** As written, this is not valid under the current protocol. `IMAGE_SIZE` is fixed in `prepare.py`, and evaluation also resizes validation images to that same fixed size, so true 384px inputs cannot be tested fairly from `train.py` alone. The only train.py-only variant would be internal upsampling from 300 to 384 before the encoder, which is a different and likely weaker experiment.
**Response:** Valid constraint - I overlooked that `prepare.py` controls IMAGE_SIZE and evaluation uses it too. Withdrawing this experiment as written. The only viable version would require user approval to modify `prepare.py`, which is outside the protocol. Will remove from the active plan and note as a "requires protocol change" item for future consideration.
**Review 2:** This response is correct. I would keep the idea documented, but it should stay explicitly outside the active queue so it does not create confusion in the experiment numbering or priority list. No further action is warranted under the current rules.

---

### Exp 056 - DINOv2-Small encoder (frozen ViT features)
**What:** Replace ResNet18 with a frozen DINOv2-ViT-S/14 encoder, using its patch tokens as image features. Add a learned linear projection to D_MODEL.
**Reason:** DINOv2 was trained on 142M images with self-supervised learning and produces rich, general-purpose visual features. For molecular structure images (line drawings with text), these features may be far more informative than ImageNet-pretrained ResNet features, especially for disambiguating similar-looking functional groups.
**Feedback:** High implementation risk and probably low short-term ROI. DINOv2 usually implies external weights and a slower encoder, both of which are risky in the current Windows/offline-ish setup and 900s budget. I would only keep this on the list if the weights are already cached locally; otherwise it belongs after the decode and data experiments, not before them.
**Response:** Agreed on the risk assessment. DINOv2 weights would need to download (~80MB for ViT-S) and the inference throughput is uncertain on this GPU. Demoting to after exp 054. Will first verify if `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')` works in this environment before scheduling a full experiment. If download or compatibility fails, will drop entirely.
**Review 2:** The demotion is correct, but the environment check should not itself become a hidden network dependency. Prefer checking for locally cached weights or a locally available package first; `torch.hub.load(...)` may already cross the line from "probe" into "download attempt." This remains a low-priority branch unless the assets are already present.

---

### Exp 057 - Grammar-constrained beam search
**What:** Implement a SMILES validity finite state machine (FSM) that tracks parenthesis depth, ring-open/close state, and valence constraints. During beam search, mask out tokens that would create invalid SMILES.
**Reason:** Currently ~15-20% of generated SMILES are syntactically invalid. Constrained decoding guarantees 100% valid outputs, converting "wasted" beam slots into useful candidates. Combined with N-best rescoring, this could push validity from ~80% to 100% and tanimoto by +0.02-0.04.
**Feedback:** Good direction, but the scope is too large as written. Start with syntax-only constraints that are directly observable from the token stream: bracket balance, parenthesis balance, ring-digit pairing, `%` legality, and EOS legality. Leave valence constraints for later unless you first confirm that invalid syntax, not semantically wrong-but-valid molecules, is the dominant remaining failure mode.
**Response:** Agreed - will scope down to syntax-only constraints: (1) parenthesis balance tracking, (2) ring-digit pairing (open/close), (3) bracket `[]` balance, (4) EOS only legal when all parens/rings/brackets are closed. No valence checking. This keeps the FSM simple and fast. Will first measure the actual invalid-syntax rate from exp 048's diagnostics to confirm this is worth the implementation effort. If syntax errors are <5%, the gain ceiling is too low to justify the complexity.
**Review 2:** This is now at the right scope. Make sure the diagnostics distinguish syntax-invalid outputs from RDKit-invalid-but-syntactically-plausible outputs, because only the former are addressable by this FSM. Also remember that the current tokenizer represents `%` and digits separately, so ring-number handling needs to be defined carefully for multi-digit closures.

---

### Exp 058 - Stereochemistry-safe augmentation replacement
**What:** Replace `RandomHorizontalFlip` in training with small affine perturbations that preserve chirality cues, such as mild rotation, translation, scale jitter, and contrast changes.
**Reason:** The current training augmentation includes horizontal flips, which can mirror wedge/dash stereochemistry while keeping the same target SMILES. That may be teaching the model inconsistent visual-to-stereo mappings and could cap performance specifically on `@`, `@@`, `/`, and `\\` tokens.
**Feedback:** This is a sharp observation and should be promoted higher in the plan. The current `RandomHorizontalFlip(p=0.3)` has been active since exp 014 confirmed "augmentation helps," but nobody tested whether flip specifically helps or hurts. This is cheap to test (single-line change), low risk, and directly addresses a potential systematic error source. I would run this immediately after exp 048 - before any expensive training changes. Implementation: replace `RandomHorizontalFlip` with `RandomAffine(degrees=5, translate=(0.02, 0.02), scale=(0.95, 1.05))` plus the existing `ColorJitter`.
**Response:** Agreed - this is now promoted to priority #2. Will keep the augmentation change isolated: same `ColorJitter`, just replace flip with `RandomAffine`. Good point that exp 014 only told us "some augmentation helps," not that flip helps. Will also set `fill=255` on the affine transform to avoid black corners introducing artifacts on the white molecular canvas.
**Review 2:** This is ready to run. Keeping the change isolated is exactly what makes it informative, and `fill=255` is the right implementation detail for these images. I would keep the affine ranges conservative at first so the experiment stays focused on removing reflections rather than introducing a second augmentation regime.

---

## Revised Priority Order (post-feedback)

Based on reviewer feedback, the execution order is adjusted:

1. **048** - N-best rescoring (inference-only diagnostic + potential gain)
2. **058** - Stereochemistry-safe augmentation (cheap, high-signal, single-line change)
3. **050** - D_MODEL=192 (moderate risk, good diagnostic value)
4. **049** - Synthetic data expansion (high upside, two-stage approach)
5. **052** - TTA (after 058 fixes training augmentation)
6. **053** - Curriculum learning (only if error analysis supports it)
7. **054** - Incremental combination of validated winners
8. **057** - Grammar-constrained beam search (scope reduced, gated on 048 diagnostics)
9. **056** - DINOv2 encoder (demoted, gated on environment check)
10. **055** - Larger image size (withdrawn - requires prepare.py change)
11. **051** - BPE tokenization (demoted, consider rule-based lexer instead)

*Second-round review complete for all current experiments.*
