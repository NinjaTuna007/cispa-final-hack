export const meta = {
  name: 'verify-vit-floor',
  description: 'Adversarially verify the optimized ViT floor before the oracle call; breadth-search alt floors; probe set-predictor feasibility',
  phases: [
    { title: 'Verify', detail: 'independent adversarial checks of the winning floor' },
    { title: 'Breadth', detail: 'alternative floor constructions that might beat it' },
    { title: 'SetPred', detail: 'definitive feasibility of a gradient->image set-predictor vs the raised floor' },
  ],
}

// args: { floorPath, floorHSSIM, curFloor }  (paths relative to task3/)
const floorPath = (args && args.floorPath) || 'reverse/ckpt/learned_floor_best.pt'
const floorHSSIM = (args && args.floorHSSIM) || 0.0
const curFloor = (args && args.curFloor) || 0.349
const V = 'task3/.venv/bin/python'

const CTX = `
CONTEXT (Task 3, FL data reconstruction). We reconstruct 1536 face images (12 models x 128,
RGB 64x64); score = mean SSIM with Hungarian 1-1 matching per model. 10 analytic models are
solved (~0.44). The 2 ViTs (models 9,11) are analytically BLOCKED (gradient summed over batch),
so they use a fixed 128-face "floor" matched Hungarian-style against the unknown real faces.
A better floor = a set of 128 images maximizing E_R[hungarian_ssim(S,R)] over random CelebA-like
128-batches R. This is FACE->FACE SSIM (no gradient-inversion bias) so offline transfers cleanly.

Repo: work in task3/ (cwd is the repo root's task3/.. ; use paths like task3/reverse/...).
Python: ${V}  (torch 2.12, MPS). SSIM ground truth: task3/recon/lib.py::ssim (skimage) and
ssim_matrix (fast, verified ==skimage). Face banks: task3/reverse/facebank/{train,val,test}.pt
= uint8 (N,3,64,64), DISJOINT splits (train 26000, val 2000, test 2000). Load: t=torch.load(p);
imgs = t.float()/255 if t.dtype==uint8 else t.float().
Hungarian eval helper pattern:
  import sys; sys.path.insert(0,'task3/recon'); import lib
  from scipy.optimize import linear_sum_assignment
  S = lib.ssim_matrix(floor128, targets128).numpy(); r,c = linear_sum_assignment(-S); score = S[r,c].mean()
CURRENT floor E[HSSIM] ~ ${curFloor}. The NEW optimized floor is at: task3/${floorPath}
(a dict with key 'faces' = tensor (128,3,64,64) in [0,1], or a raw tensor). Its claimed
held-out(test) E[HSSIM] = ${floorHSSIM}.
Return ONLY the requested structured fields. Be adversarial and precise; run real code.
`

const VERDICT = {
  type: 'object',
  properties: {
    check: { type: 'string' },
    passed: { type: 'boolean' },
    numbers: { type: 'string', description: 'concrete measured values' },
    concern: { type: 'string', description: 'any flaw found, or "none"' },
  },
  required: ['check', 'passed', 'numbers', 'concern'],
}

phase('Verify')
const checks = [
  { key: 'multisplit', task: `Re-measure the new floor's E[hungarian_ssim] independently on THREE evaluations: (a) val.pt over 16 random 128-batches, (b) test.pt over 16 random 128-batches, (c) test.pt with batch size 128 but 30 batches. Also measure the CURRENT floor (task3/reverse/submission_ens.pt key 'model9') on the same. PASS iff the new floor beats the current floor by > 0.02 on ALL THREE splits (well above the ~0.006 std). Report all six numbers.` },
  { key: 'ssim_fidelity', task: `Verify the offline SSIM equals the GRADER's SSIM. Take the new floor's 128 faces and 128 random test faces; compute lib.ssim (skimage-based, the canonical grader SSIM in task3/recon/lib.py) for 60 random (floor_i, face_j) pairs and compare to lib.ssim_matrix[i,j]. PASS iff max abs diff < 2e-3. This confirms the offline E[HSSIM] equals what the real grader will compute. Report max/mean abs diff.` },
  { key: 'method_generalization', task: `Test that the METHOD (not just this instance) generalizes: build a fresh k-means-centroid floor (128 centroids from a random 6000-face slice of train.pt; Lloyd's k-means on flattened pixels, 25 iters) and evaluate it on test.pt (16 batches). It should score ~0.38-0.40 (well above current ${curFloor}), proving the dense-prototype construction robustly beats the current floor regardless of the exact optimized instance. Report the centroid-floor test E[HSSIM].` },
  { key: 'degeneracy', task: `Load the new floor's 128 faces. Check for degeneracy: (1) count near-duplicate pairs (pairwise SSIM>0.9 among the 128) — should be few; (2) report mean, std, min, max pixel values (should be face-like, ~[0.2,0.8] mean, not saturated); (3) report the distribution of per-face mean brightness. PASS iff <10 near-dup pairs and pixel stats are face-like (not collapsed to one image, not all black/white). Save a montage to task3/reverse/verify_floor_montage.png and report what it shows.` },
  { key: 'shift_robustness', task: `Estimate robustness to the real faces being slightly distribution-shifted from our facebank. Evaluate the new floor on test.pt AFTER applying, separately: (a) brightness jitter +/-0.1, (b) a 2px random crop+resize, (c) horizontal flip of the targets. PASS iff the floor still beats the current floor (${curFloor}) under ALL these target perturbations (shows the gain isn't brittle to mild shift). Report the 3 perturbed scores and the current-floor scores under the same perturbations.` },
]
const verdicts = await parallel(checks.map(c => () =>
  agent(`${CTX}\n\nYOUR CHECK [${c.key}]:\n${c.task}`, {
    label: `verify:${c.key}`, phase: 'Verify', schema: VERDICT,
  })))

phase('Breadth')
const BRES = {
  type: 'object',
  properties: {
    method: { type: 'string' },
    test_hssim: { type: 'number' },
    beats_new_floor: { type: 'boolean' },
    saved_path: { type: 'string', description: 'path to the 128-face .pt if it beat the new floor, else "none"' },
    notes: { type: 'string' },
  },
  required: ['method', 'test_hssim', 'beats_new_floor', 'notes'],
}
const breadthTasks = [
  `Construction A — OVER-PARAMETRIZED PRUNE: k-means to 192 centroids from train.pt, then greedily PRUNE to the 128 that maximize mean E[hungarian_ssim] over 12 random train batches (remove the centroid whose removal least hurts, repeat until 128). Evaluate on test.pt (16 batches). Compare to the new floor's ${floorHSSIM}.`,
  `Construction B — PER-CLUSTER ADAPTIVE BLUR: k-means 128 centroids from train.pt; for each centroid, choose the Gaussian blur sigma in {0,0.5,1,1.5,2} that maximizes that centroid's mean SSIM to its own cluster members. Evaluate the per-face-blurred set on test.pt. Compare to ${floorHSSIM}.`,
  `Construction C — MS-SSIM / MULTISCALE OBJECTIVE: start from k-means 128 centroids, run 1500 Adam steps optimizing 128 free images for expected Hungarian matched-pair loss but using a MULTI-SCALE SSIM (average SSIM at full-res and 2x-downsampled) as the matched-pair objective, fresh 128 train batches per step. Evaluate final set on test.pt with the standard single-scale grader SSIM. Compare to ${floorHSSIM}. (This tests whether multiscale training generalizes better than the single-scale learned floor.)`,
]
const breadth = await parallel(breadthTasks.map((t, i) => () =>
  agent(`${CTX}\n\nBUILD & EVALUATE this alternative floor, honestly on held-out test.pt. If (and only if) it beats the new floor (${floorHSSIM}) on test, save its 128 faces to task3/reverse/ckpt/breadth_${i}.pt (dict with key 'faces').\n\nTASK:\n${t}`, {
    label: `breadth:${String.fromCharCode(65 + i)}`, phase: 'Breadth', schema: BRES,
  })))

phase('SetPred')
const SP = {
  type: 'object',
  properties: {
    best_offline_hssim: { type: 'number', description: 'best held-out hungarian_ssim a gradient->image predictor reached on the SYNTHETIC replica for model 9' },
    beats_floor: { type: 'boolean' },
    verdict: { type: 'string', description: 'WORTH_PURSUING or NOT_WORTH_IT with one-line reason' },
    notes: { type: 'string' },
  },
  required: ['best_offline_hssim', 'beats_floor', 'verdict', 'notes'],
}
const setpred = await agent(`${CTX}

SET-PREDICTOR FEASIBILITY PROBE (model 9, the ViT). Question: can a gradient->image model beat
the raised floor (${floorHSSIM})? The BEST case is the SYNTHETIC replica (its gradient is CLEANER
than the real one), so if it can't beat the floor even there, it definitely won't on real data.

Do a FAST probe (this is a go/no-go, keep it under ~15 min):
- Use task3/recon/replica.py::synth_gradients(9, faces128, labels) to make (gradient, 128 faces) pairs
  (faces from facebank train.pt; labels random 0..199). The gradient dict keys match the real ones.
- The gradient is summed over the batch (patch_embed shared across 8192 patches; head/attn/mlp summed
  over batch+tokens). Featurize a few informative tensors (patch_embed.proj.weight/bias grad, pos_embed,
  head.weight/bias) -> a small MLP/transformer encoder -> 128 query decoder -> 128 images (or simpler:
  just try to predict useful per-batch signal). Train briefly on MPS or CPU on ~50-200 synthetic batches.
- Evaluate held-out: on a FRESH synthetic batch, hungarian_ssim(predicted_128, true_128).
- Compare to ${floorHSSIM} (which uses ZERO gradient info). The set-predictor only adds value if it beats
  that. Report the best offline hungarian_ssim it reached and a WORTH_PURSUING / NOT_WORTH_IT verdict.
If short on time, even a crude version (e.g. predict the batch mean face for all slots, or a tiny linear
gradient->image map) gives a useful lower bound — report it and reason about the ceiling.`,
  { label: 'setpred:probe', phase: 'SetPred', schema: SP, effort: 'high' })

return {
  floorPath, floorHSSIM,
  verify: verdicts.filter(Boolean),
  verify_all_passed: verdicts.filter(Boolean).every(v => v.passed),
  breadth: breadth.filter(Boolean),
  breadth_winner: breadth.filter(Boolean).filter(b => b.beats_new_floor)
    .sort((a, b) => b.test_hssim - a.test_hssim)[0] || null,
  setpred,
}
