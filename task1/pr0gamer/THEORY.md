# N-ary Key Routing for Gumbel-max Watermarks: Theory

> **What this is.** An original research extension of TextSeal (see
> `../paper/summary.md` and `../paper/textseal_for_dummies.md`). TextSeal took
> single-key Gumbel-max watermarking and generalized it to **2-key routing**
> (Bernoulli-$\alpha$ choice between two secret keys) to buy output diversity
> while staying distortion-free. This document asks the obvious next question:
> **what happens if you route over $N$ keys instead of 2** — or, in the limit,
> over a finely discretized "prior" that spreads probability across many keys?
>
> Notation follows the two companion docs exactly: $R_v = \text{PRF}(v,\mathbf{w},K)$,
> the Gumbel-max rule $x_t = \arg\max_v R_v^{1/p_v}$, per-token score
> $s = -\ln(1-R)$, sequence score $S_T = \sum_t s_t$, completion entropy
> $H_T = -\sum_t \sum_v p_v^{(t)} \ln p_v^{(t)}$, and the dual-key quantity
> $\theta_R = \alpha^2 + (1-\alpha)^2$ which we are about to generalize.

---

## 1. Motivating idea

The paper's Proposition 6/7 shows that TextSeal's dual-key routing gains
statistical power not by increasing the expected watermark signal (it actually
*decreases* it slightly) but by **shrinking the null-hypothesis variance** by a
factor $\theta_R = \alpha^2 + (1-\alpha)^2 \le 1$ per token. The detection
Z-score is

$$Z = \frac{\mathbb{E}[S\mid\mathcal{H}_1] - \mathbb{E}[S\mid\mathcal{H}_0]}{\sqrt{\text{Var}(S\mid\mathcal{H}_0)}},$$

and both numerator and denominator scale in a way that leaves
$Z = \sqrt{\theta_R}\, Z_{\text{base}}$ — a *quieter null* beats a slightly
smaller signal.

The natural generalization: instead of two keys chosen by a Bernoulli coin, use
$N$ keys $k_1,\dots,k_N$ chosen by a **categorical** coin with mixing weights
$\pi = (\pi_1,\dots,\pi_N)$, $\sum_j \pi_j = 1$. The 2-key scheme is
recovered by $N=2$, $\pi = (1-\alpha,\alpha)$. One could also imagine
a "continuous prior" over keys.

> **Honesty note on "continuous."** The PRF operates on **integer** key inputs
> (see Eqs. 8-9 in `textseal_for_dummies.md`: the key $K$ enters as
> $p_3 \cdot K$ inside an integer hash). A genuinely continuous key space is
> therefore impossible: any "continuous prior" must be implemented as a **fine
> discretization** over many integer keys, and we say so explicitly rather than
> claiming true continuity. Everything below is stated for finite $N$; the
> "continuous" case is just $N$ large.

The question this document answers rigorously is: **does routing over more keys
buy more detection power?** The answer (Section 3) is a clean, exact *no* — and
that negative result is precisely what makes the *remaining* degree of freedom
(output diversity, Section 4) the interesting open question.

---

## 2. The generalized scheme

### 2.1 Generation

Maintain $N$ secret keys $k_1,\dots,k_N$. At each generation step $t$:

1. Draw a key index $j \sim \text{Categorical}(\pi)$ (a real coin,
   independent of the PRF).
2. Run ordinary single-key Gumbel-max with the chosen key:
   $$x_t = \arg\max_v \big(R_v^{(j)}\big)^{1/p_v^{(t)}}, \qquad R_v^{(j)} = \text{PRF}(v,\mathbf{w}_t,k_j).$$

Because each individual key's Gumbel-max step is single-token non-distortionary
(Proposition 1), and the routing coin is independent of the model, the scheme
is distortion-free for *any* $\pi$: averaging over the routing coin
and the PRF, each token still comes out with exactly its model probability
$p_v^{(t)}$. This is immediate — a convex combination (weights $\pi_j$) of
distributions each equal to $\mathbf{p}^{(t)}$ is again $\mathbf{p}^{(t)}$.

### 2.2 Detection (early fusion, generalizing Eq. 3)

The detector does **not** know which key won at any step. Generalizing the
paper's early-fusion rule, it computes all $N$ per-key scores for the
actually-emitted token and fuses them with the same routing weights:

$$s_i = \sum_{j=1}^N \pi_j \, s_i^{(j)}, \qquad s_i^{(j)} = -\ln\!\big(1 - R_i^{(j)}\big), \quad R_i^{(j)} = \text{PRF}(x_i,\mathbf{w}_i,k_j).$$

For $N=2$ this is exactly $s_i = (1-\alpha)s_i^{(1)} + \alpha\, s_i^{(2)}$
(Eq. 3). The sequence score is $S_T = \sum_i s_i$ as before.

---

## 3. The generalized theorem (with proof)

Define the **routing concentration**

$$\theta_R := \sum_{j=1}^N \pi_j^2.$$

This is the Simpson / Herfindahl index of the routing distribution; its
reciprocal $1/\theta_R$ is the *effective number of keys*. For $N=2$,
$\theta_R = (1-\alpha)^2 + \alpha^2$, recovering the paper's quantity exactly.
Note $1/N \le \theta_R \le 1$: it is $1$ for a single active key (degenerate,
deterministic) and minimized at $1/N$ for the uniform prior $\pi_j = 1/N$.

> **Theorem (N-ary routing).** Under the generalized scheme of Section 2, with
> early fusion,
> $$\mathbb{E}[S_T \mid \mathcal{H}_1] \ge T + \theta_R\Big(\frac{\pi^2}{6} - 1\Big) H_T,$$
> $$\text{Var}(S_T \mid \mathcal{H}_0) = \theta_R \cdot T.$$
> Consequently the detection Z-score is $Z = \sqrt{\theta_R}\, Z_{\text{base}}$,
> where $Z_{\text{base}}$ is the single-key Z-score.

Here $\pi^2/6$ is the constant $\zeta(2)$ from the harmonic-sum identity in the
base proof — not the routing weights $\pi_j$; the clash of symbols is
unavoidable given both the paper's and this extension's established notation, so
read $\pi^2/6 \approx 1.645$ as the fixed constant and $\pi_j$ as a weight.

### 3.1 Proof

The technique is exactly the paper's race-of-exponentials plus per-token
conditional expectation (Proposition 6/7), extended from a 2-way to an $N$-way
conditioning on which key actually generated the token. We argue one token at a
time; independence across tokens then gives the sums. Fix a step with model
distribution $\mathbf{p}$ and entropy $H = -\sum_v p_v \ln p_v$.

**Null hypothesis ($\mathcal{H}_0$: text not watermarked).** Here the emitted
token is unrelated to any key, so for every $j$ the value $R^{(j)}$ recomputed
by the detector is a fresh $\text{Unif}[0,1]$ draw, and the $N$ keys use
independent PRF seeds, so the $R^{(j)}$ are mutually independent. Thus each
$s^{(j)} = -\ln(1-R^{(j)})$ is an independent $\text{Exp}(1)$: mean $1$,
variance $1$. The fused per-token score is $s = \sum_j \pi_j s^{(j)}$, so

$$\mathbb{E}[s\mid\mathcal{H}_0] = \sum_j \pi_j \cdot 1 = 1, \qquad \text{Var}(s\mid\mathcal{H}_0) = \sum_j \pi_j^2 \,\text{Var}(s^{(j)}) = \sum_j \pi_j^2 = \theta_R,$$

using independence of the $s^{(j)}$ to kill cross terms. Summing over $T$
independent tokens: $\text{Var}(S_T\mid\mathcal{H}_0) = \theta_R\, T$, which is
the variance claim. (The mean under $\mathcal{H}_0$ is $T$, matching the base
scheme.)

**Alternative hypothesis ($\mathcal{H}_1$: watermarked).** Condition on the key
index $j^\star$ that actually generated this token; $j^\star \sim
\text{Categorical}(\pi)$. Split the fused score into the winning
key's term and the $N-1$ unused keys' terms:

$$s = \pi_{j^\star}\, s^{(j^\star)} + \sum_{j \ne j^\star} \pi_j\, s^{(j)}.$$

*Unused keys.* For any $j \ne j^\star$, key $k_j$ played no role in selecting
the emitted token, so $R^{(j)}$ is an independent fresh $\text{Unif}[0,1]$ and
$\mathbb{E}[s^{(j)}] = 1$. Hence
$\mathbb{E}\big[\sum_{j\ne j^\star}\pi_j s^{(j)} \,\big|\, j^\star\big] = \sum_{j\ne j^\star}\pi_j$.

*Winning key.* This is exactly the single-key watermarked case of the base
proof (Prop. 5). The winning value $R^{(j^\star)}$ for the emitted token is
$\text{Beta}(1/p_x,1)$-distributed conditional on $x$ winning (Corollary 2), and
the base proof's harmonic-sum calculation gives, in expectation over which token
wins,
$$\mathbb{E}\big[s^{(j^\star)} \,\big|\, j^\star\big] \ge 1 + \Big(\frac{\pi^2}{6}-1\Big) H.$$
This bound does not depend on the identity $j^\star$ (every key is a valid
Gumbel-max key), so it holds for each conditioning value.

*Combine.* Take expectation over $j^\star \sim \text{Categorical}(\pi)$:
$$\mathbb{E}[s\mid\mathcal{H}_1] = \mathbb{E}_{j^\star}\!\Big[\pi_{j^\star}\,\mathbb{E}[s^{(j^\star)}\mid j^\star] + \sum_{j\ne j^\star}\pi_j\Big].$$
The unused-key part contributes
$\mathbb{E}_{j^\star}\big[\sum_{j\ne j^\star}\pi_j\big] = \mathbb{E}_{j^\star}[1-\pi_{j^\star}] = 1 - \sum_j \pi_j^2 = 1 - \theta_R$
(since $\mathbb{P}(j^\star=j)=\pi_j$ gives $\mathbb{E}[\pi_{j^\star}]=\sum_j\pi_j^2=\theta_R$).
The winning-key part contributes at least
$$\mathbb{E}_{j^\star}\!\Big[\pi_{j^\star}\Big(1 + \big(\tfrac{\pi^2}{6}-1\big)H\Big)\Big] = \Big(\sum_j \pi_j^2\Big)\Big(1 + \big(\tfrac{\pi^2}{6}-1\big)H\Big) = \theta_R + \theta_R\big(\tfrac{\pi^2}{6}-1\big)H.$$
Adding the two parts:
$$\mathbb{E}[s\mid\mathcal{H}_1] \ge (1-\theta_R) + \theta_R + \theta_R\big(\tfrac{\pi^2}{6}-1\big)H = 1 + \theta_R\big(\tfrac{\pi^2}{6}-1\big)H.$$
Summing over $T$ independent tokens (entropies summing to $H_T$) gives
$\mathbb{E}[S_T\mid\mathcal{H}_1] \ge T + \theta_R(\pi^2/6 - 1)H_T$, the mean
claim.

**Z-score.** The base single-key scheme has
$\mathbb{E}[S_T\mid\mathcal{H}_1]-\mathbb{E}[S_T\mid\mathcal{H}_0] \ge (\pi^2/6-1)H_T$
over a null variance of $T$, i.e. $Z_{\text{base}} = (\pi^2/6-1)H_T/\sqrt{T}$.
Here the numerator carries an extra factor $\theta_R$ and the denominator is
$\sqrt{\theta_R T}$, so
$$Z = \frac{\theta_R(\pi^2/6-1)H_T}{\sqrt{\theta_R\, T}} = \sqrt{\theta_R}\cdot\frac{(\pi^2/6-1)H_T}{\sqrt{T}} = \sqrt{\theta_R}\; Z_{\text{base}}.$$
(End of proof.)

For $N=2$, $\theta_R = \alpha^2+(1-\alpha)^2$ and every line above collapses to
the paper's Proposition 6/7 exactly — this is a strict generalization, not a
new claim.

---

## 4. The invariance corollary

> **Corollary (routing invariance).** Detection power depends on the routing
> distribution *only* through the scalar $\theta_R = \sum_j \pi_j^2$ — not on
> $N$, and not on the shape of $\pi$. Any two routing configurations
> $(N,\pi)$ and $(N',\pi')$ with $\theta_R = \theta_R'$
> produce **statistically indistinguishable** detection: identical null
> variance per token ($\theta_R$), identical mean-signal bound, hence identical
> Z-score and identical calibrated p-value distributions.

This is an *exact* invariance, not an approximation: both the $\mathcal{H}_0$
variance and the $\mathcal{H}_1$ mean bound are functions of $\theta_R$ alone.

**Why "more keys" alone provably buys nothing.** Suppose you keep detection
power fixed (fix $\theta_R$) and increase $N$. The theorem says the detector
literally cannot tell the difference. Concretely, compare the paper's 2-key
Bernoulli-$\alpha$ scheme against a "$1$ dominant key $+\ K$ minor keys" family
whose weights are solved so that $\theta_R$ matches. Both have the same Z-score,
same p-value calibration, same false-positive control. **Adding keys is not a
free detection-power lever** — the only thing $N$ and the *shape* of
$\pi$ can possibly change, at matched $\theta_R$, is something the
theorem says nothing about: the **output diversity** (Section 5).

### 4.1 Moment-matched Gamma calibration (generalizing Eqs. 5-6)

The entropy-weighted detector is unchanged in form; only $\theta_R$'s value
generalizes. With entropy weights $w_i^{\text{ent}} = 0.1 + 0.9\,(H_i-H_{\min})/(H_{\max}-H_{\min})$
(reused *exactly* as in `carbon_copy/distillation_radioactivity.py`), each fused
per-token score has $\mathbb{E}[s_i\mid\mathcal{H}_0]=1$ and
$\text{Var}(s_i\mid\mathcal{H}_0)=\theta_R$. So $S_{\text{combined}} = \sum_i w_i^{\text{ent}} s_i$
has $\mathbb{E}=\sum_i w_i$ and $\text{Var}=\theta_R\sum_i w_i^2$. Moment-matching
to $\Gamma(k_{\text{new}},\theta_{\text{new}})$ (mean $k\theta$, variance
$k\theta^2$):

$$\theta_{\text{new}} = \theta_R\,\frac{\sum_i (w_i^{\text{ent}})^2}{\sum_i w_i^{\text{ent}}}, \qquad k_{\text{new}} = \frac{\big(\sum_i w_i^{\text{ent}}\big)^2}{\theta_R \sum_i (w_i^{\text{ent}})^2},$$

and the p-value is the upper Gamma tail
$1 - F_\Gamma(S_{\text{combined}};\,k_{\text{new}},\theta_{\text{new}})$. This is
Eqs. 5-6 with $\theta_R = \sum_j\pi_j^2$ substituted for the dual-key
$\alpha^2+(1-\alpha)^2$ — the existing carbon_copy code already implements the
$N=2$ special case, so the extension is a one-line change to how $\theta_R$ is
computed.

---

## 5. The entropy-adaptive routing idea (genuinely new)

The invariance corollary closes the door on "more keys = more power" but opens a
different one. $\theta_R$ is what controls *detection*; but nothing forces
$\pi$ (hence $\theta_R$) to be **constant across generation steps**.

**Idea: make the routing distribution depend on the local entropy.** At
high-entropy positions the watermark has room to swing the argmax and diversity
is cheap to inject (switching keys actually changes the emitted token); at
low-entropy positions the model is nearly deterministic, so routing barely
affects the output but *still* dilutes the per-token detection variance. An
entropy-adaptive router could concentrate mass (high $\theta_R$, near
single-key, maximal per-token signal) at low-entropy steps and spread mass (low
$\theta_R$, many keys, maximal diversity) at high-entropy steps — spending the
diversity budget only where it converts into actual output variety, while
keeping detection tight where diversity would have been wasted anyway.

**Why this is not in the paper.** TextSeal's adaptive mechanisms (Appendix
C.4/C.5) are *adaptive-skip* rules on the **detection/decoding side** —
deciding when to *skip* watermarking a position (e.g. repeated-context masking,
speculative-decoding routing where $\alpha$ tracks the draft-rejection rate).
Those adapt *whether* a token is routed at all, driven by decoding structure.
The idea here is orthogonal: adapt the **routing distribution's shape**
($N$ and $\pi$, hence $\theta_R$) as a function of **per-token
entropy**, on the generation side, explicitly to trade the diversity/detection
budget position-by-position. That specific combination — entropy-driven
modulation of the $N$-ary routing concentration — is a new lever that only
becomes meaningful *because* of the invariance result: since flat $N$ buys
nothing, the payoff (if any) must come from *varying* the routing where it
matters. Whether it produces a real, measurable gain is an empirical question,
tested by `entropy_adaptive_routing.py`.

---

## 6. Proven vs. hypothesized (no overclaiming)

**Rigorously proven (Sections 3-4), exact math:**

- The generalized mean/variance formulas and $Z = \sqrt{\theta_R}\,Z_{\text{base}}$
  (Section 3.1), strictly generalizing Prop. 6/7.
- The invariance corollary: detection power depends on $\pi$ only via
  $\theta_R = \sum_j\pi_j^2$ — an exact statement, so **"more keys" alone
  provably does not increase detection power** at fixed $\theta_R$.
- The generalized Gamma calibration (Section 4.1) is the paper's Eqs. 5-6 with
  the generalized $\theta_R$; algebraically exact.

**Hypothesized / empirical only (pending experiments in this folder — NOT
claimed as a win here):**

- That at **matched $\theta_R$** (matched detection power), spreading minority
  mass across *many* minor keys ($K>1$) rather than *one* minor key (the
  paper's 2-key scheme) yields **measurably higher output diversity** — the
  claim being that more distinct PRF realizations flip the Gumbel-max argmax
  winner more often at high-entropy positions even though the aggregate
  sum-of-squares statistic is identical. This is **plausible but untested**; it
  could turn out null. It is tested by `rich_key_routing.py`.
- That **entropy-adaptive routing** (Section 5) beats a flat-$\pi$
  scheme on the diversity/detection trade-off. Untested; tested by
  `entropy_adaptive_routing.py`.

The empirical code in this folder must also **verify the invariance holds** —
e.g. simulate two different $(N,\pi)$ with matched $\theta_R$ and
confirm their empirical Z-score / p-value distributions coincide. That is a
check on the *proven* part; the diversity claims are the *unproven* part and
must be reported honestly, including a negative result if that is what the data
show.

---

## Status

- **Theorem (Sections 3-4): derived and rigorous.** The mean/variance/Z-score
  formulas and the $\theta_R$-invariance corollary are exact, follow the paper's
  own race-of-exponentials + per-token conditional-expectation technique, and
  reduce to Prop. 6/7 at $N=2$.
- **Empirical diversity claim (Sections 5-6): pending.** Whether $N>2$ routing
  or entropy-adaptive routing yields measurably better output diversity at
  matched detection power is being tested by `rich_key_routing.py` and
  `entropy_adaptive_routing.py` in this same folder, and must survive
  adversarial scrutiny in a later stage.
- **No verdict is stated here** on whether this extension "beats" the paper —
  that is not decided at the time of writing. A later synthesis step will record
  the final verdict once the experiments and adversarial review are complete.
