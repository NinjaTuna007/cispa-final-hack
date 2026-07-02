# TextSeal, for people who know math but not this subfield

This is a from-scratch, intuition-first walkthrough of the TextSeal paper. It
assumes you're comfortable with proofs, probability distributions, and
notation — but it does **not** assume you know what a PRF is, what
"distortion-free" means, or any of this subfield's jargon. Every term gets a
real, precise definition the first time it shows up. Companion to (not a
replacement for) `summary.md`, which is terser and more results-oriented; this
file is for actually building the mental model.

---

## 1. The problem, in one sentence

You want to invisibly stamp "an LLM wrote this" onto generated text, in a way
that (a) a human reader can't tell the difference, (b) only you (holder of a
secret key) can detect the stamp, and (c) the stamp survives editing,
dilution into a longer document, or even being copied into another model's
training data.

That's it. Everything in this paper is machinery for making that stamp
**statistically undetectable to a human** and **statistically detectable to
you**, and then progressively fixing the three ways the basic version of that
idea breaks in practice.

## 2. What "invisible" actually means (distortion-freeness)

Before any mechanism, you need a precise notion of "doesn't change the text."

Let $\mathcal{V}$ be the vocabulary, $\Delta_\mathcal{V}$ the space of
probability distributions over it, $\mathcal{R}$ the space of random seeds
the watermark uses, $\mathcal{K}$ the space of secret keys.

**Definition (single-token non-distortion).** A sampling algorithm
$S: \Delta_\mathcal{V} \times \mathcal{R} \to \mathcal{V}$ is single-token
non-distortionary if for every distribution $\mathbf{p}$ and token $x$:
$$\mathbb{E}_{r\sim\text{Unif}(\mathcal{R})}\big[\mathbb{P}(S(\mathbf{p},r)=x)\big] = p_x.$$
In words: average over all the hidden randomness the watermark injects, and
each token still comes out with *exactly* its original probability. No token
is ever favored or suppressed on average.

**Definition (single-sequence non-distortion, the stronger version).** A
watermarking scheme $P_\text{wm}$ is single-sequence non-distortionary if for
any prompt $\mathbf{x}$ and full response $\mathbf{y}$:
$$\mathbb{E}_{k\sim\text{Unif}(\mathcal{K})}\big[P_\text{wm}(\mathbf{y}\mid\mathbf{x},k)\big] = p_\text{LM}(\mathbf{y}\mid\mathbf{x}).$$
This is strictly stronger — it says the *entire response's* probability is
preserved, not just each token's marginal. A scheme can pass the first test
and still fail this one if, e.g., it reuses the same "random" seed whenever
the same short context repeats (see §6, repeated n-grams).

Why care about two definitions? Because the standard trick (Gumbel-max, next)
provably satisfies the first, weaker one, and needs a small patch to satisfy
the second.

**Contrast — the *other* family of watermarks (so you know what TextSeal is
not):** green-list schemes (Kirchenbauer et al.) pick a pseudo-random subset
of the vocabulary as "green" and just *add a bonus* to green tokens' logits
before sampling. That's simple but **not distortion-free** — it's a real bias
baked into the output distribution, full stop, forever trading quality for
detectability. TextSeal's entire lineage (Gumbel-max) takes a fundamentally
different approach: don't bias the distribution at all — bias *which member
of the distribution's own randomness you land on*. That's the "distortion-free"
magic trick, and it's worth sitting with because it's genuinely clever.

## 3. The core trick: Gumbel-max watermarking

### 3.1 Intuition

Normally, sampling a token from distribution $\mathbf{p} = (p_1,\dots,p_V)$
means: flip a metaphorical weighted coin, get a token out, and nobody
(including you) can predict which one in advance.

Gumbel-max watermarking replaces "true randomness" with **pseudo-randomness
derived from a secret key**. The coin flip *looks* random to anyone without
the key, but if you know the key, you can recompute exactly which token *should*
have won, and check whether it actually did. Do this for every token in a long
piece of text, and chance alignment becomes vanishingly unlikely — so
consistent alignment is strong evidence the key was used.

The genuinely elegant part is *why* substituting pseudo-randomness for real
randomness doesn't change the output distribution at all, even though it's
now fully predictable to the key-holder. That's proved via a neat
race-of-exponentials argument (§3.3 below) — pictured here (this is my own
sketch of the idea, not a figure from the paper):

```mermaid
flowchart LR
    subgraph Race["Independent clocks, one per vocab token"]
        A["token A<br/>clock rate = p_A<br/>ring time Z_A is Exponential(p_A)"]
        B["token B<br/>clock rate = p_B"]
        C["token C<br/>clock rate = p_C"]
    end
    A --> W{"first clock to ring wins"}
    B --> W
    C --> W
    W --> O["emitted token"]
    N["fact: P(token v wins) equals p_v exactly,<br/>no matter how the clocks' seeds were generated"] -.-> W
```

The clocks' "random" ring times come from the PRF instead of true
randomness — but since each $R_v$ still looks uniform, the race's outcome
distribution is untouched.

### 3.2 The PRF — precisely, no hand-waving

**PRF = pseudo-random function.** That's the whole definition: a function
that takes some inputs and a secret key, and outputs something that *looks*
uniformly random to anyone without the key, but is fully deterministic (100%
reproducible) to anyone with it. It is not "AI" or a model — it's closer to a
keyed hash function. TextSeal's appendix gives the literal construction:

Given a candidate token $x$ (an integer ID), a **context window**
$\mathbf{w} = (w_1,\dots,w_k)$ (the IDs of the last $k$ generated tokens —
$k$ is a small fixed number, e.g. 3), and secret key $K$ (also an integer),
compute (the paper's Eqs. 8-9):
$$h'(x,\mathbf{w},K) = \Big(p_2\cdot x + \sum_{i=1}^k w_i\cdot q_i + p_3\cdot K\Big)\cdot p_4$$
$$h(x,\mathbf{w},K) = \text{XORShift}\big(h'(x,\mathbf{w},K)\big) \text{ mod } M$$
where $q_1,\dots,q_k,p_2,p_3,p_4$ are fixed large primes (distinct primes for
the $q_i$'s so that *reordering* the same context tokens changes the hash —
otherwise "cat sat" and "sat cat" as context would collide) and XORShift is a
standard bit-mixing step (XOR a value with a shifted copy of itself) that
spreads the bits out so nearby inputs don't produce nearby outputs. Finally
normalize to $[0,1]$:
$$u = \frac{h(x,\mathbf{w},K)}{M} \in [0,1].$$

That's it — a PRF is just: linear-combine the inputs with fixed primes as
mixing coefficients, XOR-shuffle the bits, take it mod $M$, divide by $M$.
Deterministic given $(x,\mathbf{w},K)$; looks like a fresh $\text{Uniform}[0,1]$
draw to anyone without $K$. Write $R_v := \text{PRF}(v,\mathbf{w},K)$ for the
value assigned to vocabulary token $v$ under the current context and key —
one such value is computed for **every** token in the vocabulary at every
generation step.

### 3.3 Embedding: which token actually gets emitted

At generation step $t$, the model has produced a distribution
$\mathbf{p}^{(t)} = (p_1,\dots,p_V)$ over the vocabulary (this is just the
LLM's normal softmax output — nothing watermark-specific yet). Compute
$R_v$ for every $v$, then select (the paper's Eq. 2, single-key case):
$$x_t = \arg\max_{v} R_v^{1/p_v^{(t)}}.$$

Why this particular formula, and not something simpler? Because of a
beautiful fact about competing exponential race times, which is also the
proof that this is single-token non-distortionary.

**Proposition 1 (restated as Prop. 4 in the appendix).** Let $R_1,\dots,R_V$ be independent, each $R_v\sim\text{Unif}[0,1]$, and $V^\star = \arg\max_v R_v^{1/p_v}$. Then $\mathbb{P}(V^\star=v)=p_v$.

*Proof sketch, and this is the pretty part.* Define $Z_v := -\frac{1}{p_v}\ln(R_v)$.
Since $R_v\sim\text{Unif}[0,1]$, $-\ln(R_v)$ is a standard
$\text{Exponential}(1)$ random variable (this is the standard
inverse-CDF fact: if $U\sim\text{Unif}[0,1]$ then $-\ln U \sim \text{Exp}(1)$).
Scaling an $\text{Exp}(1)$ by $1/p_v$ gives $Z_v \sim \text{Exp}(p_v)$ — i.e.
imagine $V$ independent clocks, clock $v$ ringing at rate $p_v$ (higher $p_v$
= rings sooner on average). Because $\arg\max_v R_v^{1/p_v} = \arg\min_v Z_v$
(a strictly decreasing function of $R_v^{1/p_v}$ flips the arg-max into an
arg-min), **selecting the token with the highest $R_v^{1/p_v}$ is exactly the
same as asking which clock rings first.**

Now the key fact about racing independent exponential clocks: the time of the
first ring is $\text{Exp}(\sum_v p_v) = \text{Exp}(1)$ (since probabilities
sum to 1), and — this is the punchline — *the identity of the clock that
rings first is independent of when it rings*, and is distributed exactly
proportional to its rate: $\mathbb{P}(\text{clock } v \text{ wins}) = p_v/\sum_j p_j = p_v$. (End of proof.)

So: dress up $V$ independent $\text{Unif}[0,1]$ values as exponential race
times weighted by the model's own probabilities, and the winner of the race
is distributed **exactly** as the model's own distribution — regardless of
where those $R_v$ values came from, as long as they're each individually
uniform. That's why swapping "true" uniform randomness for PRF-derived
"fake" uniform randomness doesn't distort anything: the $R_v$'s are still
(computationally) indistinguishable from uniform to anyone without $K$, and
the argmax trick only ever cared about them being uniform.

**Corollary (restated as Cor. 2).** Conditional on $V^\star=v$ actually
winning, its winning value satisfies $R_{V^\star} \sim \text{Beta}(1/p_v, 1)$
— a distribution skewed toward 1 for confident tokens (large $p_v$) and closer
to uniform for unlikely ones. This will matter in a moment.

### 3.4 Detection: recompute and check

Given a piece of text $x^{(1)},\dots,x^{(T)}$, the detector — who has $K$ —
recomputes, for each position $t$, the value $R_t := R^{(t)}_{x^{(t)}}$ that
*would have been* the PRF value for the token that was actually emitted
(using the true preceding $k$-token context and $K$). Define the per-token
score $s_t = -\ln(1-R_t)$ and the sequence score:
$$S_T = -\sum_{t=1}^T \ln(1-R_t).$$

**Why $-\ln(1-R_t)$ and not just $R_t$?** Two reasons work together. First,
watermarked tokens have $R_t$ pulled toward 1 (per the Beta corollary above),
and $-\ln(1-r)\to\infty$ as $r\to 1$ — so this transform is *maximally
sensitive* to exactly the region where the watermark's fingerprint lives.
Second — and this is what makes the statistics tractable — under the null
hypothesis $\mathcal{H}_0$ (unwatermarked text, so $R_t$ is genuinely
$\text{Unif}[0,1]$), $-\ln(1-R_t)$ is *exactly* $\text{Exponential}(1)$
distributed (same inverse-CDF fact as before), so:
$$S_T \sim \Gamma(T,1) \quad \text{under } \mathcal{H}_0$$
(a sum of $T$ iid unit exponentials is a Gamma distribution with shape $T$,
scale 1 — this is a standard fact, not specific to watermarking). That gives
an **exact, closed-form p-value**:
$$\text{p-value}(s) = \mathbb{P}(S_T > s \mid \mathcal{H}_0) = \frac{\Gamma(T,s)}{\Gamma(T)}$$
where $\Gamma(T,s)=\int_s^\infty t^{T-1}e^{-t}dt$ is the upper incomplete
gamma function. Since $T$ is a positive integer here, this ratio has a clean
closed form (no numerical integration or approximation needed): it's exactly
$$\text{p-value}(s) = \sum_{j=0}^{T-1} \frac{e^{-s}s^j}{j!}$$
— i.e., "the probability a $\text{Poisson}(s)$ random variable is less than
$T$." This is the exact false-positive control the paper leans on everywhere:
pick a threshold $\tau$, and the probability of ever flagging genuinely
unwatermarked text as watermarked is *exactly* your chosen $\alpha$, not
approximately.

**How much signal is there, under $\mathcal{H}_1$ (actually watermarked)?**
$$\mathbb{E}[S_T] \geq T + \Big(\frac{\pi^2}{6}-1\Big) H_T, \qquad H_T = -\sum_{t=1}^T p_t\ln(p_t)$$
where $H_T$ is the **entropy of the completion** — literally the Shannon
entropy of the sequence of per-step distributions the model actually used.
Detectability grows with entropy, and $(\pi^2/6-1)\approx0.645$ is a fixed
constant that falls out of the proof (a sum over harmonic-number identities —
mechanical calculus, no deeper meaning, see Prop. 5's proof if curious). The
intuitive takeaway matters a lot more than the constant: **a token where the
model was already 99% sure of the next word carries almost no watermark
signal** ($H\approx 0$, contributes $\approx1$ to $\mathbb{E}[S_T]$, same as
an unwatermarked token would) — **only genuine uncertainty gives the PRF room
to actually swing the outcome.** This single fact motivates the entire
entropy-weighting mechanism in §5.

### 3.5 The one flaw: determinism

Gumbel-max is a **pure function** of (context, key). Same prompt, same key
→ byte-identical output, every single time. That's bad for two reasons: (a)
a user regenerating a response gets no variety, which is a real UX
regression, and (b) if a short context repeats *within* one generation (a
"repeated n-gram"), the watermark deterministically re-picks the exact same
next token, which can trap the model in a repetition loop — and more subtly,
it also breaks the *stronger* single-sequence non-distortion property, because
the joint distribution over a full response is no longer preserved once
repeated contexts always resolve the same way (fixed by "repeated context
masking": on a context's second occurrence, fall back to plain unwatermarked
sampling; this repo's code doesn't need to implement that nuance to be
faithful to the *base* mechanism, but it's worth knowing it exists).

This is the first of the three problems TextSeal exists to fix.

---

## 4. Fix #1: Dual-key routing (restores diversity)

### 4.1 Intuition

If one deterministic key produces one deterministic output, use **two** keys
and flip a coin (a real one, not the PRF) each step to decide which key's
"race" actually generates this token. Now regeneration gives different text
(because the coin flips differently each time), while detection — which
doesn't know which key won at any given step — just checks both and combines
the evidence. Sketch (again, mine, not the paper's):

```mermaid
flowchart TD
    S["step t: flip a real coin"] -->|"prob 1-α"| K1["use key k(1)<br/>Gumbel-max race"]
    S -->|"prob α"| K2["use key k(2)<br/>Gumbel-max race"]
    K1 --> TOK["emitted token x_t"]
    K2 --> TOK
    TOK --> D["detector<br/>(doesn't know which key won)"]
    D --> S1["score under k(1): s^(1)"]
    D --> S2["score under k(2): s^(2)"]
    S1 --> F["fuse: s = (1-α)·s^(1) + α·s^(2)<br/>(early fusion)"]
    S2 --> F
```

### 4.2 The math

Maintain two secret keys $k^{(1)}, k^{(2)}$. At step $t$, use $k^{(1)}$ with
probability $1-\alpha$, else $k^{(2)}$ (probability $\alpha$), and run the
ordinary Gumbel-max rule with whichever key was chosen. $\alpha\in[0,0.5]$ is
a dial: $\alpha=0$ recovers the fully deterministic base scheme (max
detectability, zero diversity); $\alpha=0.5$ is maximum diversity.

**Detection (early fusion):** since the detector doesn't know which key won
at step $t$, it computes *both* candidate scores and blends them by the same
mixing weight used at generation (the paper's Eq. 3):
$$s_t = (1-\alpha)\cdot s_t^{(1)} + \alpha \cdot s_t^{(2)}, \qquad s_t^{(j)} = -\ln(1-R_t^{(j)}).$$

**Why is this the right way to combine two keys' evidence** (as opposed to,
say, running two entirely separate detectors and combining their two
p-values afterward — called "late fusion")? Proposition 7 works out the
expected score under early fusion:
$$\mathbb{E}[S_T] \geq T + \theta_R\Big(\frac{\pi^2}{6}-1\Big)H_T, \qquad \theta_R := \alpha^2+(1-\alpha)^2.$$
Counterintuitively, the *expected signal itself* is actually a bit **lower**
under early fusion than plain single-key detection (since $\theta_R\le1$) —
so the advantage isn't "more signal," it's a **quieter null**: the *variance*
of the null-hypothesis score is also reduced by the same factor $\theta_R$
per token (instead of variance 1 per token, you get variance $\theta_R\le1$),
which is exactly what boosts the Z-score / statistical power:
$$Z = \frac{\mathbb{E}[S\mid\mathcal{H}_1]-\mathbb{E}[S\mid\mathcal{H}_0]}{\sqrt{\text{Var}(S\mid\mathcal{H}_0)}}.$$
Lower variance in the denominator wins even when the numerator shrinks a
little. Appendix C.1.1 formally proves early fusion's Z-score always beats
the best possible late-fusion strategy (Fisher's method or min-p-value across
two independent per-key tests) for every $\alpha\in(0,1)$ — the proof reduces
to showing $\sqrt{\alpha^2+(1-\alpha)^2} > \alpha$, i.e. $(\alpha-1)^2>0$,
true whenever $\alpha\ne 1$. The intuition: late fusion treats the
minority key's tokens as pure noise when scoring the majority key's evidence
(and vice versa); early fusion lets *every single token* contribute at least
partial evidence, however it was generated, which strictly beats throwing
half the tokens away.

**Bonus, for free:** dual-key routing maps naturally onto **speculative
decoding** (a fast-model proposes tokens, a slow "true" model accepts or
rejects them) — assign $k^{(1)}$ to accepted draft tokens and $k^{(2)}$ to
resampled/corrected tokens, and $\alpha$ becomes exactly the empirical
draft-rejection rate. No extra computation, no extra latency: the routing
choice was already being made by the decoding algorithm for an unrelated
reason.

---

## 5. Fix #2: Entropy-weighted detection (uses signal where it exists)

### 5.1 Intuition

Recall from §3.4: a token the model was already certain about contributes
almost nothing to $S_T$ whether or not the watermark is "active" there — the
PRF simply didn't have room to move the outcome. Averaging those
near-zero-signal tokens in on equal footing with genuinely high-entropy
tokens just adds noise. So: **weight each token's contribution to the total
score by how much entropy it had**, i.e. by how much room the watermark
actually had to influence that specific choice.

### 5.2 The math

Estimate each token's local entropy $H_i$ (using a forward pass of some
proxy language model — doesn't need to be the exact generator, just needs a
plausible per-step distribution to compute $H_i=-\sum_v p_v\ln p_v$ from).
Weight:
$$w_i^\text{ent} = 0.1 + 0.9\cdot\frac{H_i-H_\min}{H_\max-H_\min}$$
(normalized within the sequence, floor of 0.1 so no token is *completely*
zeroed out — even confident tokens carry a sliver of evidence). Combined
score:
$$S_\text{combined} = \sum_i w_i^\text{ent}\cdot s_i.$$

**Why can't you just use the same $\Gamma(T,1)$ p-value formula from before?**
Because $S_\text{combined}$ is now a sum of *differently scaled* exponentials
(each $s_i$ is still $\text{Exp}(1)$-ish under $\mathcal{H}_0$, but now
multiplied by a different weight $w_i^\text{ent}$ per position) — that's a
**hypoexponential** distribution, and its exact CDF is a genuinely nasty
closed form (a sum over $n$ terms with coefficients $\prod_{j\ne i}\lambda_j/(\lambda_j-\lambda_i)$
that blow up numerically whenever two weights are close). So instead:
**moment-match to a Gamma distribution.**

This is a general and very reusable trick, worth internalizing on its own:
if you have a sum of independent-but-not-identical random variables and its
exact distribution is ugly, find a *simple* family with the same first two
moments (mean and variance) and pretend it's that. Here's the derivation from
scratch (the paper just cites the result, Eqs. 5-6 — this is the actual
five-line derivation):

Under $\mathcal{H}_0$, each raw score $s_i$ has mean 1 and variance $\theta_R$
(from §4.2 — with a single key, $\theta_R=1$; with dual-key routing,
$\theta_R=\alpha^2+(1-\alpha)^2$). So the weighted term $w_i s_i$ has:
$$\mathbb{E}[w_i s_i] = w_i, \qquad \text{Var}(w_i s_i) = w_i^2\,\theta_R.$$
Summing over independent terms:
$$\mathbb{E}[S_\text{combined}] = \sum_i w_i, \qquad \text{Var}(S_\text{combined}) = \theta_R\sum_i w_i^2.$$
A $\Gamma(k,\theta)$ distribution has mean $k\theta$ and variance $k\theta^2$.
Match both:
$$k\theta = \sum_i w_i \qquad (\text{mean}) \qquad\qquad k\theta^2 = \theta_R\sum_i w_i^2 \qquad(\text{variance})$$
Divide variance by mean: $\theta = \frac{\theta_R\sum_i w_i^2}{\sum_i w_i}$.
Then $k = \frac{\sum_i w_i}{\theta} = \frac{(\sum_i w_i)^2}{\theta_R\sum_i w_i^2}$.
So (matching the paper's Eq. 5):
$$\theta_\text{new} = \theta_R\,\frac{\sum_i (w_i^\text{ent})^2}{\sum_i w_i^\text{ent}}, \qquad k_\text{new} = \frac{\big(\sum_i w_i^\text{ent}\big)^2}{\theta_R\sum_i (w_i^\text{ent})^2}$$
and the p-value is just the upper tail of that fitted Gamma (the paper's Eq. 6):
$$\text{p-value}(S_\text{combined}) = 1 - F_\Gamma(S_\text{combined};\,k_\text{new},\theta_\text{new}).$$

**Why $\sqrt{H_i}$ specifically, and not, say, $H_i$ or $H_i^{1.5}$?** This
was settled empirically (Fig. 9): concave weighting functions
($\sqrt{H}$, $\log H$) beat linear and superlinear ones by *orders of
magnitude* in detection power on a real radioactivity task. Concavity means
it upweights uncertain positions a lot relative to confident ones, but
*without* letting the very-highest-entropy tokens (which are also the
noisiest, least-reliable-signal tokens) completely dominate the sum the way
a superlinear weight would.

---

## 6. Fix #3: Localized detection (finding the needle in the haystack)

### 6.1 Intuition

A single global p-value over an entire document has two failure modes:

- **Dilution.** If 400 watermarked tokens are pasted into an 8,000-token
  human essay, the global test averages the strong signal from those 400
  tokens against near-zero signal from the other 7,600 — like trying to hear
  a whisper by averaging its volume with a mostly-silent room; the average
  itself just isn't loud.
- **Fragmentation.** If the watermark is scattered across several
  non-contiguous spans, a *global* sum can't even in principle distinguish
  "500 tokens of strong signal in one place" from "500 tokens scattered
  incoherently" — spatial arrangement is invisible to a single running sum.

The fix: instead of one test over the whole document, run *many* tests over
candidate sub-windows, and report the most significant one you find. The
catch (and this is the genuinely deep part) is that testing more places to
find something makes you more likely to find "something" **by pure chance**
— you have to pay a statistical tax for how many places you looked, or your
false-positive guarantee is a lie.

### 6.2 Which windows do you even test? (and why not all of them)

A document of length $n$ has $\binom{n}{2}\approx n^2/2$ possible contiguous
intervals. Testing all of them is both computationally infeasible for long
documents and, per the multiple-testing tax below, would demand an
astronomically strict per-window threshold to keep the overall false-positive
rate under control.

Instead, restrict to a **dyadic grid**: window lengths
$L \in \{L_0, 2L_0, 4L_0, \dots, 2^{\lfloor\log_2 n\rfloor}\}$ where
$L_0 = 2^{\lceil\log_2 L_\min\rceil}$ is the smallest power of two at least
$L_\min$ (a minimum zone length you care about, e.g. 50 tokens). For each
length $L$, slide the window across the text with **stride $L/2$** (half its
own length). This "geometric cover" guarantees that any true watermarked
region of length $\geq L_\min$ is at least 50% covered by *some* grid window
(worst case: the true region straddles the boundary between two adjacent
grid windows at its own scale — but then the next coarser scale up will
contain it more fully). The total number of candidate windows is provably
bounded (the paper's Eq. 23):
$$M = \sum_{k=\lceil\log_2 L_\min\rceil}^{\lfloor\log_2 n\rfloor} \Big\lfloor\frac{n-2^k}{2^{k-1}}\Big\rfloor + 1 \;\approx\; \frac{4n}{L_0}$$
— **linear** in $n$, not quadratic. That's the computational fix. Here's a
sketch of what the grid looks like for one short document (again, my own
illustration, not the paper's figure):

```
tokens:      [ h u m a n   t e x t | W W W W W W W W | h u m a n   t e x t ]
                                     ^^^^^^^^^^^^^^^^  actual watermarked span

length L0   : [--][--][--][--][--][--][--][--][--][--][--][--][--][--]   (stride L0/2)
length 2*L0 : [----][----][----][----][----][----][----]
length 4*L0 : [--------][--------][--------]
                              ...
                          ^^^^^^^^ some window at some scale mostly
                                   overlaps the true span -> gets flagged,
                                   masked, and the search repeats on the rest
```

That's the whole "geometric cover search": a handful of window sizes, each
doubling, each slid by half its own length — few enough windows to be fast
and to keep the Bonferroni tax small, but dense enough that nothing of
interest can slip between the cracks.

### 6.3 Scoring windows cheaply, then rigorously

Computing the exact entropy-weighted Gamma p-value (§5) for all $M$ windows
would still be expensive if $M$ is large. Two-stage pipeline:
1. **Fast filter.** Precompute prefix sums of the *unweighted* raw scores
   $s_i$ once, in $O(n)$. Now any window's raw score sum is an $O(1)$
   lookup (subtract two prefix sums). Rank all $M$ candidates by this cheap
   proxy.
2. **Rigorous scoring.** Only for the top few candidates, actually compute
   the real entropy-weighted moment-matched Gamma p-value from §5.

**Greedy extraction:** take the single most significant window found, flag
it as watermarked, **mask its tokens** (zero out their contribution), and
repeat the whole search on the leftover ("residual") text — this is how you
find *multiple*, disjoint watermarked zones, up to a cap $Y_\max$ (default
5) so the search terminates.

### 6.4 Paying (and proving) the multiple-testing tax

If you test $M$ independent hypotheses and flag anything with p-value below
some $\epsilon/M$... wait, work through *why* that's the right correction,
because it's a clean, short proof and it's exactly what's used (Eq. 25 in
the appendix):

You want the family-wise error rate (**FWER** — the probability of *at
least one* false positive across the *whole* search, not per-window) to be
at most $\epsilon$, under the null hypothesis that the text is entirely
unwatermarked. By the union bound (probability of a union is at most the sum
of probabilities — always true, no independence needed):
$$\mathbb{P}\Big(\bigcup_{i=1}^K \{p_i \le \epsilon/K\}\ \Big|\ \mathcal{H}_0\Big) \le \sum_{i=1}^K \mathbb{P}\Big(p_i\le\frac{\epsilon}{K}\ \Big|\ \mathcal{H}_0\Big) = K\cdot\frac{\epsilon}{K} = \epsilon.$$
That's the entire proof of Bonferroni correction — divide your significance
budget evenly across every hypothesis you test, and no matter how many that
is, the *total* chance of any false alarm across all of them is still
capped at $\epsilon$. Apply this to (a) which single window ($M$ choices)
and (b) which combination of $y$ disjoint windows out of $M$
($\binom{M}{y}$ ways), plus (c) which $y\in[1,Y_\max]$ you settled on. In
log-space, the corrected p-value for a $y$-zone finding is (the paper's Eq. 24):
$$\ln p_\text{corrected} = \ln p_\text{raw} + \ln\binom{M}{y} + \ln Y_\max.$$
The adaptive ensemble then just takes the best (smallest) *corrected*
p-value across three strategies — global (no search, no tax), single-best
window (tax $=\ln M$), or multi-region (tax $=\ln\binom{M}{y}+\ln Y_\max$) —
plus one more flat factor of 3 (from choosing among these three strategies
themselves). An unedited, fully-watermarked document only pays that flat
$\log_{10}3\approx0.48$ tax via the global branch — negligible — while a
genuinely localized watermark still gets found by paying the (much smaller
than global-test-failure) multi-region tax.

### 6.5 When does localization actually help? (the crossover point)

Worth being precise about this instead of hand-waving "localization is
better." Let $n$ be the document length, $\rho$ the *fraction* of tokens
that are watermarked ($w=\rho n$ actual watermarked tokens), and
$\Delta^2 = \delta^2/2$ where $\delta$ is the per-token signal-to-noise ratio
between watermarked and null scores. Rough log-p-value accounting (Gaussian
tail approximation, $\ln p \approx -Z^2/2$):

- **Global test:** signal is diluted across the *whole* document
  ($Z_\text{global}=\rho\delta\sqrt{n}$), giving $\mathbb{E}[\ln p_\text{global}]\approx-\rho^2 n\Delta^2$
  — **quadratic** in $\rho$, because both the numerator (signal) and the
  effective sample size shrink together as the watermark gets sparser.
- **Localized test:** if it correctly isolates just the $\rho n$ watermarked
  tokens into $y$ zones, the raw signal is $\mathbb{E}[\ln p_\text{local,raw}]\approx-\rho n \Delta^2$
  — **linear** in $\rho$ — but pays a tax $\approx 2y\ln n$ for the search.

Localization wins exactly when its (much better) linear scaling beats the
tax:
$$\rho(1-\rho) > \frac{2y\ln n}{n\Delta^2}.$$
Translation: **localization is the right tool precisely when the watermark
is a small, concentrated fraction of a long document** — exactly the
"AI paragraph pasted into a human report" scenario the paper is built for.
If the watermark covers most of the document ($\rho\to1$), the left side
shrinks back toward 0 and the fixed search tax stops being worth paying —
just use the global test.

---

## 7. Bonus mechanism: radioactivity (detecting distillation)

### 7.1 Intuition

Suppose someone trains their own ("student") model by fine-tuning on your
("teacher") model's watermarked outputs — e.g. scraping your API to build a
cheaper competitor, or contaminating a benchmark with your generations. The
student never sees your secret key $K$. But if it was trained to imitate text
that was *systematically* nudged toward certain tokens (by the watermark),
some of that nudge can get baked into the student's own learned preferences —
a faint, second-hand echo of your watermark, inherited the same way a
photocopy inherits noise from the original. Detecting that echo is the
**radioactivity test**. Sketch (mine, not the paper's):

```mermaid
flowchart LR
    T["teacher model<br/>(knows K)"] -->|"watermarked traces"| S["student model<br/>(trained on those traces,<br/>never sees K)"]
    S --> TF["teacher-forcing pass:<br/>feed TRUE prefix,<br/>read student's top-1 guess x-hat_t"]
    TF --> SC["score x-hat_t against<br/>the ORIGINAL PRF(dot, w_t, K)"]
    SC --> P{"guesses skew toward high-PRF<br/>tokens more than chance?"}
    P -->|"yes, significant"| Flag["student learned<br/>an echo of the watermark"]
```

### 7.2 The test, precisely

**Teacher-forcing setup.** Feed a watermarked training trace into the
(suspect) student, one token at a time, always giving it the *true* preceding
tokens (never its own past guesses — that's what "teacher forcing" means).
At each position $t$, record the student's own top-1 prediction:
$\hat{x}_t = \arg\max_v P_\theta(v\mid x_{<t})$. Why teacher-forcing and not
just letting the student generate freely? Because free generation mixes in
sampling noise and the student's own generation quality — teacher forcing
isolates *only* "what would this model's learned preferences pick here,"
which is the only thing that could carry a watermark echo. It's also cheap:
one forward pass per trace, no autoregressive generation needed.

**Test statistic.** Score each predicted token against the *original*
watermark PRF: $R_t = \text{PRF}(\hat{x}_t, \mathbf{w}_t, K)$, where
$\mathbf{w}_t$ is the trigram of *teacher* tokens preceding position $t$ (the
detector still needs $K$ — this test is for the *watermark owner* to run
against a suspect student, not something a third party can do blind). If the
student internalized the bias, its top-1 guesses will skew toward
high-$R$ tokens more than chance would predict, and the usual $S_T$ /
p-value machinery from §3.4 (or the entropy-weighted version from §5, for
TextSeal specifically) picks that up.

**Deduplication — and this part is not optional, it's what makes the test
valid at all.** Two separate reasons for two separate levels:
- **Within a trace:** each specific context window $\mathbf{w}_t$ is scored
  only *once* per trace, even if it recurs later in the same trace. Why:
  during teacher forcing, the *teacher's own high-PRF token* is sitting right
  there in the student's input context every time that n-gram repeats — the
  student could simply be **copying from context via attention**, not
  reproducing an internalized bias. Scoring the same n-gram twice would count
  that copying as if it were independent evidence, when it might be the same
  (non-)evidence twice.
- **Across traces:** all (context-window, predicted-token) pairs are pooled
  globally and deduplicated, because the PRF is a **deterministic** function
  of (token, context, key) — if the identical (context, prediction) pair shows
  up in two different traces, its score $R$ is *literally the same number*
  both times. Counting it twice would silently violate the independence
  assumption the whole p-value derivation in §3.4 depends on (recall: $S_T$'s
  null distribution being an exact Gamma relied on the $s_t$'s being
  independent draws — repeat the same value and they aren't).

Only after this two-level dedup do you sum the remaining scores into
$S_n = \sum_t -\ln(1-R_t)$ over the $n$ unique scored positions and get a
statistically valid p-value.

### 7.3 What they actually found

All three watermarks tested (plain Gumbel-Max, TextSeal, SynthID) transfer
through LoRA distillation with detection power far past the significance
threshold — radioactivity isn't unique to TextSeal, it's a shared property
of PRF-based watermarks. Under *equalized* training-data controls (same
number of traces, or same token count, across methods — to rule out "one
method just had more surviving training data" as a confound), Gumbel-Max's
fully-deterministic per-token signal is actually the *strongest* single-token
signal; TextSeal is competitive and can win in the *uncontrolled*
(realistic) setting specifically because its diversity means more of its
generated traces survive the quality filter in the first place — more usable
training data, not a stronger per-token echo.

---

## 8. How the pieces fit together (the whole system in one paragraph)

Every generation step, TextSeal flips a biased coin to pick key $k^{(1)}$ or
$k^{(2)}$ (§4), then runs the base Gumbel-max race (§3) with that key's PRF
values to pick the next token — the output distribution is, in expectation
over all this hidden randomness, *identical* to the underlying LLM's own
distribution (§2's whole point). At detection time, for a full document you
don't just sum all the tokens' scores — you weight each by how much entropy
it had (§5, since confident tokens carry no signal anyway), search a compact
grid of candidate sub-windows to find *where* the signal is concentrated
(§6, paying a provably-bounded statistical tax for the privilege), and if
you're auditing for stolen/distilled outputs rather than provenance, you can
run the exact same PRF-scoring machinery against a suspect model's own
predictions under teacher forcing (§7).

## 9. Glossary (everything introduced above, in one place)

| Term | Precise meaning |
|---|---|
| **PRF** | Pseudo-random function: deterministic given (input, secret key $K$), looks uniformly random without $K$. Eqs. 8-9 give the literal hash. |
| **Distortion-free** | The watermark's output distribution equals the original LLM's, in expectation over the watermark's own hidden randomness. Two strengths: single-token (§2, Def. 1) and single-sequence (§2, Def. 2, strictly stronger). |
| **Context window $\mathbf{w}$** | The last $k$ generated tokens; input to the PRF alongside the candidate token and key. |
| **$R_v$** | $\text{PRF}(v,\mathbf{w},K)\in[0,1]$ — the pseudo-random value assigned to vocab token $v$ at the current step. |
| **Gumbel-max rule** | $x_t=\arg\max_v R_v^{1/p_v}$ — equivalent to "which of $V$ independent exponential-race clocks (rate $p_v$) rings first," which is why the winner's marginal distribution is exactly $\mathbf{p}$ (§3.3). |
| **$S_T$ / detection score** | $-\sum_t \ln(1-R_t)$ over the actually-emitted tokens; $\sim\Gamma(T,1)$ under $\mathcal{H}_0$, giving an exact closed-form p-value. |
| **$H_T$ / entropy** | $-\sum p_t\ln p_t$ of the completion; detectability provably scales with it — confident tokens carry ~no signal. |
| **Dual-key routing** | Randomly alternate between two secret keys ($k^{(1)}$ w.p. $1-\alpha$, $k^{(2)}$ w.p. $\alpha$) to restore output diversity while staying distortion-free. |
| **Early fusion** | Combine both keys' per-token scores *before* computing one p-value ($s_i=(1-\alpha)s_i^{(1)}+\alpha s_i^{(2)}$) — strictly more powerful than combining two separate p-values after the fact (late fusion), because it never treats either key's tokens as pure noise. |
| **$\theta_R=\alpha^2+(1-\alpha)^2$** | The null-hypothesis variance per token under dual-key early fusion (vs. variance 1 for single-key) — this reduction, not a signal increase, is where dual-key routing's statistical power actually comes from. |
| **Entropy weighting** | Multiply each token's score by $w_i^\text{ent}=0.1+0.9\cdot\frac{H_i-H_\min}{H_\max-H_\min}$ so low-entropy (low-signal) tokens count for less. |
| **Moment-matched Gamma approximation** | Since a weighted sum of non-identical exponentials (a "hypoexponential") has an ugly exact CDF, fit a Gamma distribution with the same mean/variance instead (derivation in §5.2) — gives a fast, well-calibrated p-value. |
| **FWER** | Family-wise error rate: the probability of *at least one* false positive across an entire multi-window search (as opposed to a per-window rate). Controlled via Bonferroni correction (union bound, §6.4). |
| **Geometric / dyadic cover search** | Search only window lengths that double each time ($L_0,2L_0,4L_0,\dots$), each slid at half its own length — gives $O(n/L_0)$ candidate windows instead of $O(n^2)$, while still covering any region of interest. |
| **Bonferroni correction** | Divide your total false-positive budget $\epsilon$ evenly across all $K$ hypotheses tested; guarantees overall FWER $\le\epsilon$ regardless of $K$ or dependence between tests (union-bound proof, §6.4). |
| **Radioactivity** | A watermark is "radioactive" if a model trained on its watermarked outputs inherits a detectable trace, even without access to the secret key. |
| **Teacher forcing** | Feed a model the *true* preceding tokens at every position (never its own past predictions) and record what it would have predicted — isolates learned preference from sampling noise/generation quality. |
| **Within/across-trace deduplication** | Score each distinct (context-window) once per trace (else the student could just be copying from visible context) and each distinct (context, predicted-token) pair once globally (else you double-count a deterministic PRF value and break the independence the p-value relies on). |
