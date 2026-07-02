# 3-Minute Video Defense — Script

Optional tie-breaker (0 rubric points, but breaks ties between top valid attempts).
Record a screen share of the public Kaggle notebook + the two key figures. Target
3:00–3:30. Narration is written to be read verbatim; timings are cues, not hard cuts.

---

### [0:00–0:25] Hook + claim
> "Backpropagation's memory cost comes from one thing: to send error backward, it must
> remember the entire forward pass. Our submission removes the backward pass entirely.
> Every weight in this 4.5-billion-parameter language model is trained by a closed-form,
> *local* rule — no autograd, no `loss.backward()`, no optimizer. The payoff is an
> 86-to-89 percent cut in peak VRAM: AdamW needs 81 gigabytes for this model and can't
> fit a T4 at all; ours trains in a measured 11.4 gigabytes."

*(On screen: title cell of the notebook.)*

### [0:25–1:05] The local update — show the code
*(Scroll to Cell 4, "The Custom Optimizer".)*
> "Here is the whole optimizer. `local_loss_and_dG` computes each layer's Forward-Forward
> goodness — the mean squared activation — and its derivative. `ff_grad` turns that into
> a weight update using three local factors: the goodness error, the post-activation, and
> the layer's own input. That's `delta transpose times x` — a matrix multiply. No call
> stack of gradients, no computational graph. `ff_update_layer` applies it in place."

*(Point at the boxed equation in the writeup, Section 3.3.)*
> "Because each layer optimizes only its own loss, the gradient of layer L-plus-one with
> respect to layer L's weights is exactly zero — by construction, not by luck."

### [1:05–1:35] Prove it — the locality audit
*(Scroll to the locality-audit block in Cell 4, run it / show output.)*
> "We don't just claim locality — the notebook audits it at runtime. It records layer
> zero's local loss, then randomly perturbs the *deepest* layer's weights, and re-checks.
> The loss is identical to six decimals. If any global chain rule were hiding in here,
> this number would move. It doesn't: `LOCALITY AUDIT PASS`."

### [1:35–2:10] Scale + no backward, live
*(Cell 3 output.)*
> "Cell 3 instantiates 4.5 billion parameters from fixed random seeds — no checkpoints,
> no distillation — and asserts the count before the first update. And note the top of
> Cell 1:" *(scroll up)* "`torch.autograd.set_grad_enabled(False)` — autograd is globally
> off for the entire run. There is physically no gradient engine active."

### [2:10–2:45] The memory result — the real win
*(Show `assets/memory_vs_size.png`.)*
> "This is the headline. As model size grows, AdamW's optimizer state — fp16 weights, an
> fp32 master copy, gradients, and two Adam moments, eighteen bytes per parameter —
> crosses the T4's 16-gigabyte ceiling at under one billion parameters. Ours stays at two
> bytes per parameter: just the weights. At 4.5 billion, that's 81 gigabytes versus 11.
> Local learning makes T4-scale training *possible at all*."

### [2:45–3:15] Honesty + close
*(Show `assets/loss_curve.png`, then the benchmark scores cell.)*
> "We're candid about scope. In 180 T4-minutes a 4.5-billion model sees about 26 million
> tokens — four orders of magnitude short of what HellaSwag or PIQA need, for *any*
> algorithm, backprop included. So our accuracy sits near chance, and we show the
> arithmetic rather than hide it. What the method *does* deliver is real: perplexity falls
> sixty-fold, and the memory reduction is exact and decisive. That's the efficiency
> breakthrough this challenge asked for. Thanks for watching."

---

## Recording checklist
- [ ] Screen res ≥ 1080p; zoom the notebook font so code is legible.
- [ ] Have Cell 4 (optimizer + audit), Cell 3 output, and both figures pre-loaded in tabs.
- [ ] Upload to YouTube as **unlisted or public**; paste the link into the Writeup Media Gallery.
- [ ] Keep it under 5:00 (target ~3:00). No pretrained models, no external logins shown.
