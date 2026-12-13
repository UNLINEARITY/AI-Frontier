# GEN-1.6

[Official source](https://generalistai.com/blog/gen-1.6)

We’ve been improving our pretraining engine to produce more capable models faster. The result is GEN-1.6: a new class of models that outperform GEN-1.51 with 1.4% of the compute in 1 day, instead of 8 months. These base models are more capable: reaching on average 15% lower error than GEN-1.5 on unseen physical tasks, exhibit 3.2x more multimodal memory, retain one-shot in-context learning capabilities, and are the first models in our suite to reach 99% on long-context recall (i.e. “needle in a haystack”) memory tasks where prior models could only achieve 20%.

Figure 1. Each new pretraining milestone unlocks new capabilities. GEN-1.6 not only reaches lower next action prediction errors than GEN-0,2 GEN-1,3 and GEN-1.51 on a held-out validation set, but also is the first class of models in our suite that can master multimodal memory tasks at 99% success rates.

We believe that a new form of general intelligence will come from models that truly understand the physical world and how to act in it. By studying their unique training dynamics, and how they optimize over vast amounts of physical experience, we’ve been able to develop a series of algorithmic and architectural improvements that continue to compound on each other. This has led to a 71x pretraining compute efficiency multiplier that allows us to train from scratch models that surpass GEN-1.5 in just a fraction of the time and compute. This accelerates experimentation for large-scale robot learning, and improves our ability to iterate on the pretraining science on top of our growing data engine.

These models are now available to Early Access Partners. Sign up for the API waitlist here.
