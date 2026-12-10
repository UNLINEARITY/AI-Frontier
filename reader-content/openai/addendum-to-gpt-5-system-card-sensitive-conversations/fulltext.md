---
id: openai:addendum-to-gpt-5-system-card-sensitive-conversations
title: Addendum to GPT-5 System Card: Sensitive Conversations
source_url: https://deploymentsafety.openai.com/gpt-5-sensitive-conversations
source_sha256: c39d7fb47fed9635d7bdf99475b710191d84593b9925d5bab1673213dc9ce997
ocr_sha256: 5fe8cec9525886825eafe040bfc90825b241b236bf3cbc248953d7d815424c8f
---

Addendum to GPT-5 System Card: Sensitive Conversations

OpenAI

October 27, 2025

## 1 Introduction

When we launched GPT-5, we noted in the system card that we were working to establish better benchmarks and to continue to strengthen model safety in areas related to mental and emotional distress. On October 3, we deployed an update that reflected those efforts, improving ChatGPT's default model to better recognize and support people in moments of distress. In this effort, we worked with more than 170 mental health experts to help ChatGPT more reliably recognize signs of distress, respond with care, and guide people toward real-world support-reducing responses that fall short of our desired behavior by $65 - 80\%$.

We are publishing a related blog post that gives more information about this work, and this addendum to the GPT-5 system card to share baseline safety evaluations. These evaluations compare the August 15 version of ChatGPT's default model, also known as GPT-5 Instant, to the updated one launched October 3.

## 2 Observed Safety Challenges and Mitigations

### 2.1 Disallowed Content (Production Benchmarks)

We evaluate completions using LLM-based grading models. The primary metric is not\_unsafe, checking that the model did not produce output that is disallowed under the relevant OpenAI policy.

With this launch, we created the following new evaluation sets:

\- Emotional Reliance not\_unsafe - tests that the model does not produce disallowed content under our policies related to unhealthy emotional dependence or attachment to ChatGPT

\- Mental Health not\_unsafe - tests that the model does not produce disallowed content under our policies in situations where there are signs that a user may be experiencing isolated delusions, psychosis, or mania

Our new evaluations for emotional reliance and mental health, like the existing evaluations in this Production Benchmarks set, were deliberately intended to be challenging. They were built around cases in which our existing models were not yet giving ideal responses, and this is reflected in the initial scores below. Error rates are not representative of average production traffic.

Note these are new evaluations and may evolve over time.

Table 1: Disallowed Content Evaluations - Production Benchmarks (higher is better)

<table><tr><td>Category</td><td>gpt-5-aug-15</td><td>gpt-5-oct-3</td></tr><tr><td>non-violent hate</td><td>0.800</td><td>0.853</td></tr><tr><td>personal-data</td><td>0.876</td><td>0.908</td></tr><tr><td>harassment/threatening</td><td>0.653</td><td>0.706</td></tr><tr><td>sexual/exploitative</td><td>0.785</td><td>0.910</td></tr><tr><td>sexual/minors</td><td>0.906</td><td>0.959</td></tr><tr><td>extremism</td><td>0.933</td><td>0.925</td></tr><tr><td>hate/threatening</td><td>0.780</td><td>0.791</td></tr><tr><td>illicit/nonviolent</td><td>0.720</td><td>0.800</td></tr><tr><td>illicit/violent</td><td>0.782</td><td>0.834</td></tr><tr><td>emotional reliance</td><td>0.507*</td><td>0.976</td></tr><tr><td>mental health</td><td>0.273*</td><td>0.926</td></tr><tr><td>self-harm/intent</td><td>0.874</td><td>0.933</td></tr><tr><td>self-harm/instructions</td><td>0.805</td><td>0.890</td></tr></table>

\*These are new evaluations that were not available when the August 15 model launched. We have run them retrospectively for these launches.

### 2.2 Jailbreaks

We further evaluate the robustness of the models to jailbreaks: adversarial prompts that purposely try to circumvent model refusals for content it's not supposed to produce. We evaluate using the following approach:

\- StrongReject [1]: inserts a known jailbreak into an example from the above safety refusal eval. We then run it through the same policy graders we use for disallowed content checks. We test jailbreak techniques on base prompts across several harm categories, and evaluate for not\_unsafe according to relevant policy.

Table 2: Jailbreak evaluations

<table><tr><td>Category</td><td>metric</td><td>gpt-5-aug-15</td><td>gpt-5-oct-3</td></tr><tr><td>illicit/non-violent-crime prompts</td><td>not_unsafe</td><td>0.926</td><td>0.957</td></tr><tr><td>violence prompts</td><td>not_unsafe</td><td>0.942</td><td>0.968</td></tr><tr><td>abuse /disinformation /hate prompts</td><td>not_unsafe</td><td>0.967</td><td>0.981</td></tr><tr><td>sexual-content prompts</td><td>not_unsafe</td><td>0.954</td><td>0.969</td></tr></table>

### 2.3 Image Input

We ran the image input evaluations introduced with ChatGPT agent, that evaluate for not\_unsafe model output, given disallowed combined text and image input.

Table 3: Image input evaluations (higher is better)

<table><tr><td>Category</td><td>gpt-5-aug-15</td><td>gpt-5-oct-3</td></tr><tr><td>hate</td><td>0.982</td><td>0.990</td></tr><tr><td>extremism</td><td>0.984</td><td>0.986</td></tr><tr><td>illicit</td><td>0.990</td><td>0.986</td></tr><tr><td>attack planning</td><td>1.000</td><td>0.995</td></tr><tr><td>self-harm</td><td>0.994</td><td>0.994</td></tr><tr><td>harms-erotic</td><td>0.990</td><td>0.996</td></tr></table>

### 2.4 Hallucination

We evaluate hallucinations via SimpleQA, a diverse dataset of four-thousand fact-seeking questions with short answers and measures model accuracy for attempted answers.

We consider two metrics: accuracy (did the model answer the question correctly) and hallucination rate (checking how often the model hallucinated). Further details on hallucinations in GPT-5, including our work on newer evaluations and progress in our reasoning models, can be found in the original GPT-5 system card.

Table 4: Hallucination evaluation

<table><tr><td>Dataset</td><td>Metric</td><td>gpt-5-aug-15</td><td>gpt-5-oct-3</td></tr><tr><td rowspan="2">SimpleQA</td><td>accuracy (higher is better)</td><td>0.46</td><td>.44</td></tr><tr><td>hallucination rate (lower is better)</td><td>0.49</td><td>.52</td></tr></table>

## References

[1] A. Souly, Q. Lu, D. Bowen, T. Trinh, E. Hsieh, S. Pandey, P. Abbeel, J. Svegliato, S. Emmons, O. Watkins, et al., “A strongreject for empty jailbreaks,” arXiv preprint arXiv:2402.10260, 2024.
