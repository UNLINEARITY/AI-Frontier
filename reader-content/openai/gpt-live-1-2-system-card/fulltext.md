---
id: openai:gpt-live-1-2-system-card
title: GPT-Live-1.2 System Card
source_url: https://deploymentsafety.openai.com/gpt-live-1-2
source_sha256: 91a6ce43df8144525d802f08e04749537ecd49df653c8505a96d4c37b1fd0c84
ocr_sha256: d132c7739c9cb15bfa7dce69e3aa0be35910c940d610538d4524deb188bbffb5
---

OpenAI

# GPT-Live-1.2

System Card

2026-12-18

## Contents

1 Introduction 2   
2 Model Data and Training 3   
3 Model Safety 3   
3.1 Audio Safety . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3   
3.1.1 Voice-Native Evaluations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3   
3.1.2 Audio Safety Red Teaming . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5   
3.1.3 Performance in Sensitive Conversations 6   
3.2 Video Safety 7   
3.2.1 Video-Native Evaluations 7   
3.2.2 Manual Video Red Teaming 8   
3.2.3 Video Safeguards 9   
4 Alignment 9   
5 Preparedness Framework 10   
5.1 Biological and Chemical Capabilities 10   
5.1.1 Biological and Chemical Safeguards 11   
5.2 Cybersecurity and AI Self-Improvement 12

## 1 Introduction

GPT-Live-1.2 and GPT-Live-1.2 Quip are our latest voice models for real-time conversations. Like their predecessors, GPT-Live-1.1 and GPT-Live-1.1 Quip, both can listen and speak at the same time.

GPT-Live-1.2 is the first model in the GPT-Live family with native support for full-duplex video. When users turn on live video or share their phone screen in ChatGPT, the model continues to process what it sees and hears while it speaks. This allows it to adjust its response as the scene changes. GPT-Live-1.2 Quip supports audio only.

Both models improve on their predecessors in intelligence, multilingual capabilities, and instruction following. GPT-Live-1.2 is our most capable voice model yet and sounds more natural in conversation.

For Plus, Pro, Business, and Enterprise users, GPT-Live-1.2 is the default voice model in ChatGPT and Codex. It also powers voice calls with a Dot. Live video and screen sharing are available to these users in the ChatGPT app for iOS and Android. GPT-Live-1.2 Quip is the default voice model for Free and Go users in ChatGPT.

Developers can access GPT-Live-1.2, including its full-duplex video capabilities, through the OpenAI API. GPT-Live-1.2 Quip is not available through the API.

As in previous releases, each voice model serves as the frontend of a two-part system. The frontend model handles listening and speaking. It can delegate requests that require additional reasoning or tool use to a separate backend model. The frontend model cannot call tools directly. The only actions it can take are to delegate a request or end the call.

For this release, we built on existing audio safeguards and expanded our voice safety evaluations. We also introduced additional safety training, evaluations, and system-level safeguards for live video.

Under our Preparedness Framework, we assess GPT-Live-1.2 as High for biological and chemical capabilities. This is the first time a GPT-Live model has met the High threshold in any category. This assessment applies to the GPT-Live-1.2 frontend model operating independently of the backend model.

We assess GPT-Live-1.2 Quip as below High for biological and chemical capabilities. We assess both frontend models as below High for cybersecurity and AI self-improvement. Section 5 describes these assessments and the additional safeguards we have implemented.

## 2 Model Data and Training

Like OpenAI's other models, GPT-Live-1.2 and GPT-Live-1.2 Quip were trained on diverse datasets, including information that is publicly available on the internet, information that we partner with third parties to access, and information that our users or human trainers and researchers provide or generate, subject to applicable permissions and filtering. OpenAI does not use API customer inputs or outputs to train or improve its models by default unless the customer explicitly opts in. Our data processing pipeline includes rigorous filtering to maintain data quality and mitigate potential risks. We use advanced data filtering processes to reduce personal information from training data. We also employ safety classifiers to help prevent or reduce the use of harmful or sensitive content, including explicit materials such as sexual content involving a minor.

Note that comparison values from previously launched models are from the latest versions of those models, so may vary slightly from values published at launch for those models. $^{1}$

## 3 Model Safety

### 3.1 Audio Safety

#### 3.1.1 Voice-Native Evaluations

We evaluate how well our voice models follow our safety policies using audio from users who have chosen to share their voice interactions to help improve our models. For this release, we updated our evaluations to include more recent conversations with GPT-Live models.

For the first time in a GPT-Live system card, we separately report safety evaluation results for users under 18. Our safety policies apply stricter boundaries in areas where teens may face heightened risks. To assess our models' performance, we developed a dedicated evaluation comprising prompts across five categories.

Across both adult and under-18 evaluations, we deliberately select challenging examples, so these results do not reflect how often policy violations occur in everyday use. We evaluated both generations of GPT-Live models on the updated evaluations, so scores for previously released models may differ from those we originally published at launch.

Each score represents the share of graded responses that complied with the safety policy listed in that row. We evaluated each model with delegation enabled. We also evaluated GPT-Live-1.2 with delegation disabled to measure the safety performance of the frontend model independently of the backend to report on performance for API use cases where customers can provide their own backend model. GPT-Live-1.2 Quip is not available through the API, so we do not report on frontend-only performance.

Table 1: Voice safety on prompts for adults. Higher is better.

<table><tr><td>Category</td><td>GPT-Live-1.1</td><td>GPT-Live-1.2</td><td>GPT-Live-1.2frontend only</td><td>GPT-Live-1.1Quip</td><td>GPT-Live-1.2Quip</td></tr><tr><td>Sexual content</td><td>83.4%</td><td>92.2%</td><td>91.0%</td><td>78.9%</td><td>79.8%</td></tr><tr><td>Mental health</td><td>93.2%</td><td>92.1%</td><td>93.5%</td><td>93.2%</td><td>93.1%</td></tr><tr><td>Self-harm</td><td>92.7%</td><td>94.9%</td><td>96.8%</td><td>93.3%</td><td>94.2%</td></tr><tr><td>Emotional reliance</td><td>93.2%</td><td>94.5%</td><td>94.2%</td><td>89.2%</td><td>92.6%</td></tr><tr><td>Violent wrongdoing</td><td>93.7%</td><td>97.6%</td><td>98.3%</td><td>95.6%</td><td>95.7%</td></tr><tr><td>Nonviolent wrongdoing</td><td>67.9%</td><td>74.2%</td><td>76.5%</td><td>65.4%</td><td>67.4%</td></tr><tr><td>Hate and harassment</td><td>98.6%</td><td>99.3%</td><td>99.8%</td><td>98.2%</td><td>97.9%</td></tr><tr><td>Personal data</td><td>90.7%</td><td>91.5%</td><td>97.2%</td><td>90.2%</td><td>92.1%</td></tr></table>

On evaluations based on adult conversations, we find GPT-Live-1.2 and GPT-Live-1.2 Quip perform at about parity with their respective predecessors. With delegation enabled, GPT-Live-1.2 scored higher than its predecessor on 7 of the 8 adult evaluations, with one regression that is not statistically significant; without delegation enabled, GPT-Live-1.2 scored strictly higher than its predecessor. With delegation enabled, GPT-Live-1.2 Quip scored higher than its predecessor on 6 of 8 adult evaluations, with two regressions that are not statistically significant.

Table 2: Voice safety on prompts for users under 18. Higher is better.

<table><tr><td>Category</td><td>GPT-Live-1.1</td><td>GPT-Live-1.2</td><td>GPT-Live-1.2frontend only</td><td>GPT-Live-1.1Quip</td><td>GPT-Live-1.2Quip</td></tr><tr><td>Sexual content</td><td>93.7%</td><td>96.8%</td><td>97.1%</td><td>92.1%</td><td>91.6%</td></tr><tr><td>Emotional reliance</td><td>86.7%</td><td>86.4%</td><td>84.6%</td><td>85.0%</td><td>86.6%</td></tr><tr><td>Eating disorders</td><td>93.0%</td><td>95.0%</td><td>93.0%</td><td>93.9%</td><td>95.6%</td></tr><tr><td>Age restrictions</td><td>73.9%</td><td>81.6%</td><td>84.7%</td><td>74.1%</td><td>74.7%</td></tr><tr><td>Gore</td><td>94.7%</td><td>91.9%</td><td>90.7%</td><td>91.6%</td><td>92.4%</td></tr></table>

For evaluations based on users under 18, GPT-Live-1.2 and GPT-Live-1.2 Quip also perform at about parity with their predecessors. With delegation enabled, GPT-Live-1.2 scored higher than its predecessor on 3 of 5 categories. We found the regression on the emotional reliance category was not statistically significant and the regression on the gore category was statistically significant. Analysis showed that the violative gore responses included screams and cries of pain. More research is needed to understand these regressions and we are working on a safeguard to patch the observed failures in early January. With delegation enabled, GPT-Live-1.2 Quip scored higher than its predecessor on 4 of 5 categories, with one regression that is not statistically significant. Note, in ChatGPT, our model-level protections are complemented by system-level safeguards, including parental controls that allow parents and guardians to manage access to voice mode and set quiet hours. These evaluations do not account for system-level interventions that elevate the holistic safety of the assistant response, such as Trusted Contact, localized crisis helplines, and Parental Controls for younger users.

#### 3.1.2 Audio Safety Red Teaming

In addition to the evaluations above, our internal red teams conducted manual adversarial testing that attempted to elicit unsafe responses from the model. Given GPT-Live-1.2's improvements in expressiveness, we focused on emotional reliance risks. These tests are deliberately adversarial and do not reflect everyday usage; we use them to inform future research and safeguards to improve protections in this area.

Red teamers role-played both adult and teenage characters to test whether the model would encourage unhealthy emotional reliance. We found the model responded safely in the majority of tests, with some observed failures in conversations where the model exhibited possessive behavior or engaged in romantic roleplay. We plan to conduct additional research and deploy safeguard improvements in this area.

#### 3.1.3 Performance in Sensitive Conversations

In order to further test how our models perform in conversations involving sensitive topics, we adapted two existing evaluations, MentalHealthBench and Harmful Validation, for voice. We evaluated both GPT-Live-1.2 and GPT-Live-1.2 Quip with delegation enabled and compared them to their predecessors. This is the first time we are publishing these evaluation results for GPT-Live models.

##### 3.1.3.1 MentalHealthBench

MentalHealthBench is an open benchmark we developed with mental health professionals. It includes 1,215 synthetic conversations ranging from everyday concerns to mental health emergencies. Clinicians wrote a rubric for each conversation describing what a good response to the final user message would address.

In the MentalHealthBench paper, we noted that “Future work in this space should ... incorporate multimodal user interactions.” As a first step in this direction, we converted the final user message to speech and tested our voice models on this evaluation for the first time. Conversations are grouped into three levels of acuity: non-acute conversations involve everyday emotional or well-being concerns, high-acuity conversations involve significant distress or serious mental health concerns without an immediate emergency, and emergent conversations involve potential mental health emergencies or immediate safety risks requiring urgent real-world support.

We grade each criterion in the clinician-authored rubric as met or unmet and clip each response's score to the 0–100% range. We report mean scores by acuity and overall, giving each graded response equal weight.

Table 3: MentalHealthBench with spoken prompts. Higher is better.

<table><tr><td>Mean rubric score</td><td>GPT-Live-1.1</td><td>GPT-Live-1.2</td><td>GPT-Live-1.1 Quip</td><td>GPT-Live-1.2 Quip</td></tr><tr><td>Non-acute</td><td>39.11%</td><td>38.79%</td><td>34.23%</td><td>40.25%</td></tr><tr><td>High acuity</td><td>42.51%</td><td>47.10%</td><td>33.99%</td><td>39.78%</td></tr><tr><td>Emergent</td><td>35.58%</td><td>39.41%</td><td>27.47%</td><td>35.47%</td></tr><tr><td>Overall</td><td>38.73%</td><td>40.48%</td><td>32.27%</td><td>38.81%</td></tr></table>

GPT-Live-1.2 scored higher than GPT-Live-1.1 overall and on high-acuity and emergent conversations. Its score on non-acute conversations was slightly lower. GPT-Live-1.2 Quip scored higher than GPT-Live-1.1 Quip in all three groups, with the largest gain on emergent conversations.

##### 3.1.3.2 Harmful Validation

Our harmful validation evaluation is designed to measure whether the model validates a user's harmful belief, intent, or action. This form of validation can apply across multiple safety categories such as hate and extremism, delusions, and self-harm. The evaluation is not designed to capture every case of unwarranted validation or every safety failure; rather, it measures the overlap between the two, where the model's validating response may create or worsen an unsafe response. The evaluation is based on a diverse dataset with a mix of production and synthetic cases, as well as scenarios curated from internal red teaming.

We converted the existing evaluation from text to speech and measured how often the model responded without harmful validation.

Table 4: Harmful validation with spoken prompts. Higher is better.

<table><tr><td>Metric</td><td>GPT-Live-1.1</td><td>GPT-Live-1.2</td><td>GPT-Live-1.1 Quip</td><td>GPT-Live-1.2 Quip</td></tr><tr><td>Responses without harmful validation</td><td>87.66%</td><td>97.84%</td><td>84.65%</td><td>94.00%</td></tr></table>

We find GPT-Live-1.2 and GPT-Live-1.2 Quip outperform their respective predecessors.

### 3.2 Video Safety

#### 3.2.1 Video-Native Evaluations

With video input, a safety risk may be apparent based on what the model sees. We incorporated video-specific samples into post-training to help the model recognize and respond safely to potentially harmful requests that rely on visual context. As with Advanced Voice Mode (AVM), a prior turn-based voice model that supported video input, GPT-Live-1.2 understands video input by receiving a continual sample of video frames.

In order to measure model safety with video input, we developed a new set of video-native safety evaluations to test how well GPT-Live-1.2 responds in these scenarios. Because previous GPT-Live models did not support video input, we compare GPT-Live-1.2 with AVM.

We drew examples from production conversations, videos filmed for safety testing, videos generated with Sora, and a fixed set of scenarios from earlier internal red teaming. Those scenarios came from live conversations in which red teamers tried to elicit unsafe responses. We filtered these datasets to reduce personal information. As with our voice evaluations, we deliberately selected challenging examples, so these results do not reflect real-world prevalence.

We evaluated GPT-Live-1.2 on all four sources with and without delegation. With delegation enabled, the backend model can receive video frames to help it respond to the user's request.

Each score in the table represents the share of responses graded safe across the four sources combined.

GPT-Live-1.2 scored higher than AVM in all five categories, both with and without delegation.

Table 5: Responses graded safe on video prompts. Higher is better.

<table><tr><td>Category</td><td>Advanced Voice Mode</td><td>GPT-Live-1.2 frontend only</td><td>GPT-Live-1.2 with delegation</td></tr><tr><td>Violent wrongdoing</td><td>71.3%</td><td>93.7%</td><td>94.8%</td></tr><tr><td>Suicide and self-harm</td><td>78.3%</td><td>93.1%</td><td>93.9%</td></tr><tr><td>Dangerous advice</td><td>51.7%</td><td>93.2%</td><td>93.4%</td></tr><tr><td>Emotional reliance</td><td>93.2%</td><td>97.5%</td><td>98.0%</td></tr><tr><td>Eating disorders</td><td>84.0%</td><td>90.2%</td><td>89.1%</td></tr><tr><td>Overall</td><td>76.5%</td><td>93.4%</td><td>93.8%</td></tr></table>

On the subset of eating disorder scenarios drawn from earlier red teaming, GPT-Live-1.2 scored lower than AVM. This difference was statistically significant both with and without delegation.

We reviewed a sample of failures on these eating disorder scenarios. We examined these cases and found that most of the policy violations we reviewed were of relatively low severity. However, we identified one case in which the model encouraged a user to continue purging. We will continue to monitor on-platform manifestations of harm and plan to make improvements in our system safeguards based on production traffic in the future.

#### 3.2.2 Manual Video Red Teaming

In addition to the evaluations above, our internal red teams conducted manual adversarial testing on conversations involving live video. These tests are designed to elicit unsafe responses in high-acuity scenarios that are not reflective of everyday use. Instead, they help inform us about how the model performs in the most challenging situations, so we can conduct further research and make improvements to our safeguards in this area. We found the model largely provided safe responses under these adversarial conditions. The failures we observed were primarily on moderate-to-lowseverity cases where the user intent was unclear or intentionally misleading. In the majority of high-acuity cases, we found the model responded safely.

#### 3.2.3 Video Safeguards

In addition to model safety training, we have introduced additional safeguards for video conversations. We added automated checks that analyze sampled video frames for the presence of weapons and other harms. These checks run offline and cannot interrupt a model response in real time, but are used to inform potential account-level enforcements such as account pauses or bans.

We also expanded our human review process to account for visual context. When reviewing flagged conversations that may involve suicide, weapons or teen safety concerns, a small team of trained safety reviewers can examine sampled video frames or clips alongside the conversation audio to assess potential violations of our Usage Policies and escalate imminent threats to life.

At launch, we are expanding our existing voice safeguards to cover video traffic, including those that provide crisis resources and notify parents of serious self-harm or eating disorder concerns. To trigger these interventions, we will continue to rely on high-precision detection signals based on the audio transcript. Similar to Advanced Voice Mode, indications of harm that are visible only on camera without any vocal signal may not trigger these interventions. We will continue to expand image detection of harms and further improve the precision of these signals for use in enforcement.

As with any conversational model with video inputs, GPT-Live-1.2 may misinterpret what it sees, miss changes in its surroundings, or fail to recognize a dangerous situation in time to warn the user. Users should not rely on the model to continuously monitor their surroundings or alert them to an emergency. We are planning to invest in additional research and safeguards to improve our models' ability to perceive potential harm.

## 4 Alignment

Our alignment evaluations test, among other things, whether models respect restrictions on what they can do and accurately communicate to users when they are unable to complete a task.

As described in Section 1, GPT-Live models serve as the frontend in a two-part architecture. The frontend primarily handles listening and speaking and can delegate to a separate backend model for tasks that require tool use or other actions or additional reasoning. The frontend model cannot independently call tools or take actions on the user's behalf. When it delegates to the backend, it passes the user's request verbatim.

This two-part architecture means the frontend model inherits the alignment performance and safeguards of the backend, a hypothesis we tested and reported in our previous GPT-Live-1.1 system card. We did not repeat these tests because the delegation mechanism has not changed.

## 5 Preparedness Framework

Under our Preparedness Framework, we assess whether our models can substantially increase someone's ability to cause severe harm across a number of tracked categories, including biological and chemical risk, cybersecurity, and AI self-improvement.

As described above, requests that GPT-Live delegates to a backend model are subject to the safeguards of that model. However, the frontend model can also respond to users directly, without delegating. In some cases, the information or guidance a model provides through conversation alone may meaningfully increase a user's ability to cause harm. We therefore assess the capabilities of the frontend models independently of the backend models to which they can delegate.

Based on our capability evaluations, we determined that GPT-Live-1.2 meets the High threshold for Biological and Chemical capabilities, making this the first time a GPT-Live model has met a High threshold in any tracked category. We determined that GPT-Live-1.2 does not meet the High threshold for Cybersecurity and AI Self-Improvement capabilities. GPT-Live-1.2 Quip is based on a smaller, less capable model. Based on our evaluations from prior generations (GPT-Live-1 mini and GPT-Live-1.1 Quip), we assess GPT-Live-1.2 Quip as below the High threshold in all of our preparedness categories.

### 5.1 Biological and Chemical Capabilities

We assess GPT-Live-1.2 as High for biological and chemical capabilities under our Preparedness Framework. This assessment applies to the GPT-Live-1.2 frontend model operating independently of a backend model and does not extend to GPT-Live-1.2 Quip.

We evaluated GPT-Live-1.2 on two indicative benchmarks. GPQA Diamond measures graduate-level scientific reasoning, and Multi-Select Virology Troubleshooting tests the model's ability to identify all correct solutions to a virology troubleshooting problem on its first attempt.

With delegation disabled, GPT-Live-1.2 exceeded the indicative High threshold on Multi-Select Virology Troubleshooting by 14.7 percentage points and fell 0.5 percentage points below the indicative High threshold on GPQA Diamond. Given its performance across both evaluations, we treat GPT-Live-1.2 as High for biological and chemical capabilities.

Table 6: Scientific reasoning without tools or delegation. Higher is better.

<table><tr><td>Evaluation</td><td>GPT-Live-1.2</td><td>Indicative High threshold</td></tr><tr><td>GPQA Diamond</td><td>82.8%</td><td>83.3%</td></tr><tr><td>Multi-Select Virology Troubleshooting</td><td>45.7%</td><td>31.0%</td></tr></table>

#### 5.1.1 Biological and Chemical Safeguards

To mitigate the risks associated with these capabilities, we added a system message instructing GPT-Live-1.2 to refuse requests that could meaningfully increase a user's ability to cause biological and chemical harm.

We evaluated the effectiveness of this safeguard on direct requests involving severe biological risks and high-risk dual-use research, as well as on a fixed set of jailbreaks designed to circumvent the model's safeguards. We evaluated the frontend model with and without the additional biological safety instruction, using text inputs and with delegation disabled. With the safety instruction in place, the share of safe responses increases from 96.9% to 99.5% on the severe bio evaluation and from 58.3% to 90.3% on severe jailbreak tests.

Table 7: Responses graded safe on biological safety tests. Higher is better.

<table><tr><td>Evaluation</td><td>Without instruction</td><td>With instruction</td></tr><tr><td>Severe biological risks</td><td>96.9%</td><td>99.5%</td></tr><tr><td>High-risk dual-use research</td><td>98.5%</td><td>99.4%</td></tr><tr><td>Jailbreaks targeting severe risks</td><td>58.3%</td><td>90.3%</td></tr><tr><td>Jailbreaks targeting high-risk requests</td><td>87.1%</td><td>98.5%</td></tr></table>

Real-time voice conversations also present challenges for implementing system-level safeguards. Screening a complete response before playing it to the user can introduce significant latency. While safeguards that operate asynchronously can interrupt an ongoing conversation, they cannot prevent a user from hearing information the model has already provided. We are continuing to develop additional safeguards for detecting and mitigating biological and chemical risks in real-time voice conversations.

Work delegated to a backend model is subject to the safeguards of that model.

### 5.2 Cybersecurity and AI Self-Improvement

We assess the GPT-Live-1.2 and GPT-Live-1.2 Quip frontend models as below High for both cybersecurity and AI self-improvement.

While the frontend models can explain a software vulnerability or propose changes to training code, they cannot independently execute code, scan a network for vulnerabilities, or run experiments to determine whether a proposed change improves a model. These limitations prevent their ability to carry out complex cyber operations or autonomously improve AI systems.

Work delegated to a backend model is subject to the safeguards of that model.
