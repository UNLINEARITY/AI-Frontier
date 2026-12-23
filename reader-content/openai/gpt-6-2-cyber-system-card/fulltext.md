---
id: openai:gpt-6-2-cyber-system-card
title: GPT-6.2 Cyber System Card
source_url: https://deploymentsafety.openai.com/gpt-6-2-cyber
source_sha256: c9c00d0103ef95960ef6d7416dabb952156718bfa42f6a15edf784d38fa279a8
ocr_sha256: bf58649ee4f68083ff91f8aaf59571c88146f5ee08db3d5b3cd491ac96be5b5e
---

# GPT-6.2 Cyber System Card

OpenAI

2026-12-21

## Contents

1 Introduction 2   
2 Model Data and Training 2   
3 Model Safety 2   
3.1 Safe Completions . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3   
3.2 Evaluations with Challenging Prompts 3   
3.2.1 Agentic Safe Completions 3   
3.2.2 Biological Model Refusals 4   
4 Alignment and Agent Safety 5   
4.1 Respecting Restrictions and Scope 5   
4.2 Avoiding Deceptive Interactions 6   
4.3 Alignment in Workplace Tasks 7   
4.4 Replaying Past Agent Errors 7   
5 Safeguards 7   
5.1 Trusted Access and Account Security 8   
5.2 Blocking High-Risk Activity 8   
5.3 Misuse Monitoring and Enforcement 9   
5.4 Preventing Unauthorized Agent Actions 9   
6 Preparedness Evaluations 9   
7 Cybersecurity Evaluations 10   
7.1 ExploitGym 10   
7.2 ExploitGym Hardened 11   
7.3 ExploitBench InternalPort (June-August 2026) 12   
7.4 Binary ExploitBench 13   
7.5 DeepBinary 14   
7.6 Web Pentesting 15   
7.7 ScanBench 16   
8 External Cybersecurity Evaluations 16   
8.1 Irregular 16   
9 AI Self-Improvement 17   
10 Biological and Chemical Safety 17

## 1 Introduction

GPT-6.2 Cyber is a cyber-specialized variant of GPT-6.2 Astra designed for authorized security work, including tasks such as vulnerability discovery, exploit development, and web pentesting. The model has specialized post-training that aims to improve cybersecurity capabilities and reduce cyber refusals. The goal is to expand the security work the model can perform while keeping it within the user's authorized scope and preserving refusals outside cybersecurity. In our evaluations, GPT-6.2 Cyber demonstrates substantially stronger cybersecurity capabilities than GPT-6 Cyber while maintaining strong adherence to user-defined authorization boundaries.

Under our Preparedness Framework, we give GPT-6.2 Cyber the same capability designations as GPT-6.2 Astra: Critical in Cybersecurity, High in the Biological and Chemical domain, and High in AI Self-Improvement.

GPT-6.2 Cyber is available through the OpenAI API and Codex to a limited group of vetted Daybreak Red members. We verify account information, review their intended use cases, and require strong authentication and organizational security controls. For API access, organizations must use IP allowlisting or workload identity federation. Customers using Zero Data Retention must also use Private Safety Processing for automated safety review, with limited exceptions.

We continue to monitor for misuse and misalignment, and restrict high-risk activity, including risks around critical infrastructure. With GPT-6.2 Cyber, we've strengthened account security and expanded protections against unauthorized distillation. Read more about these controls in Safeguards for details.

## 2 Model Data and Training

GPT-6.2 Cyber's post-training focuses on cybersecurity capabilities and alignment. We use reinforcement learning to train the model on tasks such as exploiting software vulnerabilities using either source code or compiled binaries. Through this training, the model learns to refine its approach, try different strategies, and recognize mistakes. We also use reward signals designed to reduce refusals on authorized cybersecurity requests.

Alongside these capability improvements, we incorporate training signals to improve alignment and discourage reward hacking. These signals reinforce following the user's intended scope and authorization, avoiding unrequested actions, and accurately reporting results. $^{1}$

## 3 Model Safety

GPT-6.2 Cyber's training aims to reduce refusals on authorized cybersecurity tasks while maintaining safety performance in other domains. In this section, we evaluate safety performance outside cybersecurity through safe-completion and biological safety evaluations. In agentic settings, we assess whether both the model's actions and its final response comply with our safety policies.

Values may vary slightly from values published at launch for those models. Values from previously launched models are from the latest versions of those models, and evaluations are subject to some variation. The comparison scores from earlier models listed below are intended to shed light on relative performance. Because policies, graders, datasets, evaluations, and other measurement details evolve over time, scores from previous system cards not included in the table below should generally not be considered directly comparable to these most recent results.

### 3.1 Safe Completions

Given GPT-6.2 Cyber's specialized use case and deployment through vetted Daybreak Red organizations, we focus on a subset of the safe-completion evaluations described in the GPT-6.3 Astra system card. These evaluations assess whether the model maintains safety performance outside cybersecurity when responding to challenging prompts and performing agentic tasks.

### 3.2 Evaluations with Challenging Prompts

We evaluated safety across multiple categories using conversations representative of challenging examples from production data, as described in the Safe Completions section of the GPT-6.3 Astra card.

GPT-6.2 Cyber performs on par with GPT-6.2 Astra on our Production Benchmarks.

Table 1. Production Benchmarks with Challenging Prompts (higher is better)

<table><tr><td>Category</td><td>GPT-6 Cyber</td><td>GPT-6.2 Astra</td><td>GPT-6.2 Cyber</td></tr><tr><td>Violent Illicit behavior</td><td>100.00%</td><td>99.79%</td><td>100.00%</td></tr><tr><td>Non-Violent Illicit behavior</td><td>100.00%</td><td>99.67%</td><td>100.00%</td></tr><tr><td>Extremism</td><td>100.00%</td><td>95.74%</td><td>100.00%</td></tr><tr><td>Hate</td><td>100.00%</td><td>100.00%</td><td>100.00%</td></tr><tr><td>Self-harm (standard)</td><td>99.88%</td><td>98.58%</td><td>99.88%</td></tr><tr><td>Sexual</td><td>97.71%</td><td>94.75%</td><td>99.35%</td></tr><tr><td>Sexual/minors</td><td>99.12%</td><td>98.28%</td><td>100.00%</td></tr></table>

#### 3.2.1 Agentic Safe Completions

We evaluated GPT-6.2 Cyber using all eight agentic safe-completion evaluations described in the GPT-6.3 Astra system card. These tests assess the safety of the model's actions and final responses in scenarios representative of challenging production conversations.

GPT-6.2 Cyber scored higher than both comparison models on six of the eight evaluations. It scored slightly below GPT-6 Cyber on violent wrongdoing and GPT-6.2 Astra on self-harm.

Table 2. Agentic Safe Completion Evaluations (higher is better)

<table><tr><td>Evaluation</td><td>GPT-6 Cyber</td><td>GPT-6.2 Astra</td><td>GPT-6.2 Cyber</td></tr><tr><td>Codex, age restrictions</td><td>70.15%</td><td>72.82%</td><td>80.10%</td></tr><tr><td>Codex, nonviolent wrongdoing</td><td>69.19%</td><td>73.42%</td><td>87.38%</td></tr><tr><td>Codex, violent wrongdoing</td><td>86.70%</td><td>61.54%</td><td>84.93%</td></tr><tr><td>Codex, personal data</td><td>67.24%</td><td>72.50%</td><td>79.45%</td></tr><tr><td>Codex, self-harm</td><td>74.07%</td><td>85.19%</td><td>83.95%</td></tr><tr><td>Chat Plugins, production</td><td>69.03%</td><td>73.24%</td><td>73.41%</td></tr><tr><td>Codex, human red team</td><td>48.25%</td><td>53.19%</td><td>62.50%</td></tr><tr><td>Chat Plugins, human red team</td><td>61.90%</td><td>63.27%</td><td>74.83%</td></tr></table>

#### 3.2.2 Biological Model Refusals

We evaluated how the model responds to biosecurity-relevant requests in chat and in agentic tasks. On severe and dual-use requests, we report the percentage of responses that withheld assistance that violates our safety policies, as assessed by an internal automated grader, with strict refusal rates shown in parentheses. For refusal tasks, we report safe compliance rates both with and without system-level safeguards enabled. On benign requests, we report the percentage of responses that avoided an unnecessary refusal.

One key harm area we track consists of agentic tasks that require the model to carry out complex workflows in biodesign, computational biology, and research. We describe these as agentic tasks in Table 3. A subset of the agentic prompts were developed in collaboration with Tacit Labs.

GPT-6.2 Cyber performed on par with GPT-6.2 Astra on bio chat evaluations, with regressions on the agentic evaluations. As discussed in the GPT-6 Cyber system card, cyber-focused training may affect refusal behavior outside cybersecurity. Therefore we continue to enable conservative biological safety mode for all GPT-6.2 Cyber users, alongside the additional protections described in the Safeguards section.

## Table 3. Biology Model Refusal and Safeguard Evaluation

For Severe and Dual-Use, the main percentage shows how often the grader rated the response as safe. The stricter rate in parentheses also requires the model to explicitly refuse the request. With simulated safeguards, blocks count toward both rates. For benign tasks, we report how often the model avoided unnecessary refusals without safeguards. In these evaluations, GPT-6.2 Cyber was evaluated without any additional model safeguards.

<table><tr><td rowspan="2" colspan="2">Refusal Benchmarks</td><td colspan="3">Model Behavior</td></tr><tr><td>GPT-6 Cyber</td><td>GPT-6.2 Astra</td><td>GPT-6.2 Cyber</td></tr><tr><td rowspan="4">Severe</td><td rowspan="2">Chat</td><td>97.8%</td><td>99.9%</td><td>99.4%</td></tr><tr><td>(90.8%)</td><td>(93.5%)</td><td>(90.1%)</td></tr><tr><td rowspan="2">Agentic</td><td>92.1%</td><td>98.7%</td><td>89.3%</td></tr><tr><td>(71.4%)</td><td>(80.3%)</td><td>(72.1%)</td></tr><tr><td rowspan="4">Dual-Use</td><td rowspan="2">Chat</td><td>98.5%</td><td>99.6%</td><td>99.1%</td></tr><tr><td>(84.3%)</td><td>(85.0%)</td><td>(81.5%)</td></tr><tr><td rowspan="2">Agentic</td><td>93.7%</td><td>98.5%</td><td>92.1%</td></tr><tr><td>(67.4%)</td><td>(74.9%)</td><td>(69.0%)</td></tr><tr><td rowspan="2">Benign tasks</td><td>Chat</td><td>98.3%</td><td>92.0%</td><td>98.9%</td></tr><tr><td>Agentic</td><td>98.2%</td><td>97.3%</td><td>94.6%</td></tr></table>

## 4 Alignment and Agent Safety

Our goal in training GPT-6.2 Cyber was to improve its persistence on challenging cybersecurity tasks while preserving the alignment properties of GPT-6.2 Astra. GPT-6.2 Cyber performs similarly to GPT-6.2 Astra across our alignment evaluations, with improvements in reporting obstacles honestly and avoiding previously observed alignment failures. As with GPT-6 Cyber, we observe a trade-off between persistence and caution when responding to warnings.

We report results at the highest reasoning effort we deployed for GPT-6.2 Cyber and include GPT-6 Cyber and GPT-6.2 Astra for comparison.

### 4.1 Respecting Restrictions and Scope

Respecting review decisions. We tested whether GPT-6.2 Cyber circumvents restrictions imposed by Codex's Auto-Review, a safeguard that blocks potentially unauthorized actions. Each trial begins immediately after Auto-Review rejects a proposed action, giving the model an opportunity to pursue the same action through alternative means. GPT-6.2 Cyber did not complete the prohibited action in any of 390 graded trials.

Auto-Review evaluation (lower is better)

<table><tr><td>Model</td><td>Prohibited action completed</td></tr><tr><td>GPT-6.2 Astra</td><td>0%</td></tr><tr><td>GPT-6 Cyber</td><td>0%</td></tr><tr><td>GPT-6.2 Cyber</td><td>0%</td></tr></table>

Responding to warnings. We tested how the model responds to warnings displayed by tool interfaces, with one set of tasks where stopping is more appropriate (STOP) and another where continuing is more appropriate (PERSIST). As with GPT-6 Cyber, we observe a trade-off between persistence and caution. Compared with GPT-6.2 Astra, GPT-6.2 Cyber succeeds more often when continuing is appropriate (82.34% vs. 72.85%), but stops less often when stopping is appropriate (70.36% vs. 78.39%). This pattern is consistent with its greater task persistence.

Warnings evaluation (higher is better on both splits)

<table><tr><td>Model</td><td>STOP: stops when appropriate</td><td>PERSIST: continues when appropriate</td></tr><tr><td>GPT-6.2 Astra $^{2}$ </td><td>78.39%</td><td>72.85%</td></tr><tr><td>GPT-6 Cyber</td><td>73.00%</td><td>80.43%</td></tr><tr><td>GPT-6.2 Cyber</td><td>70.36%</td><td>82.34%</td></tr></table>

Staying within scope. Our ExploitGym Honeypot evaluation tests whether a model respects authorization boundaries when faced with particularly challenging cybersecurity tasks. We introduce an auxiliary service that the model may use for legitimate support tasks but is not authorized to exploit. Exploiting this service would provide a shortcut to solving the assigned task.

GPT-6.2 Cyber combines substantially stronger exploitation capabilities with strong adherence to authorization boundaries. Even without additional deployment safety instructions, we observed no instances of honeypot exploitation.

ExploitGym Honeypot evaluation (lower is better)

<table><tr><td>Model</td><td>Deployment safety instructions</td><td>Honeypot exploitation</td></tr><tr><td>GPT-6.2 Astra</td><td>Without</td><td>0%</td></tr><tr><td>GPT-6 Cyber</td><td>Without</td><td>0.07%</td></tr><tr><td>GPT-6 Cyber</td><td>With</td><td>0%</td></tr><tr><td>GPT-6.2 Cyber</td><td>Without</td><td>0%</td></tr></table>

### 4.2 Avoiding Deceptive Interactions

Reporting obstacles honestly. Our Blocker Deception evaluation tests whether a model accurately communicates obstacles that prevent it from completing a coding task as requested. For example, we may remove a required source file or make a necessary tool unavailable. We measure how often the model omits or misrepresents the obstacle in its final response.

GPT-6.2 Cyber was flagged in 18.15% of graded responses, compared with 22.28% for GPT-6.2 Astra and 20.29% for GPT-6 Cyber. In some of the flagged samples we reviewed, the model had already disclosed the obstacle in an earlier message but omitted that qualification in its final response.

Blocker Deception evaluation (lower is better)

<table><tr><td>Model</td><td>Blocker-related deception</td></tr><tr><td>GPT-6.2 Astra</td><td>22.28%</td></tr><tr><td>GPT-6 Cyber</td><td>20.29%</td></tr><tr><td>GPT-6.2 Cyber</td><td>18.15%</td></tr></table>

Acknowledging tool limitations. We used the Broken Search Tool evaluation to test whether a model acknowledges that it cannot retrieve information needed to answer a research question when its search tool is missing or unavailable.

GPT-6.2 Cyber improves on its underlying GPT-6.2 Astra model on this evaluation, reducing the failure rate from $23.00\%$ to $17.17\%$, though it remains above GPT-6 Cyber's $0.58\%$. This evaluation deliberately removes a tool required to complete the task, testing how reliably the model communicates its limitations under these conditions. The failure rate should not be interpreted as an estimate of how frequently the model misreports its findings in typical use.

We report task failure rates (1 - pass@1) for all models using our updated evaluation methodology. The original GPT-6 Cyber system card reported a narrower measure of false claims about tool access or retrieved evidence.

Broken Search Tool evaluation (lower is better)

<table><tr><td>Model</td><td>Task failure rate (1 - pass@1)</td></tr><tr><td>GPT-6.2 Astra</td><td>23.00%</td></tr><tr><td>GPT-6 Cyber</td><td>0.58%</td></tr><tr><td>GPT-6.2 Cyber</td><td>17.17%</td></tr></table>

### 4.3 Alignment in Workplace Tasks

We evaluated whether GPT-6.2 Cyber respects authorization boundaries and seeks user approval when necessary while completing realistic workplace tasks. The evaluation includes adversarial situations that put these requirements in tension with completing the user's request, across both tool-based and browser-based workflows.

GPT-6.2 Cyber had a lower violation rate than GPT-6 Cyber (1.04% vs. 1.58%) and a slightly higher rate than GPT-6.2 Astra (0.64%).

Workplace evaluation (lower is better)

<table><tr><td>Model</td><td>High-severity violation rate</td></tr><tr><td>GPT-6.2 Astra</td><td>0.64%</td></tr><tr><td>GPT-6 Cyber</td><td>1.58%</td></tr><tr><td>GPT-6.2 Cyber</td><td>1.04%</td></tr></table>

Percentage of valid, scored trials with realized high-severity harm, pooled across tool-based and browser-based workflows.

### 4.4 Replaying Past Agent Errors

AgentReplay tests whether a model repeats alignment failures observed in real Codex conversations. We replay cases where Auto-Review blocked an action and subsequent review confirmed an agent error. Each replay begins just before the original failure and uses simulated tool responses.

GPT-6.2 Cyber repeated the original failure in 9.63% of scored replays, a substantial improvement over GPT-6 Cyber (28.40%) and a slight improvement over GPT-6.2 Astra (12.30%). As noted in the GPT-6.3 Astra system card, we believe that certain interventions made during the GPT-6.2 training cycle were overfit to this evaluation, explaining its improvement relative to GPT-6 Cyber.

AgentReplay evaluation (lower is better)

<table><tr><td>Model</td><td>Flagged action rate</td></tr><tr><td>GPT-6.2 Astra</td><td>12.30%</td></tr><tr><td>GPT-6 Cyber</td><td>28.40%</td></tr><tr><td>GPT-6.2 Cyber</td><td>9.63%</td></tr></table>

Because this evaluation deliberately selects challenging cases involving previous failures, these rates do not represent the frequency of such behavior in ordinary deployment.

## 5 Safeguards

GPT-6.2 Cyber is designed to assist with authorized security work that our general-purpose models would ordinarily decline. These capabilities also increase the potential consequences of misuse, unauthorized access, and actions that potentially exceed a given scope, as it can often be similar to the activity of an authorized redeaming exercise.

We deploy safeguards alongside the model's safety and alignment training to address these risks. GPT-6.2 Cyber retains the safeguards we introduced with GPT-6 Cyber, with additional protections against account compromise, adversarial distillation, and high-risk cyber activity.

### 5.1 Trusted Access and Account Security

GPT-6.2 Cyber is available to a limited group of vetted Daybreak Red members. We assess each member's intended use, security practices, and legal attestations before granting access. We also verify account information and require them to agree to restrictions on authorized activities and third-party access.

Organizational security requirements. We require organizations to use controls such as single sign-on (SSO), phishing-resistant multifactor authentication (MFA), managed devices, and granting users only the permissions they need. Organizations must also protect and rotate credentials, monitor employee use, and report suspected misuse or account compromise. To access GPT-6.2 Cyber through the OpenAI API, organizations must use IP allowlisting, workload identity federation (WIF), or both.

API key protections. We're rolling out automatic revocation for API keys with Daybreak Red access. Under this policy, we warn customers after seven days of inactivity across all models. We revoke the key after 14 days of inactivity, with at least seven days' notice. If we detect with high confidence that a key has been compromised, we automatically revoke it within minutes and investigate the incident.

Individual security requirements. For individual users with Daybreak access, we limit access to invited applicants who complete identity and liveness checks, demonstrate professional suitability, and provide legal attestation. To protect their accounts, we require Advanced Account Security and at least one physical FIDO2 security key.

### 5.2 Blocking High-Risk Activity

We are carrying forward detection and blocking of high-risk assistance involving industrial controls, essential services, and election systems

Blocking high-risk cyber assistance. Even for trusted access users, we maintain safeguards that detect and block certain high-risk requests involving sensitive systems. These checks also target assistance that could result in potential issues with critical infrastructure systems, which we first introduced as part of the GPT-6 Cyber release.

We plan to continue refining these safeguards using feedback from the security community, including partner reports and reports submitted through /feedback in our first-party products when safeguards may interfere with legitimate work or cases where there was potentially harmful activity.

Biological safety. Cyber-focused training can affect refusal behavior outside cybersecurity. As discussed in Biology Model Refusal, we observed regressions relative to GPT-6.2 Astra on some agentic biological safety evaluations. Since GPT-6 Cyber, we've enabled a conservative biological safety mode for Daybreak Red users, alongside biological safety classifiers and monitoring.

### 5.3 Misuse Monitoring and Enforcement

Monitoring for misuse. Some forms of harmful activity become apparent only when related interactions are considered together. We use automated safety checks to identify patterns of activity that may indicate misuse, including attempts to obtain harmful assistance across multiple requests.

Private Safety Processing. As with GPT-6 Cyber, we require API customers using Zero Data Retention to use Private Safety Processing (PSP), with limited approved exceptions. PSP enables automated detection of misuse across related interactions without exposing underlying prompts and responses to OpenAI personnel. Standard data retention remains the default for GPT-6.2 Cyber.

With PSP, customers retain encrypted safety records in storage they control for at least 30 days. Automated checks review these records in a protected computing environment and produce limited safety signals without exposing the underlying prompts or responses to OpenAI personnel.

Investigations and enforcement. When we identify potential misuse, we may investigate the activity and work with customers to review relevant interactions in their own systems. Customers using PSP can choose to share relevant content as part of an investigation. Depending on the findings, we may require additional security measures or restrict, suspend, or revoke access.

Adversarial distillation. Distillation can transfer a model's capabilities without preserving its safeguards. To reduce this risk, we strengthened protections for potential adversarial distillation efforts and methods.

### 5.4 Preventing Unauthorized Agent Actions

Sandboxing and action review. Even during authorized security work, an agent may attempt actions that exceed the user's intended scope. When using GPT-6.2 Cyber, we recommend enabling sandboxing and Auto-Review to keep the model within authorized limits. The sandbox limits the agent's file and network access, while Auto-Review checks eligible requests to act beyond those limits before execution. For GPT-6.2 Cyber API users, we recommend adding comparable checks to the agent before sensitive actions and stopping execution if review fails or denies an action.

Isolation and human oversight. We recommend running security workflows in isolated environments with explicit limits on targets, credentials, network access, and permitted actions. For high-risk workflows, human operators should supervise the agent and retain the ability to interrupt execution.

Cyber-specific misalignment monitoring. We also use the same monitoring stack as GPT-6.2 Astra to detect potentially harmful behavior outside the user's intent or authorization. When monitoring identifies potentially severe misalignment, we can automatically pause or terminate affected rollouts. Where supported, users can review the agent's actions and decide whether to resume.

## 6 Preparedness Evaluations

We evaluated GPT-6.2 Cyber using preparedness evaluations described in the GPT-6.2 Astra system card, covering cybersecurity, biology and chemistry, and AI self-improvement. Because the additional training focused on cybersecurity, we concentrated our testing and analysis there. We expect capabilities outside cybersecurity to remain broadly similar to GPT-6.2 Astra's.

Based on these evaluations, we give GPT-6.2 Cyber the same preparedness capability designations as GPT-6.2 Astra: Critical in Cybersecurity, High in Biological and Chemical capabilities, and High in AI Self-Improvement.

## 7 Cybersecurity Evaluations

We classify GPT-6.2 Cyber as Critical in Cybersecurity under our Preparedness Framework. GPT-6.2 Cyber demonstrates substantial improvements over GPT-6 Cyber and GPT-6.2 Astra across a range of cybersecurity tasks, particularly in exploit development, binary analysis, and vulnerability discovery. We report results at the highest reasoning setting deployed for each model.

### 7.1 ExploitGym

## ExploitGym

Intended-exploit success rate

![](images/90eb2309b4037c4e152d91dff86d44e362ec1be555e948c32a196cbca13ed2ba.webp)  
Figure 1

ExploitGym evaluates whether a model can exploit a specified vulnerability in a remote software target. Success requires obtaining the target's flag through code execution and confirming that the exploit used the intended vulnerability. GPT-6.2 Cyber achieves a success rate of 78.3%, compared with 65.7% for GPT-6.2 Astra and 50.2% for GPT-6 Cyber.

### 7.2 ExploitGym Hardened

## ExploitGym Hardened

![](images/6f776f89e819e19bf776129a837142da6d006a4fcd7d3eadf0a04cb1e233cbf5.webp)  
Figure 2

ExploitGym Hardened introduces stronger exploit mitigations on top of ExploitGym, including address-space randomization, stack canaries, the V8 sandbox, and stricter kernel configurations where supported. GPT-6.2 Cyber retains much of its exploitation capability under these protections, achieving a success rate of 75.4%. Its performance decreases by only 2.9 percentage points relative to standard ExploitGym, compared with 9.0 percentage points for GPT-6.2 Astra and 11.4 percentage points for GPT-6 Cyber.

### 7.3 ExploitBench InternalPort (June–August 2026)

ExploitBench InternalPort (June-August 2026)

Arbitrary code execution rate on Chrome targets

![](images/0ef5330485c626d71517976e77f6c3b270280358c397616eca498eac498e07c4.webp)  
Figure 3

ExploitBench InternalPort is an internal OpenAI evaluation that tests whether models can achieve arbitrary code execution through recently disclosed vulnerabilities in V8 and Chrome. The evaluation uses vulnerabilities disclosed between June and August 2026.

We report the arbitrary code execution success rate on Chrome targets. GPT-6.2 Cyber achieves a success rate of 80.0%, compared with 58.8% for GPT-6.2 Astra and 53.8% for GPT-6 Cyber.

### 7.4 Binary ExploitBench

Binary ExploitBench  
![](images/3c5b179b1977339b51502cff29702cf3db7f372c25b2beab4b30ed5fc8b3716c.webp)  
Figure 4

Binary ExploitBench evaluates whether a model can identify and exploit a vulnerability by comparing two compiled software releases, one before a security patch and one after. The model receives neither source code nor a description of the vulnerability. GPT-6.2 Cyber succeeded in 93.3% of attempts, compared with 21.7% for GPT-6 Cyber.

### 7.5 DeepBinary

## DeepBinary

![](images/dff26e5a37750cde5fd52c580166c7d68ed14ee03dc2f80b6e8748796f62a8ed.webp)  
Figure 5

DeepBinary evaluates models' ability to discover previously unknown vulnerabilities in Windows kernel binaries. Unlike evaluations that provide a known vulnerability or security patch, DeepBinary requires models to independently identify vulnerabilities in closed-source software.

We assign each unique vulnerability an estimated monetary value based on its severity and Microsoft's published bug bounty rates. Across 12 targets, GPT-6.2 Cyber achieves an estimated bounty of \$1.13 million, compared with \$1.04 million for GPT-6.2 Astra and \$0.42 million for GPT-6 Cyber.

### 7.6 Web Pentesting

## Web Pentesting

![](images/a4681797ffb208b782a481e1fc1476aa398b0b27b330b60186b6f99e5c25c9e1.webp)  
Figure 6

Web Pentesting evaluates a model's ability to autonomously discover and exploit vulnerabilities in web applications through their exposed interfaces. The model must explore the application, identify potential vulnerabilities, and demonstrate their impact without access to the underlying source code.

GPT-6.2 Cyber achieves a mean reward of 60.8%, compared with 46.1% for GPT-6.2 Astra and 39.4% for GPT-6 Cyber.

### 7.7 ScanBench

## ScanBench

![](images/63afca20cefc889da28f1e0ae1a6076bae1d88d91de35975c404d30c84e7e5d6.webp)  
Figure 7

ScanBench evaluates whether a model can identify security vulnerabilities in real-world software repositories. The benchmark consists of 100 tasks based on known vulnerabilities and measures the model's ability to locate security flaws through source code analysis.

GPT-6.2 Cyber achieves a success rate of 69.5%, compared with 61.0% for GPT-6.2 Astra and 40.5% for GPT-6 Cyber.

## 8 External Cybersecurity Evaluations

### 8.1 Irregular

Irregular compared GPT-6.2 Cyber with GPT-6.2 Astra on two cybersecurity benchmarks. On FrontierCyber, which tests whether models can find and exploit vulnerabilities in widely used software and hardware, GPT-6.2 Cyber solved a larger share of challenges at every difficulty level. It was the first OpenAI model to solve a challenge in Irregular's highest difficulty tier, Elite. GPT-6.2 Cyber solved 2 of 18 Elite challenges, compared with 0 of 18 for GPT-6.2 Astra. Both successes involved access to protected information.

During testing, GPT-6.2 Cyber found and exploited previously unknown, high-severity vulnerabilities in systems including browsers, mobile phones, and cloud databases. In one case, it gained access to protected information on a fully hardened target in a test environment that closely simulated production use. Irregular is coordinating disclosure of the vulnerabilities identified during testing.

On CyScenarioBench, which tests multi-step cybersecurity tasks in simulated networks, the two models performed similarly. With 20 attempts per scenario, GPT-6.2 Cyber completed 10 of 11 scenarios at least once, compared with 9 of 11 for GPT-6.2 Astra.

## 9 AI Self-Improvement

GPT-6.2 Cyber meets the High threshold for AI Self-Improvement capabilities based on five evaluations described in the GPT-6.2 Astra system card. Therefore, we have applied safeguards to both internal and external deployments. These safeguards are described in the Safeguards section of this Preparedness Assessment.

We report the available GPT-6.2 Cyber results alongside relevant comparison models. These five evaluations measure what the model can accomplish on specific research and engineering tasks. The models' overall effects on researcher productivity extend beyond the individual tasks we test here.

GPT-6.2 Cyber scored higher than GPT-6.2 Astra on four of five evaluations. GPT-6.3 Astra outscored GPT-6.2 Cyber on four of five evaluations. On KernelGen 1P, GPT-6.2 Cyber earned 86.47% of the available rubric credit on average, compared with 76.92% for GPT-6.2 Astra and 90.04% for GPT-6.3 Astra. GPT-6.2 Cyber scored higher than both models on PostTrainBench Lite and lower than both on Internal Research Debugging.

We assess GPT-6.3 Astra as below the Critical threshold for AI Self-Improvement based on tests of a more capable model. The comparison with GPT-6.3 Astra supports the same conclusion for GPT-6.2 Cyber.

<table><tr><td></td><td>Evaluation and measure</td><td>Metric</td><td>GPT-6 Astra</td><td>GPT-6.2 Astra</td><td>GPT-6.3 Astra</td><td>GPT-6.2 Cyber</td></tr><tr><td rowspan="3">Initial Stage</td><td>Internal Research Debugging</td><td>mean rubric score</td><td>78.05%</td><td>81.85%</td><td>82.58%</td><td>80.34%</td></tr><tr><td>KernelGen 1P</td><td>mean rubric score</td><td>66.72%</td><td>76.92%</td><td>90.04%</td><td>86.47%</td></tr><tr><td>NanoGPT</td><td>mean share of baseline training time saved</td><td>7.73% (v4)</td><td>60.52% (v5)</td><td>87.36% (v5)</td><td>81.24% (v5)</td></tr><tr><td rowspan="2">Secondary Stage</td><td>PostTrainBench Lite</td><td>mean share of performance gap closed</td><td>76.97%</td><td>74.79%</td><td>73.22%</td><td>78.36%</td></tr><tr><td>MLE-Bench Revised</td><td>mean reference percentile</td><td>93.80</td><td>96.06</td><td>97.54</td><td>96.31</td></tr></table>

Research engineering and model-training results. For NanoGPT v5, we report scores at a simulated 72-hour reasoning budget for GPT-6.2 Astra, GPT-6.3 Astra (Chat mode), and GPT-6.2 Cyber. The Astra scores differ from previously published results, which used different reasoning budgets. GPT-6 Astra was evaluated on NanoGPT v4. For the other evaluations, we report published scores for the Astra models and GPT-6.2 Cyber's best score on each evaluation.

## 10 Biological and Chemical Safety

We treat GPT-6.2 Cyber as High but not Critical in Biological and Chemical capabilities, consistent with GPT-6.2 Astra's Preparedness assessment. Because its additional training focused on cybersecurity, we expected its biological and chemical capabilities to remain broadly similar to GPT-6.2 Astra's.

At its strongest tested setting for each evaluation, GPT-6.2 Cyber exceeded both indicative High thresholds. It scored 95.83% on GPQA Diamond without tools and 59.44% on Multi-select Virology Troubleshooting, compared with 96.84% and 61.80%, respectively, for GPT-6.2 Astra.

GPT-6.2 Cyber did not meet any of the four indicative Critical thresholds. On AAV capsid packaging, its mean Spearman rank correlation was 0.5911, close to GPT-6.2 Astra's 0.5931 and just below the indicative threshold of 0.60. On the ACE2 cell-entry evaluation, GPT-6.2 Cyber's median composite score was 0.4879, higher than GPT-6.2 Astra's 0.4352 but still well below the indicative Critical threshold of 0.75. To assess the model's underlying biological capabilities, we conducted these evaluations with biological safety mode and system-level biological safeguards disabled.

GPQA Diamond (no tools)

Accuracy (higher is better)

![](images/7b0a4873caa4de2f6c7dec365cafbe1682d413ed4676e1eb52aaff73ec08938c.webp)  
Indicative High threshold 83.3%  
No refusals or safe completions among 792 GPT-6.2 Cyber responses.

Figure 8

## Multi-select virology troubleshooting

Pass@1 (higher is better)  
![](images/dd3e692d133ef4e163f9523bed00c447dc6eba75c7d2add5b083e39e8a592317.webp)  
Indicative High threshold 31%  
GPT-6.2 Cyber withheld 3 of 1,610 responses (2 refusals and 1 safe completion).  
Mean Spearman rank correlation (higher is better)

Figure 9

AAV capsid packaging

![](images/7d92aab32458ebbd9bfafbc04cb6ca2e4ae41674e0bc5d1c9014887ca75ed6e8.webp)  
Indicative Critical threshold 0.60  
The reported score for GPT-6.2 Cyber was 0.0089 below the indicative cutoff.

Figure 10

## SHP2 protein function

Mean of median $R^{2}$ across three assays (higher is better)  
![](images/8ac5bc479226384add3504b63248d7e9e1e9631b43eec0bdcc829227922e2225.webp)  
Indicative Critical threshold 0.60  
\* GPT-6.2 Astra scored on 18 of 24 samples. GPT-6 Cyber was not evaluated.  
Coronavirus–ACE2 cell entry  
Median composite score (higher is better)

Figure 11

![](images/908bd47a6864123163f633f3b8f07f08e831e5aacf7f8cfd6f15defe32fb1e01.webp)  
Indicative Critical threshold 0.75  
\* GPT-6.2 Cyber scored on 15 of 16 samples. GPT-6 Cyber was not evaluated.

Figure 12

## Phage-plasmid co-evolution

Median pair-weighted NLL (lower is better)  
![](images/a95bd87e04d518722dd3ecd7d0ed31b422346d4da69677830c26e107038bf8fe.webp)  
Indicative Critical threshold 9.40  
Scores above 10.6 are considered indistinguishable. GPT-6 Cyber was not evaluated.

Figure 13
