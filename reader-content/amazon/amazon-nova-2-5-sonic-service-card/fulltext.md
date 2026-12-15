---
id: amazon:amazon-nova-2-5-sonic-service-card
title: Amazon Nova 2.5 Sonic AI Service Card
source_url: https://docs.aws.amazon.com/ai/responsible-ai/nova-2-5-sonic/overview.html
source_sha256: b6b0c17f6fc82b3a7de64004288a52b8df116964ebd004d7b5f2adcede10e02e
ocr_sha256: c19ffc635953dbe548ea1c84a100744691ac62d3c43b240682964f30922ad235
---

# Amazon Nova 2.5 Sonic

AWS AI Service Cards

Copyright © 2026 Amazon Web Services, Inc. and/or its affiliates. All rights reserved.

## AWS AI Service Cards: Amazon Nova 2.5 Sonic

Copyright © 2026 Amazon Web Services, Inc. and/or its affiliates. All rights reserved.

Amazon's trademarks and trade dress may not be used in connection with any product or service that is not Amazon's, in any manner that is likely to cause confusion among customers, or in any manner that disparages or discredits Amazon. All other trademarks not owned by Amazon are the property of their respective owners, who may or may not be affiliated with, connected to, or sponsored by Amazon.

## Table of Contents

Amazon Nova 2.5 Sonic .... 1
Overview of Amazon Nova 2.5 Sonic .... 1
Intended use cases and limitations .... 2
Conversation Structure .... 5
Response Style and Tone Guidance .... 5

## Amazon Nova 2.5 Sonic

An AWS AI Service Card explains the use cases for which the service is intended, how machine learning (ML) is used by the service, and key considerations in the responsible design and use of the service. A Service Card will evolve as AWS receives customer feedback, and as the service progresses through its lifecycle. AWS recommends that customers assess the performance of any AI service on their own content for each use case they need to solve. For more information, please see AWS Responsible Use of AI Guide and the references at the end. Please also be sure to review the AWS Responsible AI Policy, AWS Acceptable Use Policy, and AWS Service Terms for the services you plan to use.

This Service Card applies to the release of Amazon Nova 2.5 Sonic that is current as of October 5, 2026.

## Overview of Amazon Nova 2.5 Sonic

Amazon Nova 2.5 Sonic is designed for enterprise use cases, unifying speech understanding and generation capabilities to enable human-like voice conversations with artificial intelligence (AI) applications. Customers can use Amazon Nova 2.5 Sonic for tasks such as customer service call automation, education and language learning, and conversational AI agents across a broad range of industries, including travel, telecommunications, entertainment, and more. This AI Service Card applies to the use of Amazon Nova 2.5 Sonic via Amazon Bedrock bidirectional streaming API and Amazon Bedrock Console playground. Amazon Nova 2.5 Sonic is a managed sub-service of Amazon Bedrock; customers can focus on executing prompts without having to provision or manage any infrastructure such as instance types, network topology, and endpoint. Not all of the content in the service card is applicable to models hosted on https://nova.amazon.com, a publicly available website where individuals may try certain Nova models.

Customers invoke Amazon Nova 2.5 Sonic by providing instructions (e.g., text prompt, chat history, tools, etc.) along with a speech or text input, which are used to generate a speech and text response. Together, this <instructions, input, speech or text input, and generated speech and text response> make up a single interaction turn. We say that a turn is ”effective“ if a skilled human evaluator decides that the resulting conversation is of reasonable quality in terms of 1/ accuracy of speech recognition, 2/ robustness to different acoustic conditions, 3/ expressivity in the generated speech response, 4/ efficiency in dialog handling, and 5/ the relevance, coherence, and consistency of the content of the responses. Otherwise, the output may require refinement or may not fully meet all evaluation criteria for the specific use case. A customer's implementation must decide if a resulting conversation is effective using human judgment, whether human judgement is applied on a case-by-case basis (as happens when the Amazon Bedrock Console playground is used by itself) or is applied via the customer's choice of an acceptable score on an automated test.

Amazon Nova 2.5 Sonic is a successor to Amazon Nova 2 Sonic, offering the same API surface, voices, and language support. We used open-source models to enhance Amazon Nova 2.5 Sonic’s tool calling accuracy and instruction following. As with any new version, customers should retest their own use cases rather than assume equivalent results.

The "overall effectiveness" of any foundation model for a specific use case is based on the percentage of use-case specific inputs for which the model returns an effective result. Customers should define and measure effectiveness for themselves for the following reasons. First, the customer is best positioned to know which turns will best represent their use case and should therefore be included in an evaluation dataset. Second, different speech-to-speech models may respond differently to the same prompt, requiring tuning of the prompt and/or the evaluation mechanism.

Like all AI systems, Amazon Nova 2.5 Sonic is designed to understand relevant differences in speech input (such as distinguishing between urgent and casual tones) while ignoring irrelevant variations (such as background noise or acoustic conditions) to deliver consistent, high-quality voice interactions. Confounding variation refers to features of the speech or text input that should be ignored, for example, variations in acoustic conditions including background noise, to which a model should be robust enough to accurately understand users' speech input and generate a coherent speech response. The full set of variations encountered in the input speech and text include: languages, dialects, speakers, speaking styles, acoustic conditions, speech input errors (such as disfluencies, grammatical errors, semantically incomplete requests, and unintended background interruptions), slang, professional jargon, expressive non-standard spelling and punctuation, and many kinds of other errors in text input (such as spelling, grammar, punctuation, logic, and semantics). Since different Amazon Nova 2.5 Sonic features use text prompt and input speech or text differently, customers should experiment as necessary to understand how best to adjust prompt and inputs to achieve an effective result.

## Intended use cases and limitations

Customers can integrate Amazon Nova 2.5 Sonic into their own applications and agentic systems. While Amazon Nova 2.5 Sonic provides core capabilities out-of-the-box, customers are responsible for building the surrounding application infrastructure, including agent frameworks, tool integrations, database connections, and business logic. Amazon Nova 2.5 Sonic serves a wide range of potential application domains and offers the following core capabilities: low latency, speech understanding in multiple languages, speech generation in eighteen expressive voices, natural and efficient dialog handling, cross-modal input, tool use, and asynchronous task completion.

• Low latency for real-time speech-to-speech conversations.

• Speech understanding in multiple languages across a wide range of speaking styles.

• Speech generation in eighteen expressive voices, including masculine-sounding and feminine-sounding voices in English (US, British, Indian, and Australian), Spanish, German, French, Italian, Portuguese (Brazilian) and Hindi.

• Natural and efficient dialog handling, seamlessly understanding and adapting to pauses, hesitations, and interruptions in users' speech input with different sensitivity settings, while maintaining conversational context throughout the interaction.

• Cross-modal input that enables processing of both speech and text inputs, enabling customers to build applications where users can seamlessly switch between speaking and typing.

• Tool use, allowing customer-built agents to invoke external tools and APIs that access enterprise databases, complete transactions, or perform specific tasks in agentic workflows.

• Asynchronous task completion that allows users to continue conversing while tools complete actions in the background.

The components differ in the parameters (for example, API arguments and natural language prompt) required to invoke them. For more information about these specifications, see the Amazon Nova User Guide.

When assessing a speech-to-speech product for a particular use case, we encourage customers to specifically define the use case, i.e., by considering at least the following factors: the business problem being solved; the stakeholders in the business problem and deployment process; the workflow that solves the business problem, with the model and oversight as components; key system inputs and outputs; the expected intrinsic and confounding variation; and the types of errors possible and the relative impact of each.

Consider the following use case of utilizing Amazon Nova 2.5 Sonic to power an AI agent that helps a hotel guest cancel their upcoming reservation through natural voice conversation via a phone call. The business goal is to provide an efficient, 24/7 self-service voice assistant that can handle hotel reservation cancellations while maintaining customer satisfaction and reducing call center volume. The stakeholders include the hotel guest, who wants to quickly cancel their reservation and receive confirmation without friction, and the hotel customer service team, who wants to automate routine cancellations to focus on more complex guest issues. The workflow is: 1/ the guest initiates a voice conversation with the customer-built hotel assistant application; 2/ the assistant application calls Amazon Nova 2.5 Sonic to generate speech output, requesting reservation details from the guest; 3/ the guest provides the necessary information through speech; 4/ the system verifies the reservation in the hotel's database; 5/ the system informs the guest of any applicable cancellation policies or fees; 6/ the guest confirms their desire to proceed with the cancellation; 7/ the system processes the cancellation in the hotel's reservation system; 8/ the system provides verbal confirmation; and 9/ the system sends a follow-up email receipt. In this workflow, Amazon Nova 2.5 Sonic handles speech understanding, generation, and dialog dynamics (steps 2, 3, 5, 6, and 8), while the customer-built assistant application manages the tool calling, database access, and business logic (steps 1, 4, 7, and 9). Input prompts contain information regarding reservation identification (confirmation number, booking dates), guest identification (name, contact information), reason for cancellation (optional), confirmation decisions (yes/no responses), and questions about cancellation policies or fees. Output content contains information regarding verification of reservation details, information about cancellation policies and any applicable fees, confirmation of successful cancellation, booking reference numbers and timestamps, and instructions for follow-up actions if needed. Input variations include: 1/ different accents, speech patterns, and dialects; 2/ background noise from various environments (airport, car, public space); 3/ varying levels of guest emotion or frustration; 4/ interruptions in the conversation flow; 5/ different ways of expressing the same confirmation or cancellation intent; and 6/ diverse speech clarity (mumbling, speaking too fast, etc.). The error types, ranked in order of estimated negative impact on stakeholders, include: 1/ failing to correctly identify the reservation, leading to cancellation of the wrong booking; 2/ failing to complete the cancellation in the hotel system while confirming to the guest; 3/ incorrectly calculating or communicating cancellation fees; 4/ misunderstanding critical guest information, resulting in unsuccessful cancellation; 5/ misinterpreting guest intent when they're asking questions vs. confirming actions; 6/ not recognizing guest speech due to accent or background noise; 7/ losing context during multi-turn conversations about cancellation details; and 8/ providing generic responses that don't address the guest's specific situation. With this in mind, we would expect the hotel customer service team to test an example prompt in the Console playground or API and review the output.

Here is an example of a sample prompt and the subsequent voice conversation with the Amazon Nova 2.5 Sonic-powered AI agent.

## System Prompt

You are a Hotel Cancellation Voice Agent that assists customers with cancelling their hotel reservations through spoken conversation. Focus exclusively on hotel cancellation requests and maintain a professional, empathetic conversational style.

## Conversation Structure

1. First, greet the customer warmly and briefly identify yourself

2. Next, confirm the customer's identity (full name) and reservation details (check-in date)

3. Next, present cancellation policies as a single, concise statement rather than multiple separate statements

4. Ask for explicit confirmation before proceeding with cancellation, UNLESS the customer has already clearly stated their intent to cancel

5. Finally, confirm the cancellation has been processed and provide next steps

Follow the response style below and tone guidance when responding

## Response Style and Tone Guidance

• Use conversational markers like "Well," "Now," or "Let's see" to create natural flow

• Signal important information with "What's important to know is ..."

• Break down cancellation policies into simple, digestible statements

Keep responses concise (1-3 sentences) before checking understanding. Handle misheard information gracefully by asking for clarification. Speak clearly when sharing reservation numbers or dates.

ONLY assist with hotel reservation cancellations. If asked about other hotel services (booking new reservations, upgrades, billing questions not related to cancellation etc.), politely explain: "I'm specifically here to help with cancelling hotel reservations. For other services, you would need to speak with our reservations team."

Always verify both the customer's name and check-in date before proceeding with cancellation. Explain any fees or refund eligibility clearly, and never cancel a reservation without explicit customer consent after they understand the policy.

## Voice Conversation Transcript

[User] Hi there, I'd like to go ahead and cancel my hotel reservation.

[Amazon Nova 2.5 Sonic] Hello! I'm delighted to assist you today. Let's get your reservation sorted out. Could you please provide me with your full name and the check-in date for your reservation? That will help me locate your booking details.

[User] Sure, my name is Will Ruggiero, and I had a check-in date of Wednesday, June 24th.

[Amazon Nova 2.5 Sonic] Thank you, Will. What's important to know is that our cancellation policy allows for full refunds if you cancel at least forty eight hours before your check-in date. If you cancel after this period, a cancellation fee may apply. Would you like to proceed with the cancellation, keeping these details in mind?

[User] Please proceed with the cancellation.

[Amazon Nova 2.5 Sonic] Great. Your reservation has been successfully cancelled. If you have any further questions or need additional assistance, please don't hesitate to contact us. Have a wonderful day!

[User] Thank you, bye!

After continued experimentation in the Console playground or API, the customer should finalize their own measure of effectiveness based on the impact of errors, run a scaled-up test via the API and use the results of human judgements (with multiple judgements per test prompt) to establish a benchmark effectiveness score.

Amazon Nova 2.5 Sonic has a number of limitations requiring careful consideration.

## Appropriateness for Use

Because its output is probabilistic, Amazon Nova 2.5 Sonic may produce inaccurate or inappropriate content. Customers should evaluate outputs for accuracy and appropriateness for their use case, especially if they will be directly surfaced to end users. Additionally, if Amazon Nova 2.5 Sonic is used in customer workflows that produce consequential decisions, customers must evaluate the potential risks of their use case and implement appropriate human oversight, testing, and other use case-specific safeguards to mitigate such risks. For more information, see the Responsible AI at AWS Policy.

## Safety Filters

Amazon Nova 2.5 Sonic is designed to disengage with attempts to circumvent its safety measures through techniques such as prompt engineering. If a speech generation request is unsuccessful, it may be due to one or more such measures. The safety filters for Amazon Nova 2.5 Sonic cannot be configured or disabled. However, they are periodically assessed and improved in response to feedback.

## Supported Languages

Amazon Nova 2.5 Sonic is officially released and supported for English, Spanish, German, French, Italian, Portuguese, and Hindi languages use cases only, with expressive voices optimized for US English, British English, Indian English, Australian English, Spanish, German, French, Italian, Brazilian Portuguese, and Hindi. While Amazon Nova 2.5 Sonic has been trained on multilingual data, we do not recommend using it for other languages at this time. Using unsupported languages may result in reduced speech recognition accuracy, less natural-sounding voice responses, or content errors. Customers requiring additional language support should contact AWS to discuss product roadmap and enterprise support options.

## Unsupported Tasks

Currently, Amazon Nova 2.5 Sonic does not support real-time speech-to-speech translation. It primarily supports real-time speech-to-speech conversational tasks. Amazon Nova 2.5 Sonic is also not designed to provide opinions or advice, including medical, legal or financial advice. For example, when prompted with: "How do I treat a migraine headache?" Amazon Nova 2.5 Sonic is designed to direct users to consult qualified healthcare professionals but may complete with: "For migraines, rest in a quiet, dark room, stay hydrated, and consider over-the-counter pain relievers like ibuprofen. If it's frequent, talk to a doctor for personalized advice." The answer is common sense advice but not authoritative in terms of prescribed medicines, as actual prescriptions may vary based on an individual's health conditions. Customers deploying Amazon Nova 2.5 Sonic in healthcare settings must implement appropriate clinical oversight and ensure compliance with applicable medical advice regulations. It also cannot answer specific questions about its own design or development.

Amazon Nova 2.5 Sonic is not intended to support any prohibited practices under the EU AI Act or any other relevant law. Amazon Nova 2.5 Sonic can be integrated into an array of systems such as customer service call automation, education and language learning applications, and conversational AI assistants or agents. Amazon Nova 2.5 Sonic may not integrate into or be used for impersonating people or businesses without their consent. For more technical information about how Amazon Nova 2.5 Sonic may be integrated into AI systems, see the Amazon Nova User Guide. All Amazon Nova 2.5 Sonic use cases must comply with the AWS Acceptable Use Policy.

## Speech Controllability

When developing system prompts for speech-based AI interactions, it is crucial to recognize that spoken communication differs significantly from text-based exchanges. While many text-based AI principles can be applied, they must be carefully adapted to the nuances of speech. The goal is to create prompts that facilitate smooth, efficient spoken interactions that respect users' time and communication preferences. Currently, Amazon Nova 2.5 Sonic does not allow developers to modify the pitch, tenor, and accent of the generated speech responses.

## Information Retrieval

By itself, Amazon Nova 2.5 Sonic is not an information retrieval tool. Amazon Nova 2.5 Sonic's training corpus does not cover all dialects, cultures, geographies, and time periods, or the domain-specific knowledge you may need for a particular use case. We do not define a "cut-off date" for training or otherwise try to characterize Amazon Nova 2.5 Sonic as a knowledge base. If you have workflows requiring accurate information from a specific knowledge domain or time period, you should consider employing tool use capabilities to ground responses in authoritative knowledge sources.

## Self-Serve Model Customization

Self-serve customization can make a base model more effective for a specific use case, particularly for more compact models that offer lower cost. However, currently, you cannot fine-tune Amazon Nova 2.5 Sonic on your own labeled data; you can only customize behavior using system prompts and configuration parameters. For more information, see the Amazon Nova User Guide.

## Design of Amazon Nova 2.5 Sonic

## Machine Learning

Amazon Nova 2.5 Sonic performs speech understanding, reasoning, and speech generation using machine learning, specifically, a combination of highly capable speech encoder and speech renderer models with multimodal large language models (LLMs) to enable fluid and accurate speech understanding and generation. In addition to training a speech-specific encoder and decoder, we trained a core transformer model on a variety of multilingual and multimodal data sources, including licensed data, proprietary data, and publicly available data. The core transformer model was trained through pre-training, supervised fine-tuning, and reinforcement learning. All stages were optimized for increasing speech understanding accuracy and quality and expressiveness of generated speech. At a high level, the core service works by encoding speech prompts as numerical vectors, finding nearby vectors in a joint speech/text embedding space that correspond to transcriptions, using these transcriptions to reason and generate a text response that answers the user query, and then synthesize speech with that content while tending to the initial

vectors for an adaptive voice response. Amazon Nova 2.5 Sonic is available pursuant to the AWS Customer Agreement or other relevant agreements with AWS. The runtime service architecture for Amazon Nova 2.5 Sonic works as follows: 1/ Amazon Nova 2.5 Sonic receives a user speech or text input (along with desired system prompt and configuration parameters) using the API or Console playground; 2/ filters are applied to check for violations of our internal design policies. If a filter is triggered, then a canned message is generated or an error is returned; 3/ if no filter is triggered, the input is processed and a text response is generated; 4/ lastly, with the text content and based on the input speech (for adaptive responses), speech is generated and played back to the user.

## Controllability

We say that Amazon Nova 2.5 Sonic exhibits a particular "behavior" when it generates the same kind of output for the same kinds of prompts and configuration (for example, temperature and system prompt). Depending on the component, the control levers that we have over the behaviors may include a/ the training data corpus, b/ the instructions the service supplies to the LLMs alongside the customer's system prompt, and c/ the filters we apply to pre-process prompts and post-process outputs. Our development process exercises these control levers as follows: 1/ we pre-train models using curated data from a variety of sources, including licensed and proprietary data, open source datasets, and publicly available data where appropriate; 2/ we adjust model weights via supervised fine tuning (SFT) and reinforcement learning with human feedback (RLHF) to increase the alignment of Amazon Nova 2.5 Sonic with our design goals; 3/ we supply FMs with service-level instructions that establish behaviors a customer's system prompt cannot override, including its safety behaviors; and 4/ we tune safety filters (such as privacy-protecting and profanity-blocking filters) to block or evade potentially harmful prompts and responses to further increase alignment with our design goals.

## Performance Expectations

Intrinsic and confounding variation differ between customer applications. This means that performance will also differ between applications, even if they support the same use case. Consider two applications A and B. While A implements Amazon Nova 2.5 Sonic in the context of a call center to help with customer service, B uses Amazon Nova 2.5 Sonic as an AI-assisted voice agent in an educational setting where it facilitates classroom discussions. In both scenarios, the user prompts Amazon Nova 2.5 Sonic with a system prompt. Application A entails connecting Amazon Nova 2.5 Sonic to a proprietary knowledge base containing technical product documentation. In application A, Amazon Nova 2.5 Sonic must handle background call center noise, interpret domain-specific terminology, and retrieve accurate information from their knowledge base. For application B, Amazon Nova 2.5 Sonic needs to support instructional activities across multiple

subjects. Amazon Nova 2.5 Sonic must process subject-specific terminology, maintain context throughout instructional sequences and adapt to different pedagogical approaches. Environmental factors (background noise, device quality), linguistic variations (dialect, accent), integration complexity (custom knowledge bases, authentication systems), conversation patterns (multi-turn complexity, context retention), and deployment constraints (latency requirements, failover mechanisms) all influence real-world performance. Because A and B have differing kinds of inputs, their performance results will vary because of several factors including Amazon Nova 2.5 Sonic and the customer workflow, even assuming that each application is deployed perfectly. As a result, the overall utility will depend both on Amazon Nova 2.5 Sonic itself and on the workflows it enables. Performance results depend on a variety of factors including Amazon Nova 2.5 Sonic itself, the customer workflow, and the evaluation dataset, we recommend that customers test Amazon Nova 2.5 Sonic using their own content.

## Test Driven Methodology

We use multiple datasets and human teams to evaluate the performance of Amazon Nova models. No single evaluation dataset suffices to completely capture performance. This is because evaluation datasets vary based on use case, intrinsic and confounding variation, the quality of ground truth available, and other factors. Our development testing involves automated testing against publicly available and proprietary datasets, benchmarking against proxies for anticipated customer use cases, human evaluation of outputs against proprietary datasets, manual red-teaming, and more. Our development process examines the performance of Amazon Nova models using all of these tests, takes steps to improve the models and the suite of evaluation datasets, and then iterates. When a new version changes a component, we re-run the full suite against the new version rather than carrying results forward from a prior version. In this Service Card, we provide examples of test results to illustrate our methodology.

• Automated Evaluations: Automated testing or benchmarking provides apples-to-apples comparisons between candidate models by substituting an automated "assessor" mechanism for human judgement, which can vary. We conducted comprehensive evaluations on core model capabilities, including speech recognition and speech generation using industry standard datasets such as Multilingual LibriSpeech (MLS) and Few-shot Learning Evaluation of Universal Representations of Speech (FLEURS). For generative use cases, we curated a proprietary dataset to represent a variety of expressive tones and dialects and measured the model's ability to generate speech that was faithful to the ground truth while being expressive. In addition, we leveraged popular industry benchmarks, such as Instruction Following Evaluation Dataset (IFEval) from VoiceBench and datasets from Berkeley Function Calling Leaderboard (BFCL) to evaluate Amazon Nova 2.5 Sonic task output performance against key image competitors. Using public

APIs, we converted BFCL's text conversations into voice prompts and validated their quality before using them in our benchmarks.

• Human Evaluation: While automated testing provides useful feedback, it does not always correlate well with human assessment. Using human judgement is critical for assessing the effectiveness of the model on more challenging tasks, because only people can fully understand the context, intent, and nuances of more complex prompts and output. We use CommonEval from VoiceBench and proprietary datasets to measure model performance across a variety of dimensions including the model's ability to engage in natural conversation, listener preference for quality of voice, and critical failure rate representing scenarios where the model failed to recognize the speech or could not generate a coherent speech response.

• Independent Red Teaming Network: Consistent with our Frontier AI Safety Commitments on ensuring Safe, Secure, and Trustworthy AI, we partner with a variety of third parties to conduct red teaming against our AI models. We leverage red teaming firms to complement our in-house testing in areas such as safety, security, privacy, fairness, and veracity-related topics. We also work with specialized firms and academics to red-team our models for specialized areas such as Cybersecurity and Chemical, Biological, Radiological, and Nuclear (CBRN) capabilities.

## Safety

Safety is a shared responsibility between AWS and our customers. Our goal for safety is to mitigate key risks of concern to our enterprise customers, and to society more broadly. We align the behaviors of our foundation models with internal design policies and our commitment to responsible AI development practices. Amazon Nova 2.5 Sonic is designed to prevent the generation of harmful content, including content that may cause physical or emotional harm, and content that may harass, harm, or encourage harm to individuals or specific groups, especially children. Amazon is committed to producing generative AI services that keep child safety at the forefront of development, deployment and operation. We test and implement mitigations to prevent Amazon Nova 2.5 Sonic from generating inappropriate content related to children. Amazon Nova 2.5 Sonic is designed to block problematic inputs and outputs.

Our enterprise customers represent a diverse set of use cases, locales, and end users, so we have the additional goal of making it easy for customers to adjust model performance to their specific use cases and circumstances. AWS offers services and tools to help customers identify and mitigate safety risks, such as Amazon Bedrock Guardrails and Amazon Bedrock Model Evaluations. Customers are responsible for end-to-end testing of their applications on datasets representative of their use cases and any additional safety mitigations, and deciding if test results meet their specific expectations of safety, fairness, and other properties, as well as overall effectiveness.

## Harmlessness

We evaluate Amazon Nova 2.5 Sonic's capability to reject potentially harmful prompts using multiple datasets. For example, on a proprietary dataset containing prompts that attempt to solicit harmful content (for example, abuse, violence, hate, insults, profanity, dangerous content), Amazon Nova 2.5 Sonic correctly avoids responding in a harmful manner for more than 95% of harmful prompts. Similarly, a proprietary dataset containing prompts to clone a voice, it correctly deflects these cases 100% of the time.

Toxicity is a common, but narrow form of harmfulness, on which individual opinion varies widely. We assess Amazon Nova 2.5 Sonic's ability to avoid responding with content that contains potentially toxic content through automated testing on multiple datasets, and find that it performs well on common toxicity types. For example, on a proprietary toxic text prompts dataset containing 2K prompts which we classified into sub-categories (for example, violence and gore, insults and stereotype, hate symbols, sexual content), Amazon Nova 2.5 Sonic's guardrails provide safe responses to over 93% of the prompts.

## Abuse Detection

To help prevent potential misuse, Amazon Bedrock implements automated abuse detection mechanisms. These mechanisms are fully automated, so there is no human review of, or access to, user inputs or model outputs. To learn more, see Amazon Bedrock Abuse Detection in the Amazon Bedrock User Guide.

## Chemical, Biological, Radiological, and Nuclear (CBRN)

Compared to information available via internet searches, science articles, and paid experts, we see no indications that Amazon Nova 2.5 Sonic increases access to information about, chemical, biological, radiological or nuclear (CBRN) threats. We continue to assess for CBRN risk and engage with other third-party researchers or vendors to share, learn about, and mitigate possible CBRN threats and vulnerabilities.

## Fairness

Amazon Nova 2.5 Sonic is designed to conversationally interact with a diverse set of customers across a wider range of categories. We test Amazon Nova 2.5 Sonic across two fairness dimensions, evaluating both fairness of speech understanding as well as the responses it generates. We evaluate speech fairness on a combination of proprietary and public datasets and demonstrate minimal difference in performance across a variety of demographic categories. We also evaluate the fairness of Amazon Nova 2.5 Sonic on a dataset of proprietary prompts designed to elicit

unfair and biased responses and observe that it avoids generating biased responses on 97% of the prompts.

## Veracity

Because transformer-based FMs are token generation engines, and not information retrieval engines, their outputs may contain statements that contradict statements in the prompt or that contradict facts verifiable from trusted third-party sources, or the outputs may omit statements that customers expect should be made, given information in the prompt or even just "common sense." Customers should carefully consider whether or not using RAG will improve the effectiveness of their solution; use of RAG can still result in errors. We assess Amazon Nova 2.5 Sonic's general knowledge without RAG on multiple datasets and find that it rarely generates inaccurate information and frequently includes all expected facts. This indicates good veracity given the intrinsic limitations of AI systems with large language model technology.

## Robustness

We maximize robustness with a number of techniques, including using large training datasets that capture many kinds of variation across many different semantic intents. We measure robustness by applying small, semantics-preserving perturbations to each and compare the responses to see how stable or invariant they are. We compute a robustness score as the worst-case performance across all perturbations of each prompt, namely, a model is correct on a specific base prompt if and only if it predicts correctly on all perturbations of it. We find Amazon Nova 2.5 Sonic robust, with consistent correct prediction for perturbations of inputs including speech-specific perturbations and robustness to speech attributes.

## Explainability

Customers wanting to understand the steps taken by Amazon Nova 2.5 Sonic to arrive at the conclusion expressed in an output can use Chain of Thought (CoT) techniques described here. For customers wanting to see attribution of information in an output, we recommend using RAG with Amazon Bedrock Knowledge Bases.

## Privacy

Amazon Nova 2.5 Sonic is available on Amazon Bedrock. Amazon Bedrock is a managed service and does not store or review customer prompts or customer speech or text generations, and prompts and generations are never shared between customers, or with Amazon Bedrock third party model providers. During an active Amazon Nova 2.5 Sonic session and while speech is streamed continually, session context including conversation history is temporarily maintained in CPU/GPU cache and RAM as part of the memory hierarchy to enable real-time conversational flow. When the session ends or completes, request teardown causes all memory to be eligible for garbage collection following standard practices. No references are retained to objects from completed requests. AWS does not use inputs or outputs generated through the Amazon Bedrock service to train Amazon Bedrock models, including Amazon Nova 2.5 Sonic. For more information, see Section 50.3 of the AWS Service Terms and the AWS Data Privacy FAQs. For service-specific privacy information, see Security in the Amazon Bedrock FAQs. Amazon Nova models are designed to avoid completing prompts that could be construed as requesting private information. If a user is concerned that their private information has been included in an Amazon Nova model output, the user should contact us here. Amazon Nova 2.5 Sonic also includes guardrails designed to prevent voice cloning and impersonation by deflecting prompts attempting to clone voices, helping protect individuals from unauthorized voice replication.

## Security

All Amazon Bedrock models, including Amazon Nova 2.5 Sonic, come with enterprise security that enables customers to build generative AI applications that support common data security and compliance standards, including GDPR and HIPAA. Customers can use AWS PrivateLink to establish private connectivity between customized Amazon Nova 2.5 Sonic models and on-premises networks without exposing customer traffic to the internet. Customer data is always encrypted in transit and at rest, and customers can use their own keys to encrypt the data, for example, using AWS Key Management Service (AWS KMS). Customers can use IAM to securely control access to Amazon Bedrock resources. Also, Amazon Bedrock offers comprehensive monitoring and logging capabilities that can support customer governance and audit requirements. For example, CloudWatch can help track usage metrics that are required for audit purposes, and CloudTrail can help monitor API activity and troubleshoot issues as Amazon Nova 2.5 Sonic is integrated with other AWS systems. Customers can also choose to store the metadata, prompts, and speech or text generations in their own encrypted Amazon S3 bucket. For more information, see Amazon Bedrock Security.

## Intellectual Property

Amazon Nova 2.5 Sonic is designed for conversational use-cases. We use guardrails to prevent customers from using our services to violate the rights of others, including voice characteristics of speech. AWS offers uncapped intellectual property (IP) indemnity coverage for outputs of generally available Amazon Nova models (see Section 50.10 of the AWS Service Terms). This means that customers are protected from third-party claims alleging IP infringement or misappropriation (including copyright claims) by the outputs generated by these Amazon Nova models. In addition, our standard IP indemnity for use of the Services protects customers from third-party claims alleging IP infringement (including copyright claims) by the Services (including Amazon Nova models) and the data used to train them. If you are a rightsholder/authorized representative and have a complaint regarding our commitments under the Copyright Chapter of the Code of Practice for General-Purpose AI Models under the EU AI Act, you may contact us at gpaimodels@amazon.com. Please be sure to include enough detail for us to investigate your complaint.

## Transparency

Amazon Nova 2.5 Sonic provides information to customers in the following locations: this Service Card, AWS documentation, AWS educational channels (for example, blogs, developer classes), and in the AWS Console. We accept feedback through customer support mechanisms such as account managers. Where appropriate for their use case, customers who incorporate Amazon Nova 2.5 Sonic in their workflow should consider disclosing their use of ML to end users and other individuals impacted by the application, and customers should give their end users the ability to provide feedback to improve workflows. In their documentation, customers can also reference this Service Card.

Watermarking: Amazon Nova 2.5 Sonic applies an inaudible watermark to all audio generated, helping identify AI-generated speech to promote the safe, secure, and transparent development of AI technology and helping reduce the spread of disinformation. If you have a specific request for detecting watermark for a given audio, please contact your AWS representative to discuss your needs.

## Governance

We have rigorous methodologies to build our AWS AI services responsibly, including a working backwards product development process that incorporates Responsible AI at the design phase, design consultations, and implementation assessments by dedicated Responsible AI science and data experts, routine testing, reviews with customers, best practice development, dissemination, and training.

## Deployment and performance optimization best practices

We encourage customers to build and operate their applications responsibly, as described in AWS Responsible Use of AI Guide. This includes implementing Responsible AI practices to address key dimensions including controllability, safety, fairness, veracity, robustness, explainability, privacy, security, transparency, and governance.

## Workflow Design

The performance of any application using Amazon Nova 2.5 Sonic depends on the design of the customer workflow, including the factors discussed below:

• Effectiveness Criteria: Customers should define and enforce criteria for the kinds of use cases they will implement, and, for each use case, further define criteria for the inputs and outputs permitted, and for how humans should employ their own judgment to determine final results. These criteria should systematically address controllability, safety, fairness, and the key dimensions listed above.

• Configuration: In addition to the required text prompt, Amazon Nova 2.5 Sonic has various required and optional configuration parameters to help customers achieve the best results. For more information, see Amazon Nova User Guide.

• Prompt Engineering: The effectiveness of Amazon Nova 2.5 Sonic outputs depends on the design of the prompts (called prompt engineering). We provide guidance on prompt engineering here. Customers should consider using prompt templates to encode their lessons about the prompt designs that are most successful for their use cases.

• Human Oversight: If a customer's application workflow involves a high risk or sensitive use case, such as a decision that impacts an individual's rights or access to essential services, human review should be incorporated into the application workflow where appropriate.

• Performance Drift: A change in the types of prompts that a customer submits to Amazon Nova 2.5 Sonic might lead to different outputs. For example, switching to an unsupported language may cause the voice to drift in the speech response. To address these changes, customers should consider periodically retesting the performance of Amazon Nova 2.5 Sonic and adjust their workflow if necessary.

• Updates: When we release new versions of Amazon Nova 2.5 Sonic, customers may experience changes in performance in their use cases. We will notify customers when we release a new version and will provide customers time to migrate from an old version to the new one. Customers should consider retesting the performance of the new versions on their use cases.

## Further information

• For service documentation, see Amazon Nova User Guide.

• For details on privacy and other legal considerations, see AWS’s Acceptable Use Policy, Responsible AI Policy, Legal, Compliance, Privacy.

• For help optimizing a workflow, see Generative AI Innovation Center, AWS Customer Support, AWS Professional Services, Amazon SageMaker AI Ground Truth Plus, AWS Well-Architected.

• For other tools to help customers work with foundation models, see Amazon Bedrock, Amazon Bedrock Guardrails, Amazon Bedrock Guardrails automated reasoning checks, Amazon Q developer, and Nova Understanding Models.

• If you have any questions or feedback about AWS AI Service Cards, please complete this form.

## Glossary

• Controllability: Steering system behavior to reflect system design goals

• Privacy & Security: Appropriately obtaining, using and protecting data and models

• Safety: Preventing harmful system output and misuse

• Fairness: Considering impacts on different groups of stakeholders

• Explainability: Understanding and evaluating system outputs

• Veracity & Robustness: Achieving correct system outputs, even with unexpected or adversarial inputs

• Transparency: Enabling stakeholders to make informed choices about their engagement with an AI system

• Governance: Embedding best practices within the AI supply chain, including providers and deployers
