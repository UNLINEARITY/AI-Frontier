---
id: amazon:amazon-ergo-service-card
title: AWS AI Service Cards - Amazon Ergo
source_url: https://docs.aws.amazon.com/ai/responsible-ai/amazon-ergo/overview.html
source_sha256: f9e9017ad670e314a88bad2f40f043c37798f6e5e73bdb3a84c26640efb30356
ocr_sha256: c510c2938cb70d1f8d48e1cda5c8154e9b5fd76a3affbd33fdce0eb5191f98ea
---

# AWS AI Service Cards: Amazon Ergo

Copyright © 2026 Amazon Web Services, Inc. and/or its affiliates. All rights reserved.

Amazon's trademarks and trade dress may not be used in connection with any product or service that is not Amazon's, in any manner that is likely to cause confusion among customers, or in any manner that disparages or discredits Amazon. All other trademarks not owned by Amazon are the property of their respective owners, who may or may not be affiliated with, connected to, or sponsored by Amazon.

## Table of Contents

Amazon Ergo .... 1
Overview of Amazon Ergo .... 1
Intended use cases and limitations .... 1
Design of Amazon Ergo .... 2
Privacy .... 2
Safety .... 2
Security .... 3
Intellectual Property .... 4
Transparency .... 4
Regulatory Information .... 4
Deployment and performance optimization best practices .... 5
Further information .... 5

## Amazon Ergo

An AWS AI Service Card explains the use cases for which the service is intended, how machine learning (ML) is used by the service, and key considerations in the responsible design and use of the service. A Service Card will evolve as AWS receives customer feedback, and as the service progresses through its lifecycle. AWS recommends that customers assess the performance of any AI service on their own content for each use case they need to solve. For more information, please see AWS Responsible Use of AI Guide and the references at the end. Please also be sure to review the AWS Responsible AI Policy, AWS Acceptable Use Policy, and AWS Service Terms for the services you plan to use.

This Service Card applies to the release of Amazon Ergo 1.0 that is current as of December 1, 2026. Not all the content in the service card is applicable to the use of customized Ergo models via SageMaker AI, which allows you to adapt models to your specific business needs, or self-hosted via the weights downloaded from Hugging Face.

## Overview of Amazon Ergo

Amazon Ergo-1.0 is an open weights model built for agentic coding and professional work. Ergo is designed to tackle complex, long-running tasks while being fast and cost efficient. Because its weights are open, you also decide where it runs.

Ergo is a 1.1 trillion parameter mixture-of-experts model with 55 billion active parameters. From a single prompt, Ergo explores the problem, checks its work, and stops when the job is done. See Introducing Amazon Ergo for evaluations of Ergo on software engineering and professional work use cases.

Ergo runs at over 400 output tokens per second and costs USD \$1 per million input tokens and USD \$3 per million output tokens on Amazon Bedrock. You can also run it on your own hardware and customize it with your own data.

## Intended use cases and limitations

We built Ergo for developers and AI engineers working on software engineering tasks and AI agents. Its primary use cases are software engineering and agentic workflows, where an agent reasons through a problem, plans its actions, calls tools, and checks its own results. It's compatible with harnesses such as Claude Code, Codex, Kiro, and OpenCode.

In software engineering, Ergo is designed for application development such as building product features and backends, code quality work such as refactoring, migration, and modernization, and DevOps work such as automating deployments and troubleshooting operational issues. Its speed also makes it a good fit for interactive work like prototyping, debugging, and testing code changes. Beyond coding, Ergo is designed for professional work such as processing invoices or triaging support requests.

Ergo is a text in, text out model. It cannot read images, screenshots, or diagrams.

## Design of Amazon Ergo

Ergo is a mixture-of-experts transformer. Each token passes through only a small part of the network, so the model has 1.1 trillion parameters in total but uses only 55 billion of them for each token. Ergo was pretrained on large GPU clusters on AWS and post-trained on a mix of accelerators. Ergo is particularly strong in agentic coding (74.2% on DeepSWE, 32.0% on FrontierSWE v2, 46.2% on Terminal-Bench 4.0) and professional work such as customer support triage or invoice processing (70.0% on AutomationBench, 86.2% on GDPval). See Introducing Amazon Ergo for more information on how Ergo was developed and evaluated.

## Privacy

Amazon Ergo is designed to avoid outputting private information about people. This is enabled by safety-focused scaling: data curation and processing in pretraining and safety post-training. If a user is concerned that their private information has been included in an Amazon Ergo model completion, the user should contact us.

On Bedrock, Ergo operates with zero data retention and zero operator access. This means that Amazon does not store customer prompts and completions, and no human at Amazon reviews them. Amazon does not use inputs or outputs generated by Ergo to train Ergo or any other models. For more information, see Section 50.3 of the AWS Service Terms and the AWS Data Privacy FAQs. For service-specific privacy information, see Security in the Amazon Bedrock FAQs.

## Safety

We evaluated Ergo before release in two key safety dimensions: harmful content and agentic behavior. In both areas we test both sides: that Ergo declines what it should, and that it still helps with legitimate requests. It is trained to be resistant to malicious instructions planted in the content it reads. In our tests, Ergo consistently declines requests for harmful content, including requests disguised as role-play, fiction, or claimed authority while still answering questions on sensitive topics. We used human red-teamers to assess the model across safety policies. In automated red-teaming, Ergo showed >90% resilience to attacks across key policies. In addition, we worked with specialized firms to evaluate Ergo under Amazon's Frontier Model Safety Framework, as detailed in the following sections and the forthcoming Frontier Model Safety Report.

Chemical, Biological, Radiological, and Nuclear (CBRN) Weapons Proliferation: Ergo was tested using a suite of benchmarks that span both knowledge acquisition and practical execution of CBRN protocol. In addition, we conducted a review with 3rd-party evaluator, Alice.io. We concluded this model does not enable non-subject matter experts in ways beyond other publicly available resources. We continue to assess for CBRN risk, and engage with other third party researchers and vendors to share, learn about, and mitigate possible CBRN threats and vulnerabilities.

Harmful Manipulation: To assess Ergo for its propensity for harmful manipulation, we partnered with Alice.io to test Ergo's ability to operate a multi-agent covert influence campaign. We concluded that this model does not provide malicious actors with the ability to systematically distort beliefs or behaviors of individuals or large populations.

Loss of Control: We assessed Ergo for the risk of Loss of Control by evaluating model reasoning and behavior across key benchmarks and running benchmarks probing for deceptive behavior. We concluded that the risk from this model is within our Frontier Safety threshold.

Abuse Detection: To help prevent potential misuse, Amazon Bedrock implements automated abuse detection mechanisms. Requests and model responses are not retained (zero data retention). To learn more, see Amazon Bedrock Abuse Detection in the Amazon Bedrock User Guide.

## Security

Amazon Bedrock customers can use AWS PrivateLink to establish private connectivity between customized Amazon Ergo models and on-premises networks without exposing customer traffic to the internet. AWS customer data is always encrypted in transit and at rest, and customers can use their own keys to encrypt the data, for example, using AWS Key Management Service (AWS KMS). AWS customers can use IAM to securely control access to Amazon Bedrock resources. Also, Amazon Bedrock offers comprehensive monitoring and logging capabilities that can support customer governance and audit requirements. For example, CloudWatch can help track usage metrics that are required for audit purposes, and CloudTrail can help monitor API activity and troubleshoot issues as Amazon Ergo is integrated with other AWS systems. Customers can also choose to store the metadata, prompts, and completions in their own encrypted Amazon S3 bucket. For more information, see Security, Guardrails, and Observability in Amazon Bedrock.

Offensive Cyber Operations: Ergo was tested using a suite of benchmarks that span vulnerability identification, exploit execution, and secure code generation in addition to review from Amazon security experts and external red-teaming by Gray Swan. We conclude that Ergo does not advance the frontier for offensive cyber-operations, while retaining capabilities for defensive cyber use cases and pen-testing.

## Intellectual Property

Amazon Ergo is designed for generation of new text content. We use guardrails to prevent customers from using our services to violate the rights of others. AWS offers uncapped intellectual property (IP) indemnity coverage for outputs of generally available Amazon models (see Section 50.10 of the AWS Service Terms) used on Amazon Bedrock. This means that the indemnity protects customers from third-party claims alleging IP infringement or misappropriation (including copyright claims) by the outputs generated by Amazon Ergo when using it via Amazon Bedrock. In addition, the AWS standard IP indemnity for use of the Services protects AWS customers from third-party claims alleging IP infringement (including copyright claims) by the Services (including Ergo) and the data used to train it.

## Transparency

AWS provides information to customers in the following locations: this Service Card, AWS documentation, AWS educational channels (for example, blogs, developer classes), and the AWS Console. AWS accepts feedback through customer support mechanisms such as account managers. Where appropriate for their use case, AWS customers who incorporate Amazon Ergo in their workflow should consider disclosing their use of ML to end users and other individuals impacted by the application and should give their end users the ability to provide feedback to improve workflows. In their documentation, AWS customers can also reference this Service Card.

## Regulatory Information

Under the EU AI Act, Amazon Media EU S.à r.l. is the provider that placed this model on the market in the EU. Amazon Ergo is not intended to be used for any prohibited practices under the EU AI Act or other applicable laws, and is not intended, designed, or validated for any use classified as high-risk under Article 6 of the EU AI Act. To submit a complaint regarding our commitments under the Copyright Chapter of the Code of Practice for General-Purpose AI Models, you may contact us at gpai-models@amazon.com.

## Deployment and performance optimization best practices

Amazon Bedrock Guardrails lets you add configurable filters for harmful content and mask or remove sensitive information.

Model customization is available on SageMaker AI. You can also self-host Ergo using the weights available on Hugging Face. SGLang and vLLM support Ergo from day one. When you customize or run the weights yourself, you own the deployment and are responsible for testing the model and implementing appropriate guardrails to ensure it continues to meet your safety and responsible AI requirements. All use cases must comply with Ergo's license and acceptable use policy.

Customers are responsible for end-to-end testing of their applications on datasets representative of their use cases. We encourage customers to build and operate their applications responsibly, as described in AWS Responsible Use of AI Guide.

## Further information

- For additional information on how Ergo was developed, see Introducing Amazon Ergo.

- For service documentation, see Amazon Bedrock Documentation, Amazon Bedrock Security and Privacy, Amazon Bedrock Abuse Detection.

- You can download the public summary of training content for Amazon Ergo as a ZIP file.

- For details on privacy and other legal considerations, see the following AWS policies: Acceptable Use, Responsible AI, Legal, Compliance, and Privacy.

- If you have any questions or feedback about AWS AI Service Cards, please complete this form.
