# MedGemma 1.5

[Official source](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card)

## MedGemma 2

Note: This card describes MedGemma 2, available as a 4B multimodal instruction-tuned variant (E4B) and a 26B Mixture-of-Experts instruction-tuned variant (A4B). For information on earlier variants, refer to the MedGemma 1.5 model card and the MedGemma 1 model card.

MedGemma 2 is an update to the MedGemma collection built on the Gemma 4 architecture, with no modifications to the Gemma 4 base architecture. Driven by developer and clinical research feedback, MedGemma 2 moves MedGemma from passive multimodal question answering to reasoning-capable models built for real-world clinical workflows across both server-scale and resource-constrained edge deployments. MedGemma 2 is released as two instruction-tuned checkpoints: MedGemma 2 4B (E4B): A compact multimodal model (effective 4B parameters) designed for edge, mobile, and local developer deployments, supporting a context window of up to 128K tokens. MedGemma 2 26B MoE (A4B): A 26B Mixture-of-Experts model (approximately 4B active parameters per token) designed for hospital on-premises servers and private cloud deployments, supporting a context window of up to 256K tokens.

The MedGemma 2 models are built on Gemma 4 and use the same decoder-only transformer architecture as Gemma 4, with no base architectural modifications. The 4B variant follows the Gemma 4 E4B dense design; the 26B variant follows the Gemma 4 26B Mixture-of-Experts (A4B) design. To learn more about the architecture, consult the Gemma 4 model card. The LLM component of MedGemma 2 is post-trained, starting from Gemma 4. Post-training uses a diverse set of de-identified and licensed medical data, including medical text, medical question-answer pairs, FHIR-based EHR data, 2D and 3D radiology images, histopathology images, ophthalmology images, dermatology images, medical documents, and (for the 4B model) medical audio.

Unlike MedGemma 1 and 1.5 which used a MedSigLIP-derived vision encoder, MedGemma 2 uses the native Gemma 4 vision encoders, without additional medical pre-training of the vision encoder.

We don't modify the architecture of Gemma 4. Local to global attention ratio is 5-to-1. Position is encoded with p-RoPE with p = 0.25 on global attention layers and with RoPE on local attention layers. The RoPE frequencies are set to 1M and 10k on global and local attention layers, respectively.

MedGemma 2 was evaluated across a range of different multimodal classification, agentic tool use, grounding, long-context EHR, and text-based tasks. MedGemma 2 has been evaluated on a range of clinically relevant benchmarks to illustrate its baseline performance. These evaluations are based on both open benchmark datasets and internally curated datasets. Developers are expected to fine-tune MedGemma for improved performance on their use case. Consult the Intended use section for more details.

MedGemma 2 adds or improves support for: Native tool calling and clinical reasoning: Purposeful chain-of-thought reasoning and native tool calling, including generating structured HL7 FHIR API queries, SQL queries, and Python code for external execution for clinical calculations. These features enable multi-application workflows that can help developers assemble a unified patient view across fragmented clinical systems. Developers remain solely responsible for hosting, sandboxing, and validating all code execution and database queries within

Clinical grounding: Provide answers with grounded references to supplied contextual material, such as clinical guidelines and biomedical literature (retrieval-augmented generation).

Native medical audio understanding and dictation transcription (4B only): Transcribes developer-provided medical audio directly within the 4B model through a fine-tuned Gemma 4 audio encoder. This can help simplify workflows that would otherwise need a separate speech-to-text step. The model processes supplied audio only; it does not include live audio recording, streaming microphone capture, or ambient listening. Developers integrating audio features must ensure independent compliance with patient notice, recording consent, and applicable privacy laws.

Long-context EHR and document understanding: Longitudinal Electronic Health Record (EHR) comprehension validated across 128K-token context windows and medical document understanding.

In addition to these new capabilities, MedGemma 2 delivers improved accuracy on medical text and multimodal reasoning compared to MedGemma 1.5. MedGemma 1.5 remains available for developers focused on certain medical image classification.

MedGemma 2 was then post-trained on a diverse set of medical data. This data includes medical text, medical question-answer pairs, electronic health record (EHR) and FHIR-based data, medical documents, radiology images (chest X-ray, CT, MRI, ultrasound, and mammography), histopathology images, dermatology images, ophthalmology images, electrocardiograms (ECGs), endoscopy and surgical video, genomics data, and agentic tool-use trajectories. Medical audio data was used to train only the 4B model. Evaluations of model performance on CT, MRI, whole-slide histopathology, genomics, electrocardiogram, endoscopy and surgical video, ultrasound, and mammography inputs are not included in this card.

MedGemma 2 was developed by Google and underwent safety evaluations aligned with those used for Gemma 4.

Beyond the general safety evaluations, MedGemma 2 was assessed by clinicians for clinical safety. These pre-release clinical safety assessments were conducted on text-based prompts solely to evaluate baseline risk prior to release.
