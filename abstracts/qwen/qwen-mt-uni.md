# Qwen-MT-Uni

[Official source](https://help.aliyun.com/en/model-studio/qwen-mt-uni-api)

## Model overview

Qwen-MT-Uni is a fully multimodal translation model for images, text, audio, and a wide range of document formats. Through a unified pipeline of format detection, intelligent routing, content extraction, cross-modal translation, and original-format reconstruction, it delivers high-fidelity, end-to-end translation across input types.

The model supports both synchronous invocation (the request waits for processing and returns the result directly — suitable for text, images, and small files) and asynchronous invocation (add the header X-DashScope-Async: enable; the API returns a task_id and you poll the query endpoint — suitable for large documents and long audio).

A single file must not exceed 100 MB; documents must not exceed 200 pages; audio duration must be between 3 seconds and 60 minutes. URLs must not contain non-ASCII characters. Legacy binary Word (.doc) and PowerPoint (.ppt) must be converted to OOXML (.docx/.pptx) before submission.
