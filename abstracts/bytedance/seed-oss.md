# Seed-OSS Technical Report

[Official source](https://github.com/ByteDance-Seed/seed-oss)

## Introduction

[2025/08/20]🔥We release Seed-OSS-36B-Base (both with and without synthetic data versions) and Seed-OSS-36B-Instruct.

Seed-OSS is a series of open-source large language models developed by ByteDance's Seed Team, designed for powerful long-context, reasoning, agent and general capabilities, and versatile developer-friendly features. Although trained with only 12T tokens, Seed-OSS achieves excellent performance on several popular open benchmarks.

We release this series of models to the open-source community under the Apache-2.0 license.

Seed-OSS is primarily optimized for international (i18n) use cases.

Users can flexibly specify the model's thinking budget. The figure below shows the performance curves across different tasks as the thinking budget varies.

![thinking_budget](../../figures/bytedance/seed-oss/figure-01.png)
