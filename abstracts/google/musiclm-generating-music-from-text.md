# MusicLM: Generating Music From Text

[Official source](https://arxiv.org/abs/2301.11325)

## Abstract

We introduce MusicLM, a model for generating high-ﬁdelity music from text descriptions such as “a calming violin melody backed by a distorted guitar riff”. MusicLM casts the process of conditional music generation as a hierarchical sequence-to-sequence modeling task, and it generates music at 24 kHz that remains consistent over several minutes. Our experiments show that MusicLM outperforms previous systems both in audio quality and adherence to the text descriptions. Moreover, we demonstrate that MusicLM can be conditioned on both text and a melody in that it can transform whistled and hummed melodies according to the style described in a text caption. To support future research, we publicly release MusicCaps, a dataset composed of 5.5k music-text pairs, with rich text descriptions provided by human experts. google-research.github.io/seanet/musiclm/examples

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/1d/1de9e0ab0f26256c5c82be2b02f80a5a5adffc1f12d133f286dbf6fda889f413.png)

Figure 1. Independent pretraining of the models providing the au-

p. 4

![Figure 8](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/f2/f223fd3f03e10f9c68f7d9d0dce5dc01ecfa44cf113987b2b1dd26c146c600b6.png)

Figure 8. Win percentage from the human listener study. Each row indicates the % of times listeners found the music to better match

p. 15
