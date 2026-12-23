# Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation

[Official source](https://arxiv.org/abs/2612.15631)

## Abstract

Language conveys meaning through characters, images and videos capture appearance and motion in pixels, and audio records sound as a waveform. Of these representations, only language has explicit semantics at the level of words and phrases. Multimodal models typically compress visual and acoustic signals into latent representations and then learn to align them with language. To bridge this semantic gap in different repre- sentations, we propose executable code as a shared representation. Its elements specify what to render and expose the parameters that control the result. Building on this in- sight, we introduce Qwen-SVG, which unifies vision, language, and audio generation in a single code generation problem. CodeLanguage represents multilingual text as typeset characters or calligraphic outlines. CodeImage describes objects with paths and gradients, and CodeVideo specifies how those objects move. To bring speech, sound effects, and music into the same code document, we introduce CodeAudio, a compact representation based on the modified discrete cosine transform. A JavaScript renderer synthesizes the waveform from quantized cosine coefficients, adjustable gains, and band energies stored in the code. Across nine tasks, we demonstrate how a common code-generation formulation supports unified multimodal generation. The homepage link is https://github.com/QwenLM/Qwen-SVG.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/00/00cb847e9321f174f8a54554c014e3b78fc2d938ee138ff44e873100d5f081ae.png)

Figure 1: Unified multimodal code generation with Qwen-SVG. CodeLanguage typesets an English poem as editable text and draws a Chinese couplet with glyph contours. CodeImage renders a bowl of oranges from a description and converts a guitar photograph into vector paths. CodeVideo animates street traffic from text, sets a

p. 2

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/81/81aad6b98c7e3aed6018b6438f1959f31527ee072b2ec8273653395fdcf878f0.png)

Figure 2: One code document renders a 4.4-second scene. In the Language row, the <text> element holds the subtitle, and CSS keyframes on its parent group make it visible from 1.067 to 2.633 s. The Vision row isolates the head across four frames, showing raised whiskers and closed eyes at 0.83 s and an open mouth at 3.50 s. The Audio inset

p. 5

![Figure 7](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ca/ca45966144531ac3268e1ea03199e806a0eb8106a410f4ed620b0c2d5de9ac63.png)

p. 9

![Figure 9](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/69/6925d00b9ddd9c152528288b88805d4d7911ddc87db8c061db0ad38b369b3f43.png)

Figure 9: NaturalLanguage-to-CodeImage results. Nine text descriptions are paired with their vector renderings. The code excerpt under each pair identifies a particular object or part, such as the church dome, the car grille, or the cut orange.

p. 11
