---
id: qwen:qwen-svg
title: Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation
source_url: https://arxiv.org/abs/2612.15631v1
source_sha256: 0940edfa421622bd9fa4d2544a2e6cc96ab1bec8f1636fb38e3a6ecd0c13cbe7
arxiv_id: 2612.15631
arxiv_version: v1
arxiv_eprint_sha256: 254cfdb41a06591b560e994d8f6a3f748715e751f78daa759c519c00e6ff839e
arxiv_main_tex: qwen_svg_draft.tex
---
# Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation

Qwen-Image Team

**Abstract**

Language conveys meaning through characters, images and videos capture appearance and motion in pixels, and audio records sound as a waveform. Of these representations, only language has explicit semantics at the level of words and phrases. Multimodal models typically compress visual and acoustic signals into latent representations and then learn to align them with language. To bridge this semantic gap in different representations, we propose executable code as a shared representation. Its elements specify what to render and expose the parameters that control the result. Building on this insight, we introduce **Qwen-SVG**, which unifies vision, language, and audio generation in a single code generation problem. CodeLanguage represents multilingual text as typeset characters or calligraphic outlines. CodeImage describes objects with paths and gradients, and CodeVideo specifies how those objects move. To bring speech, sound effects, and music into the same code document, we introduce CodeAudio, a compact representation based on the modified discrete cosine transform. A JavaScript renderer synthesizes the waveform from quantized cosine coefficients, adjustable gains, and band energies stored in the code. Across nine tasks, we demonstrate how a common code-generation formulation supports unified multimodal generation. The homepage link is <https://github.com/QwenLM/Qwen-SVG>.

# 1 Introduction

Vision, language, and audio serve as fundamental dimensions of multimodal artificial intelligence \[1, 6, 58, 72, 62\], capturing distinct facets of human experience. Specifically, vision captures spatial appearance \[63, 5, 71\] and temporal motion \[52, 29, 39\], language encodes semantic concepts, and audio conveys acoustic dynamics \[2, 47\]. Among these three modalities, only language is inherently stored in a naturally explicit semantic format. In contrast, audio is merely a physical characterization of sound wave amplitudes, and vision is a representation of raw pixel grids. This representational discrepancy necessitates that raw audio and visual signals are often compressed and encoded into compact latent spaces \[15, 27, 46, 66\] to extract meaningful features. However, compared to the explicit semantics of language, the encoding of audio and vision merely yields implicit semantics, lacking interpretability. Consequently, multimodal generative models require substantial computational costs to train the alignment across these disparate semantic levels.

![](images/bddd855b3eee461a050560c71b0ff7bcd81a7741247cfdfa74d53a712f9a9bfc.webp)

Figure 1: **Unified multimodal code generation with Qwen-SVG.** **CodeLanguage** typesets an English poem as editable text and draws a Chinese couplet with glyph contours. **CodeImage** renders a bowl of oranges from a description and converts a guitar photograph into vector paths. **CodeVideo** animates street traffic from text, sets a passenger boat in motion from a still image, and recreates a butterfly’s wingbeats from a reference video. **CodeAudio** synthesizes a cartoon character’s speech from a description of the words and their delivery. **CodeVideo and CodeAudio** turn a text prompt into a scene in which a character raises a teacup and asks who added the lemon, and a prompt paired with a reference image into a scene in which a girl lowers a book into a box with a soft thump.

In this paper, we attempt to fundamentally bridge the semantic gap across vision, language, and audio. Rather than devoting extensive efforts to learning representational alignment \[17\], we conceptualize vision, language, and audio under a unified pure code representation that inherently possesses interpretable, explicit semantics. While language is naturally amenable to code representation, extending this paradigm to audio and vision presents significant challenges. For audio, although syllable-based code representations exist, their application domains remain highly restricted, failing to handle the complex real-world scenarios like music, speech, and environmental sounds. For vision, while preliminary representations like Scalable Vector Graphics (SVG) \[53, 12, 14, 45\] have emerged, their primary application scenarios are predominantly confined to simple image icons, rendering them inadequate for depicting complex real-world scenes and dynamic video content.

Building on this insight, we introduce **Qwen-SVG**, a code-centric system for unified multimodal generation across vision, language, and audio. Our core design is a pure code representation applied consistently across all three modalities:

- **Vision:** Images and videos are represented purely in code, supporting both static path rendering and dynamic motion generation \[53, 25, 33\]. Rather than restricting to simple icons, we extend our scope to more complex real-world scenarios and animated rendering. To this end, we employ a richer set of attributes, such as using `<LinearGradient>` to represent lighting, shadow, and materials, and `<animateTransform>` to control translation, rotation, and deformation.

- **Language:** We also represent multilingual text purely in code, supporting both standard font typesetting and artistic calligraphy rendering \[50, 41, 61, 38, 18, 19\]. We learn a diverse range of typefaces, utilizing the `<text>` tag for standard typography and the `<path>` element for precise, artistic calligraphy rendering.

- **Audio:** To address the absence of a unified coded audio representation for speech, sound, and music, we propose CodeAudio, a highly compressed audio representation. Our Code-oriented Discrete Cosine Transform (C-DCT) employs the Modified Discrete Cosine Transform (MDCT) \[43\] to decompose overlapping windows of audio into cosine components. We utilize custom HTML `<audio>` tags, wherein `<cosine>` elements store frame timestamps, frequency indices, quantized coefficients, and adjustable gains. At playback, a renderer written entirely in JavaScript parses these tags, applies the inverse transform, and performs an overlapping-add synthesis to reconstruct the waveform entirely from the codes.

Through the aforementioned designs, we represent vision, language, and audio within a unified code representation. Consequently, generative tasks across these modalities can be directly formulated as unified code generation problems. For clarity, we denote the code representations of language, image, video, and audio as CodeLanguage, CodeImage, CodeVideo, and CodeAudio, respectively. Based on this formulation, we support several distinct generative tasks: NaturalLanguage-to-CodeLanguage, NaturalLanguage-to-CodeImage, NaturalLanguage-PixelImage-to-CodeImage, NaturalLanguage-to-CodeVideo, NaturalLanguage-PixelImage-to-CodeVideo, NaturalLanguage-PixelVideo-to-CodeVideo, NaturalLanguage-to-CodeAudio, NaturalLanguage-to-CodeVideo-CodeAudio, NaturalLanguage-PixelImage-to-CodeVideo-CodeAudio, as shown in Figure 1.

# 2 Related Work

## 2.1 Multilingual Text Rendering

In font-based typesetting, a character string remains editable independently of its appearance. An SVG text element, for example, stores the string and its layout attributes, while a path can specify the glyph outline directly \[53\]. WebSight reconstructs HTML from webpage screenshots \[31\], and Design2Code evaluates how well generated webpages reproduce a reference layout \[51\]. SliDer recovers individual text and image elements from a slide screenshot and assembles them into editable SVG \[21\].

Stroke-based calligraphy models describe how the pen moves as it forms a character. Given examples of a writer’s style, Write Like You generates online Chinese handwriting one stroke at a time \[54\], while HandwritingAgent generates each character as an ordered sequence of vector strokes \[50\]. DeepCalliFont jointly generates a calligraphic glyph image and a writing trajectory that records whether successive strokes are visibly connected \[35\]. OnOff predicts successive pen positions and pen states from text and a style reference, then renders the trajectory with a differentiable brush model \[41\]. Other methods recover trajectories from existing images. Chao et al. predict successive trajectory points from a single brushstroke image \[7\], while Wang et al. infer the stroke order of a handwritten Chinese character and reconstruct a continuous path for each stroke \[61\]. For robotic brush calligraphy, CalliRewrite infers a plausible stroke sequence from a calligraphic glyph and refines the trajectories for execution \[38\], while Gan2CS composes learned stroke motions into characters \[59\]. Guo et al. model the initiation, execution, and completion of each stroke \[18\] and later incorporate brush pressing depth to plan three-dimensional trajectories \[19\].

## 2.2 Audio Generation

Audio synthesis methods give the generator different quantities to predict. Lapped transform coding represents overlapping signal blocks with cosine coefficients \[43\]. MPEG-4 Structured Audio pairs instrument programs with timed score events \[55\], and DDSP exposes parameters such as harmonic amplitudes and the spectrum of filtered noise \[11\]. Neural codecs provide learned representations: EnCodec maps waveforms to discrete acoustic codes that a neural decoder converts back into audio \[15\], and WavTokenizer uses a single codebook to represent audio at 40 or 75 tokens per second \[27\]. For speech synthesis, VALL-E predicts acoustic tokens from text and a short recording of the target speaker \[57\]. NaturalSpeech 3 predicts phoneme durations and separate codes for prosody, content, and acoustic detail, taking timbre from the reference speech \[28\]. F5-TTS learns a velocity field over continuous mel spectrograms conditioned on text and a transcribed speech prompt \[9\]. For audio continuation, AudioLM extends a short speech or piano prompt by predicting discrete tokens \[2\], while CALM generates speech or music one continuous latent frame at a time \[47\]. For environmental sounds, AudioGen predicts acoustic tokens from text \[30\], and TangoFlux uses text and a target duration to guide a flow over continuous audio latents \[26\]. MusicGen conditions acoustic token prediction on text and optionally on a melody \[10\]. For song generation, YuE interleaves predictions of vocal and accompaniment tokens given lyrics \[69\]. Given lyrics and a style prompt, YuE2 can first write an editable score specifying melody and harmony in ABC notation, then predict discrete semantic music tokens and generate continuous acoustic latents through flow matching \[70\].

## 2.3 Image and Video Generation

Diffusion models generate raster images by progressively denoising \[22, 34\]. ADM steers this process toward a target class using classifier gradients \[13\], while GLIDE uses classifier-free guidance to steer sampling with a caption \[40\]. Imagen feeds embeddings from a frozen language model to a cascade of diffusion models \[49\], while DALLE 2 first predicts a CLIP image embedding from the caption and uses it to condition a diffusion decoder \[44\]. Latent diffusion moves denoising into the compressed space of an image autoencoder \[46\]. DiT uses a transformer to denoise patches in that space \[42\], enabling scalability to billions of parameters \[16, 8, 32, 63, 5, 71, 65, 67, 68\].

Video diffusion models extend denoising across time by modeling a sequence of frames jointly \[24, 3, 29, 39\]. Imagen Video alternates spatial and temporal super-resolution to increase resolution and frame rate \[23\]. Make-A-Video learns appearance from image–text pairs and motion from uncaptioned videos \[52\]. Stable Video Diffusion likewise starts with image pretraining, then trains on video before fine-tuning on high-quality clips \[4\]. CogVideoX compresses both space and time with a 3D autoencoder and models the resulting latents with an expert transformer \[66\]. Wan scales video diffusion transformers through joint training on images and videos \[56\].

Joint audiovisual generators model the timing of sounds alongside the appearance and motion of a scene. Sounding Video Generator autoregressively predicts discrete tokens for video frames and audio spectrograms from text \[36\]. MM-Diffusion couples audio and video denoisers to generate aligned pairs from noise \[48\], while Seeing and Hearing uses a shared ImageBind \[17\] embedding space to guide two pretrained generators during sampling \[64\]. AV-DiT adapts a single pretrained image diffusion transformer to both modalities \[60\]. Ovi and LTX-2 coordinate separate audio and video transformers through bidirectional cross-attention \[37, 20\].

Code-centric approaches represent images through editable shapes and drawing commands. DeepSVG models sequences of SVG commands to generate and interpolate vector icons \[12\]. Using differentiable rasterization, diffvg fits vector paths and colors to a target image \[14\], while StarVector generates SVG source directly from an image or a text prompt \[45\]. Vector animation extends this representation over time by specifying how individual shapes move or deform. VectorTalker uses facial landmarks predicted from input speech to deform the paths of a vector portrait \[25\]. VAnim translates motion instructions into sparse updates to a persistent SVG document tree, preserving the identity of each element as its geometry changes \[33\].

## 2.4 Unified Multimodal Generation

Several systems unify modalities through next-token prediction. AnyGPT models text, images, speech, and music as discrete sequences \[1\]. Chameleon generates interleaved text and image tokens \[6\], and Emu3 predicts discrete tokens for text, images, and video \[58\]. Other systems share a language model while varying how they represent and generate the output. Transfusion combines next-token prediction for text with diffusion over continuous image patches in one transformer \[72\]. NExT-GPT generates text directly and emits modality-specific signal tokens whose representations condition separate image, video, and audio diffusion decoders \[62\]. On the contrary, we represent all these signals using pure code, completely eliminating the representation gap between different modalities, which not only naturally aligns with the autoregressive nature of large language models but also gives these representations real semantic meaning.

# 3 Unified Multimodal Code Representation

![](images/3edf1eaef8fc0dd1c472806c7d49e6f9bced724c743ebc20c1bf52bf7a2f812a.webp)

Figure 2: One code document renders a 4.4-second scene. In the Language row, the `&lt;text&gt;` element holds the subtitle, and CSS keyframes on its parent group make it visible from 1.067 to 2.633 s. The Vision row isolates the head across four frames, showing raised whiskers and closed eyes at 0.83 s and an open mouth at 3.50 s. The Audio inset compares the rendered speech waveform (solid) with the sum of the windowed cosine components listed in the code excerpt (dashed blue).

Qwen-SVG uses a unified pure-code representation for vision, language, and audio. Its explicit semantics let us trace each visible or audible element to the codes that produce it and control that element directly. With code as the common representation, we formulate multimodal generation as a unified code generation task. For example, the entire scene in Figure 2 is produced by only one code document, including the static setting and the motion of lifting a teacup (vision), the English subtitles (language), and the cartoon character’s speech (audio):

- **Vision.** In CodeImage, SVG paths define the geometry of a static image, while different attributes like fill and gradients convey color, lighting, and material. CodeVideo adds motion to these elements with `<animateTransform>` or CSS keyframes. In Figure 2, a `<path>` traces the outer contour of the cartoon character’s head. At 0.83 s, a css keyframe shifts the facial features upward by 21 SVG units, lifting the whiskers.

- **Language.** For standard multilingual typesetting, a `<text>` element stores a Unicode string with its font and layout attributes. For artistic calligraphy, `<path>` elements specify the glyph contours directly, so editing a control point changes the shape of the ink. In Figure 2, the `<text>` element anchors the subtitle at $(256,274)$ in the SVG viewport, while CSS keyframes on its parent group make it visible from 1.067 to 2.633 s.

- **Audio.** CodeAudio provides a unified pure-code representation for audio, including speech, sound effects, and music. We encode the waveform in short, overlapping frames. Within `<audio>`, we introduce a custom `<cosine>` element that stores the cosine coefficients for selected frequency bins in one frame. For the remaining bins, `<band>` elements record how the energy in each frequency band changes over time. The renderer uses both descriptions to synthesize the waveform by summing weighted, windowed cosines across overlapping frames. In the `<cosine>` entry shown in Figure 2, `at` locates the frame at 3.296 s, `gainOffsetDb` raises its gain by 12 dB relative to the enclosing group, and `bins` lists runs of signed, quantized coefficients, each beginning at a specified frequency bin. The dashed blue line shows how the cosine components listed in the excerpt approximate the character’s speech.

## 3.1 Vision

#### Images.

An SVG group collects the parts of an object. Paths and primitives define its geometry, while fills, strokes, gradients, and opacity determine how it appears when composited with other objects. Figure 3 pairs a photograph of lilacs and tea with its vector rendering. The `g-bouquet` group uses a `<linearGradient>` that shades the petals from pale to dark purple. In `g-cup`, the tea path references an amber-to-brown gradient that darkens the liquid. In `g-saucer`, an ellipse combines a visible rim with a partially transparent fill. Editing the opacity stops in the glass gradient changes how much of the background shows through the saucer.

![](images/93bf63ff699b20301323fc68de598e0cc15b727c43dbe6daafbb4b1731f3ad51.webp)

Figure 3: CodeImage representation of a lilac-and-tea scene. The reference photograph and its CodeImage rendering are shown alongside the object layers and code for the lilac petal gradients, amber tea, and highlights on the glass saucer.

#### Videos.

CodeVideo animates SVG objects by changing a group’s transform or switching which paths are visible. The left column of Figure 4 shows three frames of a hand-to-cheek gesture at 0.00, 0.40, and 1.60 s. As shown in the center column, a CSS keyframe rotates the entire `head-tilt` group about the marked pivot and holds the $-12^\circ$ tilt from approximately 1.50 to 1.92 s. The right column shows how the hand changes shape. At 0.375 s, a stepped keyframe with `steps(1,end)` reveals the `pose-thought` group. Its arm path places the fingertips at the cheek, producing the pose already visible at 0.40 s.

![](images/b2a1caddcef0d17d306d0a791a180e62b16ff44dcd3f19a32db89dbf00c713a9.webp)

Figure 4: A hand-to-cheek gesture in CodeVideo. The three rendered frames (left) combine a rotation of the head about a fixed pivot (center) with a timed switch between two arm drawings (right).

## 3.2 Language

#### Typography rendering.

For multilingual text, a `<text>` element stores a Unicode string together with its position, font family, size, spacing, and fill. The renderer uses the selected font to shape and place the glyphs. Figure 5(a) shows four lines of a Chinese poem set in `FandolKai`. All four lines start at the same horizontal coordinate and use the same letter spacing. Their vertical positions and fill colors vary by line. Replacing the characters edits the poem, while changing the font or spacing edits its typography.

![](images/5da7e7f66407fb892e7a618a6d1541bea8e0bf259d1a7e25b26e79855f683423.webp)

Figure 5: Two code representations of language. (a) Each line of the poem is stored as a character string with font, position, spacing, and color attributes. (b) Three numbered contours of a calligraphic glyph are paired with their corresponding SVG paths.

#### Calligraphic drawing.

To specify the shape of the ink directly, we can also represent the glyph as filled SVG paths. Figure 5(b) pairs three contours of one calligraphic character with their corresponding code path. In each excerpt, `M` sets the starting point, `Q` traces a quadratic Bézier segment, and `Z` closes the contour. Moving a control point changes the curvature of the corresponding ink boundary.

## 3.3 Audio

#### From CodeImage to CodeAudio.

Inspired by the way CodeImage fits spatial contours with Bézier segments, we designed CodeAudio to approximate overlapping frames of a waveform with weighted sums of windowed cosines. Figure 6 shows how each basis function shapes the effect of an edit. Raising one control point lifts the middle of the curve, while increasing the magnitude of one cosine coefficient amplifies the corresponding oscillation within a single audio frame.

![](images/21fd53c9c557644270aa9aedc4539616b9d9e02d8d068e75df723e1859902a80.webp)

Figure 6: Editing a quadratic Bézier segment and a windowed cosine. Moving the interior control point up by six SVG units raises the midpoint of the curve by three units while both endpoints stay fixed (left). At 3.296 s, changing `27:-3` to `27:-6` at fixed gain quadruples the amplitude of the 429.7 Hz component (right).

To trace a Bézier segment, the CodeImage renderer weights its control points with Bernstein polynomials. CodeAudio models each frame of the waveform as the sum of a main component and a background component. The main component is a weighted sum of windowed cosines at selected frequency bins. Each bin identifies a cosine frequency, and its signed coefficient gives the weight of that cosine in the sum. To represent the background component, CodeAudio records how the background energy in each frequency band changes over time. The decoder uses these values to fill bins whose main coefficient is zero.

A Bézier segment of degree $d$ has $d+1$ control points. As the parameter $u$ runs from 0 to 1, the point $\mathbf C(u)$ traces the segment from start to end. For audio, $m$ indexes the overlapping frames and $n$ indexes samples in the output waveform. The value $\widehat{x}^{\mathrm{main}}_m[n]$ is the contribution of the selected cosines in frame $m$ to output sample $n$. $$\begin{equation}
  \mathbf C(u)=\underbrace{\sum_{i=0}^{d} B_{i,d}(u)\,\mathbf P_i}_{\text{SVG segment}},
  \qquad
  \widehat{x}^{\mathrm{main}}_m[n]=\underbrace{\sum_{k\in\mathcal K_m}\psi_{m,k}[n]\,\widehat{a}_{m,k}}_{\text{CodeAudio main component}} .
\end{equation}$$ On the left, $B_{i,d}(u)=\binom{d}{i}(1-u)^{d-i}u^i$ determines how much control point $\mathbf P_i$ contributes at position $u\in[0,1]$ along the segment. For a quadratic segment, the interior control point has weight $B_{1,2}(u)=2u(1-u)$. This weight vanishes at both ends and reaches $1/2$ at the midpoint. Moving the point up by six units therefore raises the midpoint by three while both endpoints stay fixed.

#### The windowed cosine basis.

On the right of Eq. (1), $\mathcal K_m$ contains the bins with nonzero main coefficients in frame $m$, and $\widehat{a}_{m,k}$ is the decoded weight of bin $k$. Our code-oriented discrete cosine transform (C-DCT) uses the modified discrete cosine transform (MDCT) \[43\] with a window of $2N$ samples and a hop of $N$ samples. After the decoder trims one leading hop, frame $m$ starts at output sample $(m-1)N$. At output sample $n$, its local offset is $r=n-(m-1)N$. For $0\leq r<2N$, the basis function is $$\begin{equation}
  \psi_{m,k}[n]=w[r]\cos\!\left[\frac{\pi}{N}\left(r+\tfrac12+\tfrac N2\right)\left(k+\tfrac12\right)\right],
  \qquad w[r]=\sin\!\left[\frac{\pi}{2N}\left(r+\tfrac12\right)\right].
\end{equation}$$ At sample rate $f_s$, bin $k$ has center frequency $f_k=(k+\tfrac12)f_s/(2N)$. The sine window tapers the oscillation at both ends, and the basis function is zero outside the window. Moving a control point by $\Delta\mathbf P_i$ displaces the curve by $B_{i,d}(u)\,\Delta\mathbf P_i$. Likewise, with the same active bins and gains, changing one decoded weight by $\Delta\widehat a_{m,k}$ changes the waveform by $\psi_{m,k}[n]\,\Delta\widehat a_{m,k}$.

#### Encoding the coefficients.

CodeAudio represents speech, sound effects, and music with a custom `<audio>` element. In the main component, each `<cosine>` row carries an absolute frame address (`at`) on the hop grid. In `bins`, each run starts with a bin index followed by up to 16 signed quantized coefficients for consecutive bins. Figure 7 shows a speech frame. At 16 kHz with $N=512$, the hop is 32 ms and the window spans 64 ms around that address. The three bin–coefficient pairs highlighted in the figure, `21:6`, `44:9`, and `66:6`, describe components near 336, 695, and 1,039 Hz. In the background component, 11 fixed frequency bands store envelope knots as time–dB pairs. The decoder interpolates each envelope in dB and uses a random sequence to fill bins whose main coefficient is zero.

![](images/f82e26aacaa02ae232b0957fe93690d2c224fcb1e283586251ab81e54633cd50.webp)

Figure 7: C-DCT encoding of audio in CodeAudio. The waveform is divided into 64 ms windows spaced 32 ms apart. In the highlighted window, the colors connect three cosine components to their bin indices and signed quantized coefficients.

#### Gain control and playback.

Main component rows are grouped in spans of 16 frames. Each row adds its `gainOffsetDb` to the group base `gainDb` to obtain the gain $g_m$ in decibels. In Figure 7, the frame at 0.960 s inherits $-13$ dB from its group and adds 0 dB. In the q9 profile, the decoder converts a stored integer $q_{m,k}\in\{-9,\ldots,9\}$ to the weight in Eq. (1) by $$\begin{equation}
  \widehat{a}_{m,k}=\operatorname{sgn}(q_{m,k})\,10^{g_m/20}\left(\frac{|q_{m,k}|}{9}\right)^2 .
\end{equation}$$ In Figure 6, changing `27:-3` to `27:-6` quadruples the amplitude of the 429.7 Hz component by Eq. (3). For playback, a fixed JavaScript decoder overlap-adds the windowed contributions of both components, discards the leading hop, and returns the declared number of samples. If peak limiting is enabled and the waveform exceeds the threshold, the decoder scales the entire output down.

# 4 Unified Multimodal Code Generation

Qwen-SVG represents language, vision, and audio as executable code, eliminating the representational gap. Meanwhile, the code is interpretable because its elements have explicit rendering semantics. A text element specifies a subtitle’s wording, a path traces an object’s contour, keyframes control its motion, and a cosine coefficient weights a frequency component within an audio frame. This shared representation lets us formulate different multimodal generation tasks as unified conditional code generation.

## 4.1 NaturalLanguage-to-CodeLanguage

Figure 8 shows the contour-based form of CodeLanguage described in Section 3.2. In the opening couplet, `data-text` identifies the first character, and the `Q` commands in its path trace the curved edges of the ink. The translation $(28.46,228.4)$ in the path’s transform matrix places the glyph at the start of the upper line. In the English word *Thou*, moving a control point in the path labeled `T` changes only the outline of the initial letter.

![](images/8ff0a0b4d403b9de190a97b9d77e40d56b217a2091a7c74aa47450a412e1397a.webp)

Figure 8: **NaturalLanguage-to-CodeLanguage results.** Six prompts specify Chinese calligraphy or English lettering. Each example shows the rendered text and an excerpt of the SVG path for its first character.

## 4.2 NaturalLanguage-to-CodeImage

Qwen-SVG generates CodeImage directly from natural-language descriptions. The nine vector renderings in Figure 9 span indoor scenes, outdoor views of buildings and traffic, and tabletop still lifes. Named SVG groups connect objects and parts mentioned in the prompts to the paths that draw them. In the fruit still life, the prompt calls for one orange to be cut open, and cubic Bézier curves in `g-cut-orange` trace its outline. In the sedan scene, the path in `g-front-grille` uses `Q` to round the upper right corner of the grille and `L181 301` to draw the slanted edge below it.

![](images/7f28a4b1c51f09953f82907402d3f7ecb04eac1f36feddf09ef0154455263028.webp)

Figure 9: **NaturalLanguage-to-CodeImage results.** Nine text descriptions are paired with their vector renderings. The code excerpt under each pair identifies a particular object or part, such as the church dome, the car grille, or the cut orange.

## 4.3 NaturalLanguage-PixelImage-to-CodeImage

Given a reference photograph, Qwen-SVG can generate CodeImage that reconstructs the scene. Figure 10 pairs fifteen pixel-images with their vector renderings, covering subjects such as food, flowers, and everyday objects. The object groups described in Section 3.1 encode the shape and placement of individual parts. In the guitar example, each pair of `M` and `L` commands in `g-strings` draws a separate string along the neck. In the candy example, `<use>` draws a red candy from the shared `#r-bean` outline, and `rotate(-54)` sets its tilt.

![](images/bd4cfa92ad342569671f206445229172fdf2329520cd16830f86a4b0e3a7fb6f.webp)

Figure 10: **NaturalLanguage-PixelImage-to-CodeImage results.** Fifteen reference pixel images are shown beside their CodeImage reconstructions. Each excerpt identifies geometry in the rendering, from the strings of a guitar to one piece of candy.

## 4.4 NaturalLanguage-to-CodeVideo

Given a natural-language description alone, Qwen-SVG generates CodeVideo for both the appearance of a scene and the motion of its parts. The examples in Figure 11 range from moving traffic to changes in a character’s pose or gaze. In the workshop scene, `kf_sign` moves the round wooden sign to the right while rotating it from $0^\circ$ to $122^\circ$, making it roll across the frame. In the bedroom scene, two sets of keyframes control which arm pose is visible. At 45.45% of the animation, `kf_fold` hides the folded arms and `kf_free` reveals the alternate pose.

![](images/56cffaa6cecaccb1a7ab5628f97ab97f3e602090bf1c2e054b8575280ba83c9e.webp)

Figure 11: **NaturalLanguage-to-CodeVideo results.** Each of the six rows pairs a prompt excerpt (left) with four frames rendered from CodeVideo (right). The CSS keyframes beneath each sequence specify how a scene element moves or changes visibility.

## 4.5 NaturalLanguage-PixelImage-to-CodeVideo

Qwen-SVG generates CodeVideo from a still image and a description of the desired motion. The image establishes the scene’s appearance and layout, while the text specifies which elements move and how. The six animations in Figure 12 include falling rain, swaying grass, a swimming fish, a spinning record, and two vehicles in motion. In the waterfront scene, the `kf_ship-travel` keyframes move the boat 560 pixels to the right behind the foreground chain. In the street scene, `kf_dark_drive` increases the car’s horizontal offset from 218 to 535 pixels and its scale from 1 to 2.16, making the car appear to approach the camera as it moves right.

![](images/73a2091bbe82243b0bba39a8a306be45160bfa10927c94b92b167279fb2094c7.webp)

Figure 12: **NaturalLanguage-PixelImage-to-CodeVideo results.** Six motion descriptions are shown with their input pixel images and three frames rendered from CodeVideo. The CSS keyframes below each sequence describe the motion of a selected scene element.

## 4.6 NaturalLanguage-PixelVideo-to-CodeVideo

Given a reference video, Qwen-SVG can also generate CodeVideo that represents the objects in the scene as SVG shapes and their observed motion as keyframes. Figure 13 compares frames from four reference clips with their vector renderings, covering reef fish, chickens, nighttime traffic, and grass. In the reef scene, `kf_left-swim` rotates the fish and reduces its scale from 1 to 0.66, making it appear to turn and recede. In the chicken scene, `kf_walk` holds the hen in place for the first 30.83% of the clip, then moves it in front of the rooster. Its horizontal offset reaches 535 pixels by the 97.5% keyframe.

![](images/4f220d67220a391a6e1b5d39015f0b86ec5a1bd47deda1f831ff32645c3f032b.webp)

Figure 13: **NaturalLanguage-PixelVideo-to-CodeVideo results.** Four pixelvideo-to-CodeVideo cases show reef fish, chickens, nighttime traffic, and grass. For each case, four frames from the reference video appear above four rendered frames, followed by a keyframe excerpt.

## 4.7 NaturalLanguage-to-CodeAudio

Qwen-SVG generates CodeAudio from natural-language descriptions of speech, sound effects, and music. In the fourth row of Figure 14, a quiet interval separates the two phrases, matching the requested pause before the question *Did you understand?* In the speech frame at 1.024 s, `14:5,-8,-7` assigns quantized coefficients of $5$, $-8$, and $-7$ to frequency bins 14 through 16. The bamboo flute in the next row uses the same frame structure for sustained notes. At 2.048 s, the frame offset of $-1$ dB combines with the group gain of $-21$ dB to give a frame gain of $-22$ dB.

![](images/a5be580826c6d3d4d925620286af3269693ca70619acacab6075097e40fcf660.webp)

Figure 14: **NaturalLanguage-to-CodeAudio results.** Nine prompts cover English and Mandarin speech, cartoon scenes with voices and sound effects, and solo flute and clarinet. Each row pairs a prompt (left) with the synthesized waveform and a CodeAudio excerpt for one frame (right).

## 4.8 NaturalLanguage-to-CodeVideo-CodeAudio

From a text prompt alone, Qwen-SVG generates CodeVideo for the animation and CodeAudio for its soundtrack in a single code document. The six cartoon scenes in Figure 15 range from a train-station coffee kiosk to a snowy beach. In the teacup scene, the prompt calls for a sip and a spoken question about the taste of lemon. The `kf_hand_cup` keyframes apply `translate(2px,-54px)` to lift the hand and cup toward the character’s face. In one soundtrack frame, `37:-8,-6` stores the quantized weights of two windowed cosines, $-8$ for frequency bin 37 and $-6$ for bin 38.

![](images/d5868b417d873b1d36e1e557905c85001535697a4663ff29a1fd82fa311bc69f.webp)

Figure 15: **NaturalLanguage-to-CodeVideo-CodeAudio results.** Six natural language prompts generate audiovisual scenes. Each row contains visual and acoustic code excerpts, four frames rendered from CodeVideo, and the waveform synthesized from CodeAudio.

## 4.9 NaturalLanguage-PixelImage-to-CodeVideo-CodeAudio

As shown in Figure 16, given a reference image and a natural language prompt, Qwen-SVG generates CodeVideo and CodeAudio for the depicted scene. The image establishes the characters’ appearance and positions, while the prompt guides the action and sound. At the counter, the reference image shows a girl holding a book above a box, and the generated `kf_book` keyframes lower the book by 25 pixels as requested. In the soundtrack excerpt, `77:8,8` gives frequency bins 77 and 78 the same quantized weight, and `gainOffsetDb="-10"` sets the gain for that audio frame 10 dB below the group gain (Section 3.3).

![](images/d03f29546347bc032326a88f83e920b4034d425ef56020bcca199b522f03564b.webp)

Figure 16: **NaturalLanguage-PixelImage-to-CodeVideo-CodeAudio results.** Six image-conditioned audiovisual cases. Each row shows the prompt and reference pixel image, three rendered frames, and the synthesized waveform. The excerpts pair a visual keyframe with the gain offset and cosine bins of one audio frame.

# 5 Conclusion

Qwen-SVG addresses the representational gap across vision, language, and audio by expressing all three entirely in code. Each code element has explicit semantics. A text element specifies the wording of a subtitle, a path traces an object’s contour, and a cosine coefficient sets the weight of a frequency component within an audio frame. With this shared representation, we formulate diverse multimodal tasks, including NaturalLanguage-to-CodeImage and NaturalLanguage-PixelImage-to-CodeVideo-CodeAudio, as instances of a single code generation problem. We believe this pure-code representation could form the basis of a new paradigm for unified multimodal understanding and generation.

# Authors

Core Contributor: Zekai Zhang, Yanran Zhang, Shengming Yin, Kun Yan, Xiao Xu, Dayiheng Liu, Bo Zheng, Chenfei Wu [^1]

Contributor [^2] : Binxuan Zhao, Chenyang Zhu, Donghao Zhou, Jie Zhang, Kaiyuan Gao, Lihan Jiang, Min Zhou, Ningyuan Tang, Rui Song, Shiyan Du, Shuo Cao, Xiaoyue Chen, Yan Shu, Yitong Wang, Yuchuan Tian, Yuxiang Chen, Zhendong Wang, Zhening Liu, Zhouyang Li, Zihao Liu, Zikai Zhou

## References

[1] Jun Zhan, Junqi Dai, Jiasheng Ye, Yunhua Zhou, Dong Zhang, Zhigeng Liu, Xin Zhang, Ruibin Yuan, Ge Zhang, Linyang Li, Hang Yan, Jie Fu, Tao Gui, Tianxiang Sun, Yu-Gang Jiang, and Xipeng Qiu. AnyGPT: Unified multimodal LLM with discrete sequence modeling. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 9637–9662. Association for Computational Linguistics, 2024.

[2] Zalán Borsos, Raphaël Marinier, Damien Vincent, Eugene Kharitonov, Olivier Pietquin, Matt Sharifi, Dominik Roblek, Olivier Teboul, David Grangier, Marco Tagliasacchi, and Neil Zeghidour. AudioLM: A language modeling approach to audio generation. arXiv:2209.03143, 2022.

[3] Omer Bar-Tal, Hila Chefer, Omer Tov, Charles Herrmann, Roni Paiss, Shiran Zada, Ariel Ephrat, Junhwa Hur, Guanghui Liu, Amit Raj, Yuanzhen Li, Michael Rubinstein, Tomer Michaeli, Oliver Wang, Deqing Sun, Tali Dekel, and Inbar Mosseri. Lumiere: A space-time diffusion model for video generation. In *SIGGRAPH Asia 2024 Conference Papers*, pages 1–11, 2024.

[4] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, Varun Jampani, and Robin Rombach. Stable Video Diffusion: Scaling latent video diffusion models to large datasets. arXiv:2311.15127, 2023.

[5] Siyu Cao, Hangting Chen, Peng Chen, Yiji Cheng, Yutao Cui, Xinchi Deng, Ying Dong, Kipper Gong, Tianpeng Gu, Xiusen Gu, et al. Hunyuanimage 3.0 technical report. *arXiv e-prints*, pages arXiv–2509, 2025.

[6] Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv:2405.09818, 2024.

[7] Fei Chao, Gan Lin, Ling Zheng, Xiang Chang, Chih-Min Lin, Longzhi Yang, and Changjing Shang. An LSTM Based Generative Adversarial Architecture for Robotic Calligraphy Learning System. *Sustainability*, 12:9092, 2020.

[8] Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, and Zhenguo Li. Pixart-$alpha$: Fast training of diffusion transformer for photorealistic text-to-image synthesis. In *International conference on learning representations*, volume 2024, pages 57611–57640, 2024.

[9] Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu, and Xie Chen. F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 6255–6271. Association for Computational Linguistics, 2025.

[10] Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, and Alexandre Défossez. Simple and Controllable Music Generation. In *Advances in Neural Information Processing Systems*, 2023.

[11] Jesse Engel, Lamtharn Hantrakul, Chenjie Gu, and Adam Roberts. DDSP: Differentiable digital signal processing. arXiv:2001.04643, 2020.

[12] Alexandre Carlier, Martin Danelljan, Alexandre Alahi, and Radu Timofte. DeepSVG: A hierarchical generative network for vector graphics animation. In *Advances in Neural Information Processing Systems*, 2020.

[13] Prafulla Dhariwal and Alexander Nichol. Diffusion models beat GANs on image synthesis. In *Advances in Neural Information Processing Systems*, volume 34, pages 8780–8794, 2021.

[14] Tzu-Mao Li, Michal Lukáč, Michaël Gharbi, and Jonathan Ragan-Kelley. Differentiable vector graphics rasterization for editing and learning. *ACM Transactions on Graphics*, 39(6), 2020.

[15] Alexandre Défossez, Jade Copet, Gabriel Synnaeve, and Yossi Adi. High fidelity neural audio compression. arXiv:2210.13438, 2022.

[16] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, and Robin Rombach. Scaling rectified flow transformers for high-resolution image synthesis. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235, pages 12606–12633, 2024.

[17] Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, and Ishan Misra. Imagebind one embedding space to bind them all. In *2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 15180–15190. IEEE, 2023.

[18] Dongmei Guo, Wenjun Fang, and Wenwen Yang. Brush Stroke-Based Writing Trajectory Control Model for Robotic Chinese Calligraphy. *Electronics*, 14:3000, 2025.

[19] Dongmei Guo, Wenwen Yang, and Wenjun Fang. Three-dimensional trajectory planning for robotic Chinese calligraphy: Conforming to brush stroke dynamics. *International Journal of Computational Intelligence Systems*, 19(1), 2026.

[20] Yoav HaCohen, Benny Brazowski, Nisan Chiprut, Yaki Bitterman, Andrew Kvochko, Avishai Berkowitz, Daniel Shalem, Daphna Lifschitz, Dudu Moshe, Eitan Porat, Eitan Richardson, Guy Shiran, Itay Chachy, Jonathan Chetboun, Michael Finkelson, Michael Kupchick, Nir Zabari, Nitzan Guetta, Noa Kotler, Ofir Bibi, Ori Gordon, Poriya Panet, Roi Benita, Shahar Armon, Victor Kulikov, Yaron Inger, Yonatan Shiftan, Zeev Melumian, and Zeev Farbman. LTX-2: Efficient Joint Audio-Visual Foundation Model. arXiv:2601.03233, 2026.

[21] Adam Hazimeh, Ke Wang, Mark Collier, Gilles Baechler, Efi Kokiopoulou, and Pascal Frossard. Semantic document derendering: SVG reconstruction via vision-language modeling. *Proceedings of the AAAI Conference on Artificial Intelligence*, 40(6):4636–4644, 2026.

[22] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising Diffusion Probabilistic Models. In *Advances in Neural Information Processing Systems*, 2020.

[23] Jonathan Ho, William Chan, Chitwan Saharia, Jay Whang, Ruiqi Gao, Alexey Gritsenko, Diederik P. Kingma, Ben Poole, Mohammad Norouzi, David J. Fleet, and Tim Salimans. Imagen Video: High definition video generation with diffusion models. arXiv:2210.02303, 2022.

[24] Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David J. Fleet. Video Diffusion Models. In *Advances in Neural Information Processing Systems*, 2022.

[25] Hao Hu, Xuan Wang, Jingxiang Sun, Yanbo Fan, Yu Guo, and Caigui Jiang. VectorTalker: SVG talking face generation with progressive vectorisation. arXiv:2312.11568, 2023.

[26] Chia-Yu Hung, Navonil Majumder, Zhifeng Kong, Ambuj Mehrish, Amir Zadeh, Chuan Li, Rafael Valle, Bryan Catanzaro, and Soujanya Poria. TangoFlux: Super fast and faithful text to audio generation with flow matching and CLAP-ranked preference optimization. In *International Conference on Learning Representations*, pages 150793–150816, 2026.

[27] Shengpeng Ji, Ziyue Jiang, Wen Wang, Yifu Chen, Minghui Fang, Jialong Zuo, Qian Yang, Xize Cheng, Zehan Wang, Ruiqi Li, Ziang Zhang, Xiaoda Yang, Rongjie Huang, Yidi Jiang, Qian Chen, Siqi Zheng, and Zhou Zhao. WavTokenizer: an efficient acoustic discrete codec tokenizer for audio language modeling. In *International Conference on Learning Representations*, pages 93809–93826, 2025.

[28] Zeqian Ju, Yuancheng Wang, Kai Shen, Xu Tan, Detai Xin, Dongchao Yang, Eric Liu, Yichong Leng, Kaitao Song, Siliang Tang, Zhizheng Wu, Tao Qin, Xiangyang Li, Wei Ye, Shikun Zhang, Jiang Bian, Lei He, Jinyu Li, and Sheng Zhao. NaturalSpeech 3: Zero-shot speech synthesis with factorized codec and diffusion models. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 22605–22623. PMLR, 2024.

[29] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, et al. Hunyuanvideo: A systematic framework for large video generative models. *arXiv preprint arXiv:2412.03603*, 2024.

[30] Felix Kreuk, Gabriel Synnaeve, Adam Polyak, Uriel Singer, Alexandre Défossez, Jade Copet, Devi Parikh, Yaniv Taigman, and Yossi Adi. AudioGen: Textually Guided Audio Generation. In *International Conference on Learning Representations*, 2023.

[31] Hugo Laurençon, Léo Tronchon, and Victor Sanh. Unlocking the conversion of Web Screenshots into HTML Code with the WebSight Dataset. arXiv:2403.09029, 2024.

[32] Zhimin Li, Jianwei Zhang, Qin Lin, Jiangfeng Xiong, Yanxin Long, Xinchi Deng, Yingfang Zhang, Xingchao Liu, Minbin Huang, Zedong Xiao, et al. Hunyuan-dit: A powerful multi-resolution diffusion transformer with fine-grained chinese understanding. *arXiv preprint arXiv:2405.08748*, 2024.

[33] Guotao Liang, Zhangcheng Wang, Chuang Wang, Juncheng Hu, Haitao Zhou, Junhua Liu, Jing Zhang, Dong Xu, and Qian Yu. VAnim: Rendering-aware sparse state modeling for structure-preserving vector animation. In *Proceedings of the 43rd International Conference on Machine Learning*, volume 306 of *Proceedings of Machine Learning Research*, pages 73572–73592, 2026.

[34] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. *arXiv preprint arXiv:2210.02747*, 2022.

[35] Yitian Liu and Zhouhui Lian. DeepCalliFont: Few-shot Chinese calligraphy font synthesis by integrating dual-modality generative models. *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(4):3774–3782, 2024.

[36] Jiawei Liu, Weining Wang, Sihan Chen, Xinxin Zhu, and Jing Liu. Sounding Video Generator: A unified framework for text-guided sounding video generation. *IEEE Transactions on Multimedia*, 26:141–153, 2024.

[37] Chetwin Low, Weimin Wang, and Calder Katyal. Ovi: Twin backbone cross-modal fusion for audio-video generation. arXiv:2510.01284, 2025.

[38] Yuxuan Luo, Zekun Wu, and Zhouhui Lian. CalliRewrite: Recovering handwriting behaviors from calligraphy images without supervision. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 8671–8678, 2024.

[39] Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, et al. Step-video-t2v technical report: The practice, challenges, and future of video foundation model. *arXiv preprint arXiv:2502.10248*, 2025.

[40] Alexander Quinn Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav Shyam, Pamela Mishkin, Bob McGrew, Ilya Sutskever, and Mark Chen. GLIDE: Towards photorealistic image generation and editing with text-guided diffusion models. In *Proceedings of the 39th International Conference on Machine Learning*, volume 162, pages 16784–16804, 2022.

[41] Seonmi Park, Seunghyun Shin, Vihaan Misra, Dongmin Shin, Ukcheol Shin, Jean Oh, and Hae-Gon Jeon. Bridging online and offline handwriting via differentiable physical rendering. In *Computer Vision – ECCV 2026*, pages 640–657, 2026.

[42] William Peebles and Saining Xie. Scalable Diffusion Models with Transformers. In *IEEE/CVF International Conference on Computer Vision*, 2023.

[43] J. Princen, A. Johnson, and A. Bradley. Subband/Transform Coding Using Filter Bank Designs Based on Time Domain Aliasing Cancellation. In *IEEE International Conference on Acoustics, Speech, and Signal Processing*, pages 2161–2164, 1987.

[44] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu, and Mark Chen. Hierarchical text-conditional image generation with CLIP latents. arXiv:2204.06125, 2022.

[45] Juan A. Rodriguez, Abhay Puri, Shubham Agarwal, Issam H. Laradji, Pau Rodriguez, Sai Rajeswar, David Vazquez, Christopher Pal, and Marco Pedersoli. StarVector: Generating Scalable Vector Graphics Code from Images and Text. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2025.

[46] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-Resolution Image Synthesis with Latent Diffusion Models. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2022.

[47] Simon Rouard, Manu Orsini, Axel Roebel, Neil Zeghidour, and Alexandre Défossez. Continuous audio language models. In *International Conference on Learning Representations*, pages 136805–136827, 2026.

[48] Ludan Ruan, Yiyang Ma, Huan Yang, Huiguo He, Bei Liu, Jianlong Fu, Nicholas Jing Yuan, Qin Jin, and Baining Guo. MM-Diffusion: Learning Multi-Modal Diffusion Models for Joint Audio and Video Generation. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2023.

[49] Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, Emily L. Denton, Kamyar Ghasemipour, Raphael Gontijo Lopes, Burcu Karagol Ayan, Tim Salimans, Jonathan Ho, David Fleet, and Mohammad Norouzi. Photorealistic text-to-image diffusion models with deep language understanding. In *Advances in Neural Information Processing Systems*, volume 35, pages 36479–36494, 2022.

[50] Jaward Sesay, Yue Yu, and Börje F. Karlsson. HandwritingAgent: Language-driven handwriting synthesis in scalable vector space, 2026.

[51] Chenglei Si, Yanzhe Zhang, Ryan Li, Zhengyuan Yang, Ruibo Liu, and Diyi Yang. Design2Code: Benchmarking Multimodal Code Generation for Automated Front-End Engineering. In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies*, 2025.

[52] Uriel Singer, Adam Polyak, Thomas Hayes, Xi Yin, Jie An, Songyang Zhang, Qiyuan Hu, Harry Yang, Oron Ashual, Oran Gafni, Devi Parikh, Sonal Gupta, and Yaniv Taigman. Make-A-Video: Text-to-video generation without text-video data. In *International Conference on Learning Representations*, 2023.

[53] W3C SVG Working Group. Scalable vector graphics (SVG) 2. W3C Candidate Recommendation Snapshot, 6 October 2026, 2026. Accessed 1 December 2026.

[54] Shusen Tang and Zhouhui Lian. Write Like You: Synthesizing Your Cursive Online Chinese Handwriting via Metric-based Meta Learning. *Computer Graphics Forum*, 40:141–151, 2021.

[55] B. L. Vercoe, W. G. Gardner, and E. D. Scheirer. Structured audio: Creation, transmission, and rendering of parametric sound representations. *Proceedings of the IEEE*, 86(5):922–940, 1998.

[56] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, Jianyuan Zeng, Jiayu Wang, Jingfeng Zhang, Jingren Zhou, Jinkai Wang, Jixuan Chen, Kai Zhu, Kang Zhao, Keyu Yan, Lianghua Huang, Mengyang Feng, Ningyi Zhang, Pandeng Li, Pingyu Wu, Ruihang Chu, Ruili Feng, Shiwei Zhang, Siyang Sun, Tao Fang, Tianxing Wang, Tianyi Gui, Tingyu Weng, Tong Shen, Wei Lin, Wei Wang, Wei Wang, Wenmeng Zhou, Wente Wang, Wenting Shen, Wenyuan Yu, Xianzhong Shi, Xiaoming Huang, Xin Xu, Yan Kou, Yangyu Lv, Yifei Li, Yijing Liu, Yiming Wang, Yingya Zhang, Yitong Huang, Yong Li, You Wu, Yu Liu, Yulin Pan, Yun Zheng, Yuntao Hong, Yupeng Shi, Yutong Feng, Zeyinzi Jiang, Zhen Han, Zhi-Fan Wu, and Ziyu Liu. Wan: Open and advanced large-scale video generative models. arXiv:2503.20314, 2025.

[57] Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, Lei He, Sheng Zhao, and Furu Wei. Neural codec language models are zero-shot text to speech synthesizers. arXiv:2301.02111, 2023.

[58] Xinlong Wang, Xiaosong Zhang, Zhengxiong Luo, Quan Sun, Yufeng Cui, Jinsheng Wang, Fan Zhang, Yueze Wang, Zhen Li, Qiying Yu, Yingli Zhao, Yulong Ao, Xuebin Min, Tao Li, Boya Wu, Bo Zhao, Bowen Zhang, Liangdong Wang, Guang Liu, Zheqi He, Xi Yang, Jingjing Liu, Yonghua Lin, Tiejun Huang, and Zhongyuan Wang. Emu3: Next-Token Prediction is All You Need. arXiv:2409.18869, 2024.

[59] Xiaoming Wang, Yilong Yang, Weiru Wang, Yuanhua Zhou, Yongfeng Yin, and Zhiguo Gong. Generative adversarial networks based motion learning towards robotic calligraphy synthesis. *CAAI Transactions on Intelligence Technology*, 9:452–466, 2024.

[60] Kai Wang, Shijian Deng, Jing Shi, Dimitrios Hatzinakos, and Yapeng Tian. AV-DiT: Taming image diffusion transformers for efficient joint audio and video generation. In *Proceedings of the 33rd ACM International Conference on Multimedia*, pages 10486–10495, 2025.

[61] Lei Wang, Mohd Yunus Sharum, Razali Bin Yaakob, Khairul Azhar Kasmiran, Yu Liu, and Cunrui Wang. Hierarchical offline-to-online Chinese handwriting trajectory reconstruction via dual-domain priors. *Journal of King Saud University Computer and Information Sciences*, 38(7), 2026.

[62] Shengqiong Wu, Hao Fei, Leigang Qu, Wei Ji, and Tat-Seng Chua. NExT-GPT: Any-to-any multimodal LLM. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 53366–53397, 2024.

[63] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. *arXiv preprint arXiv:2508.02324*, 2025.

[64] Yazhou Xing, Yingqing He, Zeyue Tian, Xintao Wang, and Qifeng Chen. Seeing and Hearing: Open-domain visual-audio generation with diffusion latent aligners. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 7151–7161, 2024.

[65] Yixian Xu, Kaiyuan Gao, Yuxiang Chen, Yilei Chen, Zecheng Tang, Zihao Liu, Zikai Zhou, Deqing Li, Hao Meng, Kuan Cao, et al. Qwen-image-2.0-rl technical report. *arXiv preprint arXiv:2606.27608*, 2026.

[66] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, Da Yin, Yuxuan Zhang, Weihan Wang, Yean Cheng, Bin Xu, Xiaotao Gu, Yuxiao Dong, and Jie Tang. CogVideoX: Text-to-video diffusion models with an expert transformer. In *International Conference on Learning Representations*, 2025.

[67] Shengming Yin, Zekai Zhang, Zecheng Tang, Kaiyuan Gao, Xiao Xu, Kun Yan, Jiahao Li, Yilei Chen, Yuxiang Chen, Heung-Yeung Shum, et al. Qwen-image-layered: Towards inherent editability via layer decomposition. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 16196–16205, 2026.

[68] Shengming Yin, Zekai Zhang, Yixian Xu, Kaiyuan Gao, Zhendong Wang, Lihan Jiang, Ningyuan Tang, Tianhe Wu, Xiaoyue Chen, Yanran Zhang, et al. Qwen-image-layered 1.5: Unified image generation and editing with native transparency awareness. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 54711–54723, 2026.

[69] Ruibin Yuan, Hanfeng Lin, Shuyue Guo, Ge Zhang, Jiahao Pan, Yongyi Zang, Haohe Liu, Yiming Liang, Wenye Ma, Xingjian Du, Xeron Du, Zhen Ye, Tianyu Zheng, Zhengxuan Jiang, Yinghao Ma, Minghao Liu, Zeyue Tian, Ziya Zhou, Liumeng Xue, Xingwei Qu, Yizhi Li, Shangda Wu, Tianhao Shen, Ziyang Ma, Jun Zhan, Chunhui Wang, Yatian Wang, Xiaowei Chi, Xinyue Zhang, Zhenzhu Yang, Xiangzhou Wang, Shansong Liu, Lingrui Mei, Peng Li, Junjie Wang, Jianwei Yu, Guojian Pang, Xu Li, Zihao Wang, Xiaohuan Zhou, Lijun Yu, Emmanouil Benetos, Yong Chen, Chenghua Lin, Xie Chen, Gus Xia, Zhaoxiang Zhang, Chao Zhang, Wenhu Chen, Xinyu Zhou, Xipeng Qiu, Roger Dannenberg, Jiaheng Liu, Jian Yang, Wenhao Huang, Wei Xue, Xu Tan, and Yike Guo. YuE: Scaling open foundation models for long-form music generation. In *International Conference on Learning Representations*, pages 101737–101778, 2026.

[70] Ruibin Yuan, Jiahao Pan, Junyan Jiang, Zhiyue Wu, Ziya Zhou, Jiankai Sun, Yizhi Li, Ge Zhang, Yicheng Gu, Zeyue Tian, Junyu Dai, Hanfeng Lin, Kai Li, Shangda Wu, Xuanjie Liu, Jiaming Wang, Zihan Liu, Yue Wang, Yinghao Ma, Hanzhi Yin, Kangrui Chen, Xinyue Zhang, Ziyang Ma, Mengqi Liao, Hejia Zhao, Guowei Huang, Chao Yan, Lei Ke, Jianwei Yu, Bei Liu, Joe Guo, Liumeng Xue, Gus Xia, Wei Xue, and Yike Guo. YuE2: Unifying symbolic and audio music generation at frontier quality. *arXiv preprint arXiv:2609.33757*, 2026.

[71] Bing Zhao, Chenfei Wu, Deqing Li, Hao Meng, Jiahao Li, Jie Zhang, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kuan Cao, et al. Qwen-image-2.0 technical report. *arXiv preprint arXiv:2605.10730*, 2026.

[72] Chunting Zhou, Lili Yu, Arun Babu, Kushal Tirumala, Michihiro Yasunaga, Leonid Shamis, Jacob Kahn, Xuezhe Ma, Luke Zettlemoyer, and Omer Levy. Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model. In *International Conference on Learning Representations*, pages 6446–6469, 2025.

[^1]: Corresponding author: [`fulai.hr@alibaba-inc.com`](mailto:fulai.hr@alibaba-inc.com).

[^2]: Alphabetical order.
