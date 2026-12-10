---
id: tencent:hunyuan3d-worldclaw
title: WorldClaw: Agentic 3D Open-World Generation at Scale
source_url: https://arxiv.org/abs/2608.05248
source_sha256: 8369dfddc7fa5658fb589bb2723f11057c3dffc35f14b081cec0463980758a03
ocr_sha256: e7f2e1d8e7b99a64b45e7dbd07fecb816966e64894433166161eb2dbb4ce7d48
---

![](images/141805c7b43010b5936859bb5435fdf0a8dd0e2b25d8f297f750e4030cdeacfb.webp)

# WorldClaw

# Agentic 3D Open-World Generation at Scale

Tencent Hunyuan

![](images/a9c4df0aa4827b15a7d89d57148c11274cb6324f16c2400b6d44ed3e1d71162d.webp)

## Abstract

Generating large-scale, freely explorable 3D worlds from open-ended text remains challenging because a system must jointly maintain global spatial coherence, rich local content, and explicit assets suitable for downstream editing and reuse. We present WorldClaw, a fully agentic, coarse-to-fine framework for open-world 3D scene generation. Planning agents translate a text prompt into a structured specification of regions, terrain, assets, materials, and spatial relations. WorldClaw then builds a globally coherent terrain foundation from semantic layouts, reusable assets, generative or procedural materials, and a region-aware height field. For detail-demanding regions, it generates terrain-conditioned compositions, reconstructs editable textured meshes, and recovers their placement on the terrain; render-based agents further refine terrain, objects, appearance, and contacts. Across diverse open-world prompts, WorldClaw produces large-scale scenes with coherent spatial organization, visually compelling local content, and editable instance-level assets while preserving a consistent global terrain structure.

Date: August 8, 2026
Project Page: https://tencent-hunyuan.github.io/Hunyuan3D-WorldClaw

## Contents

1 Introduction 3   
2 Method 4   
2.1 Intent Analysis and Planning 4   
2.2 Global Terrain Generation 6   
2.2.1 Terrain Planning 6   
2.2.2 Terrain Asset Generation 7   
2.2.3 Terrain Generation & Refinement 8   
2.3 Regional Object Generation and Placement 9   
2.3.1 Regional Planning 9   
2.3.2 Object Generation & Placement 9   
2.3.3 Scene Refinement 11   
3 Experiments 12   
3.1 Implementation Details 12   
3.2 Qualitative Results 12   
3.3 Qualitative Comparison 17   
4 Related Work 19   
4.1 Procedural 3D Scene Generation 19   
4.2 Visual-Prior-Based 3D Scene Generation 19   
4.3 Native 3D Scene Generation 21   
4.4 LLM-Driven 3D Scene Generation 22   
5 Limitations 22   
6 Conclusion 23   
7 Additional Results 24   
8 Contributors 24

## 1 Introduction

Generating freely explorable 3D worlds from a single sentence remains one of the most compelling yet difficult goals in generative content creation. Video games, film production, virtual reality, embodied intelligence, and robot simulation all rely on explicit 3D scenes that preserve coherent geometry, appearance, and semantics throughout a continuous space. Unlike an image or a video locked to a predefined camera path, such a world must not only look plausible, but also be walkable, structurally consistent, and editable. Together, these properties turn generated content from a fixed visual artifact into a persistent, reusable environment that supports exploration, interaction, simulation, and iterative creation.

Open-world 3D scene generation has been studied extensively for decades and has recently gained renewed attention with the emergence of 3D world models, which aim to create explorable, immersive visual experiences. Nevertheless, generating large-scale 3D scenes with rich, diverse, and high-quality content remains a challenge. We categorize the existing methods into four categories: Procedural Content Generation (PCG), Image/Video-Lifting, Native 3D Diffusion, and Multi-Modal LLM Agents (MLLM-Agents) based methods. PCG builds terrain, vegetation, and buildings with rules and executable programs, offering strong controllability and scalability as seen in Infinigen [67]. The PCG methods are often constrained by limited representation capacity, as they rely on hard-coded rules and programs to generate content, which is limited by the expressiveness of the rules and programs. Image/Video-Lifting methods leverage image or video generators to synthesize scene observations and lift them into 3D representations such as meshes or 3D Gaussians via depth estimation or multi-view reconstruction. Notable products include Marble [87]. Video-generation models offer rich content but often lack global consistency and geometric fidelity. They are also computationally inefficient: for example, generating a complete 3D house scene requires a long video clip that circles the house to capture multiple views, resulting in the generation of many frames. Otherwise, novel viewpoints not covered by the generated video tend to exhibit blurring and incoherent geometry. Native 3D Diffusion methods learn scene distributions directly over 3D voxels, distance fields, or Gaussians, improving geometric fidelity and cross-view consistency [57, 69, 88]. They can efficiently generate high-quality geometry and textures in a single diffusion rollout, but their content diversity is limited by the scarcity of large-scale 3D scene datasets. MLLM Agents leverage the world knowledge of multimodal large language models for intent understanding, spatial planning, tool orchestration, and render-based refinement, enabling natural-language instructions to drive executable scene-construction pipelines [65, 90, 96, 99]. However, despite excelling at global planning and semantic-level task execution, they lack precise 3D spatial control. For example, when asked to adjust a single object's position, they may overcorrect because of inadequate spatial scale awareness, limiting their ability to generate scenes with complex object relationships.

In this report, we present WorldClaw, a coarse-to-fine agentic framework for generating explorable 3D worlds from open-ended text. Its design is guided by a central insight: a globally coherent world need not be generated everywhere at once. Shared constraints, including scene semantics, spatial organization, and the terrain foundation, can first be established globally, while the objects and local relationships that distinguish individual regions are progressively realized where needed. Following this global-to-regional principle, WorldClaw proceeds through three stages: intent analysis and planning (Section 2.1), global terrain generation (Section 2.2), and regional object generation and placement (Section 2.3). It first transforms the user prompt into a structured scene specification describing regions, terrain, objects, appearance, and spatial relationships; it then constructs an irregular terrain with explicit regional semantics to anchor scene scale and spatial layout; and finally, it generates, places, and refines instance-level content in regions that require further development. Throughout this process, specialized agents translate high-level intent into executable plans, orchestrate the required procedural and generative tools, and inspect and refine the resulting terrain and objects.

At the global terrain generation stage, guided by a structured terrain plan and semantic layout map, WorldClaw combines region-aware procedural terrain construction with generated materials and reusable assets to create irregular, regionally organized landforms. Then Render-based refinement further improves geometry and appearance, yielding a controllable global foundation for subsequent regional content generation.

After establishing the global terrain, WorldClaw selectively populates regions that require instance-level content. For each selected region, it renders the local terrain as a 2D image and uses an image-editing model to populate the image with objects. The editing prompt incorporates both global scene context and local terrain information. The inserted objects are then reconstructed as 3D assets using image-to-3D models and placed on the terrain. This approach enriches the scene with spatially coherent content while preserving its global structure. A subsequent agentic refinement stage further improves object quality and resolves object–terrain contact issues.

The main contributions of this work are summarized as follows:

\- We propose a semantic-layout-guided procedural terrain generator that creates controllable, region-aware landforms across spatial scales.

\- We translate global scene and local terrain constraints into executable regional plans that yield diverse, spatially coherent object layouts with fine-grained regional control.

\- We introduce an agentic refinement loop that iteratively improves terrain and object quality, corrects object scale and pose, and resolves object-terrain contact issues.

WorldClaw represents scenes as independently editable textured meshes with explicit terrain placements, supporting free-viewpoint rendering, asset reuse, and conventional game-engine workflows.

## 2 Method

Given an open-ended user prompt q, WorldClaw aims to construct an explicit 3D world S whose global organization, terrain geometry, surface appearance, and object composition are consistent with the user intent. The resulting world should support free-viewpoint exploration and preserve terrain and object instances as editable 3D content. Rather than synthesizing the entire world in a single pass, WorldClaw adopts a coarse-to-fine, global-to-regional construction strategy. It first establishes the scene-wide semantics, regional organization, and terrain foundation, and then selectively realizes detailed instance-level content in regions that require further development.

As illustrated in Fig. 1, the construction process consists of three sequential stages:

$$
\mathcal {P} = F _ {\mathrm{plan}} (q), \qquad \mathcal {T} = F _ {\mathrm{terrain}} (\mathcal {P}), \qquad \mathcal {O} = F _ {\mathrm{region}} (\mathcal {P}, \mathcal {T}),\tag{1}
$$

where P denotes the structured scene specification, T denotes the global terrain representation, and O denotes the set of generated and placed regional object instances. The final world is composed as

$$
\mathcal {S} = \operatorname{Compose} (\mathcal {T}, \mathcal {O}).\tag{2}
$$

The intent analysis and planning stage (Section 2.1) converts q into P, which specifies the regions, terrain requirements, object categories, appearance attributes, and spatial relationships of the target world. The global terrain generation stage (Section 2.2) instantiates the terrain and regional constraints in P as a coherent terrain foundation T. Conditioned on both P and T, the regional object generation and placement stage (Section 2.3) constructs the object set O, determines instance-level placements, and refines local object–terrain relationships. Specialized agents execute the three stages and communicate through shared structured intermediate representations, allowing local generation and refinement to preserve the globally established scene organization.

### 2.1 Intent Analysis and Planning

Users typically describe a target scene using a short, open-ended text prompt, whereas constructing a complete 3D outdoor scene requires substantially more detailed specifications, including terrain structure, regional organization, object composition, material style, environmental atmosphere, and spatial relationships. Directly passing the raw prompt to downstream generation modules introduces two major challenges. First, users often specify only a small number of salient concepts while omitting the spatial, geometric, and appearance attributes required for scene construction. Second, category references, qualitative spatial relationships, and high-level style descriptions may be ambiguous and interpreted inconsistently across different generation stages. Inspired by prior work $[19, 24, 31, 101]$, WorldClaw introduces an intent analysis and planning module

![](images/bf8196286435b36a3218d56ed1ee1afcece1bcec76ad72589ac1e2b5104f8c65.webp)

![](images/229d2f18342c55b460337af11129b3a8f199cb5ba33cc99a456ec4ff644f55ed.webp)

![](images/2949757d03c31259427e9d415ec8e7d08822efc8490de6bb24f47ba6c05f386d.webp)

![](images/05b21d95683ce0532138d573bc1307f41fe456172db14adf20a65c4bb66632d8.webp)

USER INPUT

Generate a cartoon-style snowy landscape featuring mountains flanking both sides and diverse terrain types.

![](images/0e0f498919b694bb19be26bf46737f8284953a42382a006818fe9c25edc5590e.webp)

![](images/e224ab1eb03631d2f00505b299a564a693d35f99a3ec6b75eea7e4458e1c3878.webp)

Scene Type snow and ice

![](images/8b17b27adee4f31e0c1f411224899689957f34f71619bbba29e729ff06a9ff94.webp)

Spatial Layout

surround by mountain...

STAGE 1: INTENT ANALYSIS & PLANING

![](images/014587a7a64b7a3a12e019ffd558f3cc9d102d4869ee01658df4cef28344c44b.webp)

Visual Style

![](images/a4a0721a70ec0e82d384ae4987d289403a94a938615ce9a320d08aec21cecde9.webp)

Terrain Categories

forest, ice, snow,
hill, road...

![](images/04766f30d58e2e025d713cba67d41c91b0095947fd9925e771beee6eacc2af92.webp)

STAGE 2. GLOBAL TERRAIN GENERATION

![](images/69f8448c248eb8c201915eabf0900b308a35bcea427c40ad47fa729dffe2f987.webp)

![](images/33978ebc3c6caff5621740722cac6b87b9273d6f5fbe7a8c88f0127d58e5d1d4.webp)

Prompt Planning

(a) layout design

Main Objects

tree, house,
stone, fence...

... a cold biome with frozen lake, forests, road path...

Scene Assets Generation

![](images/436d27ca010a48b13857cc896e2382331d2b71a6c48b14f909a05139ad239852.webp)

cartoon NPR

forest: deep green-brown...  
road path: dark gray-brown...  
3d assets: snow-covered tree, stone, ice, blue flame torch...

(b) material & assets design

![](images/e064574059f48ffb5c339462111df913bc315375420615b9fe7ccc9f64a01483.webp)  
gen image (prompt: scene\_plan.yaml; script: img\_gen.py)

![](images/53c0e9eb85b6c8454582663094fa7abb2abcc338c26a423d76ebe4d89854ff47.webp)

![](images/7f1a7c53825ce7b4807fb62d4e68a0f06af9b1d33f475ffc94cfbfe39924a3b4.webp)

frozen lake: hmap(x0, y0)...
forests: hmap(x1, y1) + rise...
road path: width(x2, y2) \* p...

(c) terrain design

3d gen (script: img\_to\_3d.py)

![](images/55168af5bd8a1fa6389fa2b3a2f0fcb35c2ad4ae6cda8b022115afd7df086293.webp)

![](images/091d614e6f1a94ef56959b5fba6d7075af77765bbf8d1c6eda21a3ff453070d2.webp)  
tex gen (script: tex.py)

![](images/b54fe630cc27cc4f09e249c508c9a31e62fb5e924aaca9738ee450696f861bf6.webp)

![](images/a439a23d6148b312f400f1785ae7db467d9106e088893629b892c34e4e599d1e.webp)

![](images/eedcacb098861865e2f10d6cef13fca943749a0c39ee46208bec7b4a17059a30.webp)

![](images/a3e745cc769609a3fe09569168ca3a3a50ad273e5ddd3ff153dd6e5766193629.webp)

Scene Terrain Generation & Refinement

![](images/c02d85928453ea53e8f7d47608426d6f56fc7d1ef7c423e8e31799e7c9d3d4cc.webp)  
terrain generation (script: terrain.py)  
- read (filename: terrain\_param.yaml)  
- exec\_py\_scr (script: import bpy ...)

![](images/9fe85bb048ea358522b4ba6987b052138c6ebe164b93b63c0422fce72aecb63b.webp)

3d assets scatter (script: scatter.py)

\- read (filename: scatter\_plan.yaml)

exec\_py\_scr (script: import bpy ...)

![](images/f271fb5a138158fc45a4abd44c7797d7e08e01ff1e3d04c0041830307d1f7cd1.webp)

scene refinement (post: VLM model)

\- render (filename: preview\_03.png)

• exec\_py\_scr (script: import bpy ...)

![](images/6a15873c63c4d3e2cb8dea2a721286cbd91d438d7b1e0cd476c9f78e0c004f04.webp)

![](images/4419d11551b73c99a6c237bbd46f4f9e25e60381d4887848e847eed916fa6507.webp)

STAGE 3. REGIONAL OBJECT GENERATION & PLACEMENT

![](images/708aa9da7ab02ee2464db4f8e11b5ba2f5d82d9e71401680f070c26a31b8f9f3.webp)

Region Planning

divide regions

![](images/6a85c9fd4e73fcf38a088935e57c77103ccd1963592aa5712cdf01b90bef452e.webp)

![](images/2596ff9fc14a778effb843123e01750c30409fc46dc0350be4cf454982e4e188.webp)  
region design (script: img\_edit.py)  
- render (filename: region\_b.png)  
- exec\_py\_scr (script: import ...)

Terrain-Aware Rendering

3d gen (script: img\_to\_3d.py --det)

\- [ ] detect (file\_path: objects/)

• exec\_py\_scr (script: import ...)

![](images/947607eec652de0805824fb4be0ef3e49d82ee96c003cd3d9ba67d3402d1fddc.webp)

![](images/cf97303139635a79846bfd9050e69f40a003130ba2a650850cfd2165e0920174.webp)

place model (script: 3d\_placement.py)

\- read (file\_path: 3d\_models/ cam\_param)

• exec\_py\_scr (script: call placement skills)

3d recon object list

Scene Refinement

![](images/f5e632f51cb938a834cf4f7a640cf70e7d4c0a936c35e3f7ce90023c306538df.webp)

![](images/2d7a34a31a3c41fafd8f00a6c9f25b5e2be0204de962aaec220e9f3247cebd90.webp)

![](images/81161c2cc685a3268e690c4a7a6cbb651310d141521c71fb8d465797a81bedc3.webp)

![](images/671e294f69abf1a8b121df2a5d4c2fcabc2ab054e8473f5e5bb556e5a7a43655.webp)

![](images/c3d7cf7d219c15bb9d8ee35771c12474a454a2b1e08d9b52321f7f900d3f056e.webp)

for ( ) in a b c d

• /loop (6/15) running...

\- closeup render
(filename: render\_06.png)

\- objects refine
(current: object\_07.glb)
    pose (t, r)
    scale (dim, s)
    quality (mesh, tex)

\- terrain refine ↓ 4.8k
  - collision (c, p)
  - quality (mesh)

![](images/02956c371f2cd2634def0e7d36336653751e8da479e44715590342d26ea598c3.webp)

![](images/db88038c63765cd1cb5615a0caa871b54b16d554fcf5505ff3ea9c511457a204.webp)

![](images/0212719bea8c7fc4cc30861053ba7ded53699b54453d0584b8198785b5c27a2d.webp)

![](images/5799738ce6db9121924f6c2d662c20d57421734b5aa289b98558d2eec0cdde1d.webp)

![](images/d853a1faafa33baeed4cfeecad0d997feb78ceba76617bf28c0b14698ff3d6da.webp)  
Figure 1 Overview of WorldClaw. Given an open-ended text prompt, WorldClaw constructs an explicit, explorable, and editable 3D world through a three-stage global-to-regional pipeline. (1) Intent Analysis and Planning translates the prompt into a structured scene specification. (2) Global Terrain Generation establishes a region-aware terrain foundation with coherent geometry, appearance, and spatial semantics. (3) Regional Object Generation and Placement populates planned regions with editable 3D assets and refines their arrangements and interactions with terrain.

composed of an intent analysis agent and a scene planning agent. Together, they convert the open-ended user prompt into a structured scene specification P, which serves as the shared semantic interface for subsequent terrain construction and regional object generation.

Intent Analysis. Given the user prompt q, the intent analysis agent extracts and normalizes the constraints explicitly expressed by the user, including the scene type, theme and visual style, key regions and objects, spatial relationships, and user preferences. This stage only summarizes information already contained in the prompt and neither introduces new scene content nor completes unspecified attributes. By separating explicit constraint extraction from missing-information completion, it preserves the original user intent and provides reliable constraints for subsequent scene planning.

Scene-Level Planning. Conditioned on the original prompt and its explicit constraints, the scene planning agent resolves ambiguous descriptions while preserving the user requirements and completes unspecified information required by downstream generation modules according to a predefined scene-specification schema. The resulting scene plan is organized as

$$
\mathcal {P} = \left(\mathcal {R}, \mathcal {C} _ {\text { terrain }}, \mathcal {C} _ {\text { object }}\right),\tag{3}
$$

where R describes the major scene regions, their attributes, and their spatial relationships. The terrain specification $C_{terrain}$ describes the terrain types, landform characteristics, surface appearance, and terrain-associated assets required by each region, while the object specification $C_{object}$ specifies the required object categories, appearance attributes, approximate densities, and region-level spatial relationships. Global properties, including the scene theme, overall visual style, material preferences, and environmental atmosphere, are retained as shared attributes of the corresponding fields, ensuring that terrain and object generation follow consistent visual and semantic conditions.

This stage produces the structured scene specification required by subsequent scene construction, rather than directly generating terrain geometry or object instances. The resulting specification P serves as a shared set of semantic and spatial constraints, ensuring a consistent interpretation of the user intent, regional organization, visual style, and scene content across downstream modules.

### 2.2 Global Terrain Generation

Terrain is not only the geometric foundation of a 3D world, but also a global structure that organizes regional semantics, spatial hierarchy, surface appearance, and environmental content. Large-scale landforms determine the overall world shape, perceived scale, and explorable extent, while local relief and surface details further affect navigability, visual realism, and stylistic expression. However, many existing scene-generation pipelines simplify the ground as a planar or weakly varying support and organize scene content primarily by placing objects on top of it. Such planar assumptions cannot adequately represent geometrically expressive landforms, including mountains, canyons, dunes, and terraces, and limit the continuous yet semantically distinct organization of different regions.

WorldClaw therefore introduces a global terrain generation module that transforms the structured scene specification P produced by intent analysis and planning into a global terrain representation T. The module progressively realizes the terrain requirements through explicit, inspectable, and editable intermediate representations. It comprises three stages: terrain planning refines high-level semantic constraints into an executable terrain specification; terrain asset generation constructs a semantic layout map, reusable terrain-asset prototypes, and surface materials; and terrain generation and refinement instantiates these conditions as a renderable 3D terrain with region-aware semantics, composite landforms, surface appearance, and environmental details. The resulting T provides a shared geometric foundation and spatial semantics for subsequent regional content generation in Section 2.3.

#### 2.2.1 Terrain Planning

The structured scene specification P describes the regional composition, spatial relationships, and high-level terrain requirements of the target world, but does not yet provide all information required for direct terrain construction. For example, it may not fully specify region boundaries, world scale, landform parameters, asset densities, or material implementations. Directly generating terrain from such high-level constraints would require a single generative process to simultaneously perform semantic interpretation, missing-information completion, and spatial and geometric instantiation. Since the same semantic description may admit multiple plausible terrain designs, the result can appear visually reasonable while deviating from the desired regional relationships, landform hierarchy, or content composition. To bridge the gap between high-level scene semantics and executable terrain construction, we employ a terrain planning agent to produce a structured terrain specification.

Structured Terrain Specification. The terrain planning agent converts the terrain-related constraints in P into a structured terrain specification

$$
\mathcal {P} _ {\mathrm{terrain}} = (\mathbf {p} _ {\mathrm{layout}}, \mathbf {p} _ {\mathrm{asset}}, \mathbf {p} _ {\mathrm{material}}, \boldsymbol {\theta} _ {\mathrm{terrain}}),\tag{4}
$$

where $p_{layout}$ specifies region categories, relative positions, adjacency relationships, and approximate coverage; $p_{asset}$ describes terrain-associated asset categories, regional affinities, and target densities; $p_{material}$ defines the surface types, visual styles, and texture requirements of different regions; and $\theta_{terrain}$ contains numerical parameters such as world scale, region-specific base elevations, noise frequencies and amplitudes, geomorphic operators and their weights, and boundary-blending widths. We define a standardized schema for these components so that $P_{terrain}$ serves as an explicit interface among terrain planning, asset generation, and geometric construction.

Tool-Augmented Planning. When the scene specification contains concepts that require external knowledge, the agent invokes a search tool to retrieve relevant references. When textual constraints are insufficient to express complex spatial relationships or visual styles, the agent additionally generates a scene concept image $I_{concept}$ as visual conditioning for landform composition, regional layout, and artistic style. The retrieved references and concept image supplement $P_{terrain}$ without replacing explicit user constraints; $I_{concept}$ is subsequently used as an optional condition for terrain asset generation and regional planning.

#### 2.2.2 Terrain Asset Generation

To convert the textual terrain specification into explicit visual and geometric conditions, the terrain asset generation agent takes $P_{terrain}$ and the optional concept image $I_{concept}$ as conditions and produces

$$
\mathcal {A} _ {\mathrm{terrain}} = (\mathbf {I} _ {\mathrm{layout}}, \mathcal {I} _ {\mathrm{asset}}, \mathcal {O} _ {\mathrm{asset}}, \mathcal {M} _ {\mathrm{terrain}}),\tag{5}
$$

where $I_{layout}$ is a scene layout map that constrains regional distributions, $I_{asset}$ is a set of representative asset images, $O_{asset}$ is a set of 3D assets intended for subsequent global scattering, and $M_{terrain}$ is a set of materials defining surface appearance. These intermediate assets are constructed using image, 3D, and material generation capabilities and serve as explicit inputs to subsequent terrain construction. Both $I_{layout}$ and $I_{asset}$ are generated by GPT-Image-2 [62]

Scene Layout Map. Indoor-scene generation commonly represents spatial layouts using floor plans or structured room representations $[65, 90]$. These representations are designed primarily for regular walls and approximately planar regions and are therefore not directly suited to natural terrain with curved boundaries and irregular shapes. We instead generate a global semantic layout map $I_{layout}$ from $p_{layout}$, using distinct colors to encode predefined terrain categories. The layout map converts textual descriptions of region categories, relative positions, adjacency relationships, and coverage into a unified 2D spatial partition, which is subsequently used for region-mask extraction, height-field generation, material assignment, and asset scattering.

Terrain Asset Prototypes. For environmental elements that are repeatedly instantiated across the global terrain, this stage generates reusable 3D asset prototypes without determining instance-specific positions, scales, or orientations. Given the asset requirements $p_{asset}$, the agent first generates a representative image set $I_{asset}$, including terrain-associated categories such as rocks, vegetation clusters, and landform attachments. The system then uses the image-to-3D capability of Hunyuan3D[32, 38] to convert these references into the reusable 3D asset-prototype set $O_{asset}$, which provides geometric candidates for subsequent environmental scattering.

Terrain Materials. To balance expressive local surfaces with scalable large-area coverage, we employ two complementary pathways, namely generative texture synthesis and procedural material generation, to construct $M_{terrain}$ according to $p_{material}$. The generative pathway produces texture channels such as albedo, normal, and roughness maps for local surfaces with complex appearance or irregular details. The procedural pathway programmatically assembles Blender material nodes to create tileable and parameter-adjustable surface materials for large-scale regions. Materials from both pathways are associated with the semantic regions in $I_{layout}$, ensuring consistency between regional organization and surface appearance.

#### 2.2.3 Terrain Generation & Refinement

![](images/94bb32f385fdcdf9791f19cf329f1ddab226a0333dfd3e06d74ca5d153e03c63.webp)  
Figure 2 Overview of global terrain generation and refinement.(a) Initial Height-Field Generation constructs composite terrain geometry from the semantic layout map and region-specific terrain parameters and assigns materials to the corresponding regions.(b) Global Terrain Asset Scattering instantiates terrain-associated assets according to regional semantics and local surface conditions.(c) Terrain Refinement renders, inspects, and locally edits the terrain to correct geometric transitions, material scales, asset distributions, and rendering artifacts.

Given the structured terrain specification $P_{terrain}$ and the intermediate asset package $A_{terrain}$, the terrain generation agent constructs the global terrain representation T. The representation comprises terrain geometry, regional semantics, surface materials, and scattered terrain-associated assets. The process consists of initial height-field generation, global terrain asset scattering, and terrain refinement.

Initial Height-Field Generation. As illustrated in Fig. 2(a), the agent parses the scene layout map $I_{layout}$, maps its color codes to predefined terrain categories, and extracts a mask for each region r. Boundary smoothing produces normalized soft weights $\tilde{m}_{r}$, allowing height-field generation, material assignment, and subsequent asset scattering to share the same semantic partition. Given the region-level terrain parameters $\theta_{terrain}$, the global height field is represented as

$$
H (\mathbf {x}) = \sum_ {r} \widetilde {m} _ {r} (\mathbf {x}) \left[ h _ {r} + \sum_ {k} w _ {r, k} N _ {r, k} (\mathbf {x}) + \sum_ {j} \alpha_ {r, j} G _ {r, j} (\mathbf {x}) \right],\tag{6}
$$

where x denotes a 2D position in the terrain domain, $h_{r}$ is the base elevation of region r, $N_{r,k}$ is a noise component at a particular spatial frequency, $G_{r,j}$ is a geomorphic operator such as peak, dune, terrace, or erosion, and $w_{r,k}$ and $\alpha_{r,j}$ control the respective contributions of noise and geomorphic operators [64]. Region-specific composition allows different landforms to form a continuous composite height field with irregular boundaries, while explicit scale parameters allow the same construction logic to accommodate different spatial extents. The same regional weights are subsequently used to assign and blend materials from $M_{terrain}$ over the corresponding surfaces.

Global Terrain Asset Scattering. After establishing the base terrain geometry, the system supplements it with mid-scale environmental details using reusable prototypes from $O_{asset}$, as illustrated in Fig. 2(b). This stage handles only basic elements closely associated with terrain and ecological distributions, such as rocks, vegetation clusters, and landform attachments. Objects with explicit functions, instance identities, or complex spatial relationships are deferred to the subsequent regional object generation stage. For each terrain-asset category, the agent samples candidate locations within the corresponding layout masks according to the regional affinities and target densities in $p_{asset}$. Local elevation, slope, and surface normals are then used to filter or adjust the sampled instances. Their final scales and orientations are adapted to the local surface to reduce floating, penetration, and unnatural distributions.

Terrain Refinement. As illustrated in Fig. 2(c), the initial terrain may still contain abrupt regional transitions, inconsistent landform scales, mismatched texture proportions, unnatural asset distributions, or local rendering artifacts. Powered by BlenderMCP [1], the terrain refinement agent re-renderers the scene from predefined viewpoints, inspects its geometry, materials, scattering results, and rendering configuration, and performs localized corrections according to the detected issues. Editable variables include region-specific terrain parameters, boundary blending, material texture scales, asset densities and transforms, and, when necessary, environment lighting and rendering settings. The loop continues until no substantial issue is detected or a predefined iteration budget is reached, improving local geometry and visual quality while preserving the semantic layout and global spatial organization.

### 2.3 Regional Object Generation and Placement

Section 2.2 constructs a global terrain with explicit region-level semantics, but primarily focuses on large-scale landforms, basic surface appearance, and terrain-associated elements, leaving fine-grained scene objects with explicit functions and spatial relationships uninstantiated. To populate selected regions while preserving the global terrain structure, we introduce a regional object generation and placement module. The module combines the scene specification P from Section 2.1 with the generated terrain T, and plans, generates, and edits only those regions that require further development. This regionalized formulation avoids processing the complete scene in a single pass and provides fine-grained control over regional functions, object compositions, spatial layouts, and visual styles. The overall process comprises regional planning, object generation and placement, and scene refinement.

#### 2.3.1 Regional Planning

The region set R and object requirements $C_{object}$ in the scene specification describe the global regional organization and high-level object requirements, but do not yet determine which regions should be refined or provide executable regional object configurations. The regional planning agent therefore jointly examines P and T, prioritizes regions with uninstantiated object requirements whose local terrain can support the requested functions, selects a subset $R^{+} \subseteq R$ for further development, and refines the scene-level constraints into

$$
\mathcal {P} _ {\text {regional}} = \left\{\left(r, \phi_ {r}, \mathcal {C} _ {r} ^ {\text {object}}, \mathbf {p} _ {r} ^ {\text {spatial}}, \mathbf {p} _ {r} ^ {\text {appearance}}\right) \mid r \in \mathcal {R} ^ {+} \right\},\tag{7}
$$

where each tuple, denoted $P_{r}$, corresponds to a selected region $r \in R^{+}$: $\phi_{r}$ denotes its functional role, $C_{r}^{object}$ specifies the categories, counts, and densities of objects to be introduced, $p_{r}^{spatial}$ describes object–object and object–terrain relationships, and $p_{r}^{appearance}$ defines region-level appearance and style requirements. Regional planning completes only the region-level information that remains uninstantiated in the scene specification, while preserving the existing region semantics and relationships in R. When textual constraints are insufficient to specify the desired appearance, the optional concept image $I_{concept}$ supplements the regional specification as a visual reference without replacing explicit constraints derived from the user intent. Consequently, $P_{regional}$ serves as an explicit interface between global scene planning and subsequent object generation and placement.

#### 2.3.2 Object Generation & Placement

To support controllable object generation and placement over the generated terrain, we decompose this stage into three sequential and reusable skills: region composition, object generation, and object placement. Region composition produces a terrain-conditioned 2D layout prior, object generation separates and reconstructs individual instances from the composition image, and object placement recovers their positions, scales, and orientations in the terrain coordinate system. For each region r, this stage produces an object set

$$
\mathcal {O} _ {r} = \left\{\left(M _ {i}, \mathcal {U} _ {i}, T _ {\mathrm{place}} ^ {i}\right) \right\} _ {i = 1} ^ {n _ {r}},\tag{8}
$$

where $M_{i}, U_{i}$, and $T_{place}^{i}$ denote the geometry, appearance attributes, and placement transformation of object i, respectively. By coordinating the three skills, the regional agent progressively converts $P_{r}$ into a 3D object layout consistent with both the synthesized composition and the underlying terrain, while retaining an instance-level representation for subsequent editing and refinement.

Region Composition. For each selected region r, the agent first renders the existing terrain and records the associated camera parameters $\kappa_{r} = (K_{t}, E_{t})$, producing a terrain image $I_{r}^{terrain}$. In contrast to directly synthesizing an isolated regional image, this rendering preserves local topography, material appearance, viewing direction, and surrounding spatial context. The agent then converts $P_{r}$ into a structured regional prompt and generates a region composition image conditioned on the terrain rendering, regional specification, and optional concept image:

$$
\mathbf {I} _ {r} ^ {\mathrm{comp}} = \mathcal {G} _ {\mathrm{image}} \left(\mathbf {I} _ {r} ^ {\mathrm{terrain}}, \mathcal {P} _ {r}, \mathbf {I} _ {\mathrm{concept}}\right).\tag{9}
$$

The terrain rendering and camera parameters provide explicit guidance for retaining the underlying topography and viewpoint, while the regional specification controls the categories, styles, densities, and spatial relationships of newly introduced content. The composition $I_{r}^{comp}$ is not treated as final 3D geometry; instead, it serves as an explicit 2D layout prior that jointly constrains object appearance and spatial organization in the subsequent reconstruction and placement stages.

Object Generation. The region composition typically contains multiple objects with substantially different scales and poses. Reconstructing the complete image as a single 3D scene makes it difficult to preserve instance-level reconstruction quality, separate object boundaries, and recover accurate placements. We therefore employ text-guided SAM3 [6] to extract individual 2D object instances from $I_{r}^{comp}$. In addition to full-image inference, overlapping sliding-window inference improves recall across object scales. Local predictions are mapped back to the region-composition image coordinate system and then deduplicated and merged according to semantic labels and spatial overlap.

For each segmented instance i, we construct an object-centric image $I_{i}$ and mask $S_{i}$ by cropping and enlarging its corresponding region. Let $A_{i}$ denote the homogeneous affine transformation from the region-composition coordinates to the object-centric image coordinates. Given the regional terrain-camera intrinsics $K_{t}$, the equivalent intrinsics after cropping are

$$
\widehat {K} _ {i} = A _ {i} K _ {t}.\tag{10}
$$

In homogeneous image coordinates, a pixel in the object-centric image can be mapped back to the region composition using $A_{i}^{-1}$. Because cropping and resizing modify only the image coordinate system, the camera extrinsics remain $E_{t}$. Recording $A_{i}$ and $\widehat{K}_{i}$ therefore preserves the original image location and its geometric relationship with the terrain camera when a small object is enlarged.

SAM3D [12] then takes $I_{i}$ and $S_{i}$ as input and predicts an object mesh $M_{i}$, appearance attributes $U_{i}$, a local-to-object-camera transformation $T_{l2c}^{i}$, and reconstruction-camera intrinsics $K_{i}^{o}$. We distinguish the cropped terrain camera from the object reconstruction camera internally estimated by SAM3D. Let $M_{i}^{c} = T_{l2c}^{i} M_{i}$ denote the reconstructed mesh in the object-camera space. Because single-view reconstruction may introduce scale deviations, we perform image-space scale calibration. Let $\mathcal{B}(\mathbf{I})$ denote the ratio between the foreground bounding-box area and the image area, and let $b_{i}^{\mathrm{ref}} = \mathcal{B}(\mathbf{I}_{i})$. We iteratively adjust a scale factor $\lambda_{i}$ about the mesh center until

$$
- \epsilon_ {i} ^ {-} \leq \mathcal {B} (\Pi (K _ {i} ^ {o}, \lambda_ {i} M _ {i} ^ {c})) - b _ {i} ^ {\mathrm{ref}} \leq \epsilon_ {i} ^ {+},\tag{11}
$$

where $\Pi(\cdot)$ denotes rendering projection, and $\epsilon_{i}^{-}$ and $\epsilon_{i}^{+}$ control the tolerances for under- and over-projection, respectively. The asymmetric tolerance more strongly suppresses oversized reconstructions while allowing slight under-coverage caused by segmentation boundaries and single-view ambiguity. This calibration corrects the reconstructed scale within the object-camera coordinate system; the subsequent placement scale transfers the calibrated object from the object-camera coordinate system to the terrain-camera coordinate system.

Object Placement. After generating each object, we recover its 3D placement using a pair of corresponding rays from the object reconstruction camera and the regional terrain camera. We first cast a ray through the object-center pixel and intersect it with the camera-space mesh $M_{i}^{c}$, obtaining an object reference point $P_{o}$ and its depth $Z_{o}$. The focused-image center is then mapped back to the region composition using $A_{i}^{-1}$, and a second ray is cast from the terrain camera through the mapped pixel. The nearest positive intersection with the terrain mesh $M_{t}$ defines the target terrain anchor $P_{t}$ and its depth $Z_{t}$. Because $\widehat{K}_{i} = A_{i} K_{t}$ and the extrinsics remain unchanged, the ray from the focused-image center is geometrically equivalent to this inverse-mapped ray. This property allows high-resolution object reconstruction without sacrificing subsequent placement accuracy.

Under the assumptions of approximately square pixels and locally uniform perspective scaling, the initial 3D scale that preserves the apparent object size between the object-camera and terrain-camera coordinate systems is

$$
s _ {i} = \frac {Z _ {t}}{Z _ {o}} \frac {f _ {i} ^ {o}}{\widehat {f _ {i}}},\tag{12}
$$

where $f_{i}^{o}$ denotes the focal length of the object reconstruction camera, while $\widehat{f}_{i}$ is obtained directly from the equivalent intrinsics $\widehat{K}_{i}$. Let $R_{i}$ denote the relative rotation determined by the two camera extrinsics. For a mesh retained in the local coordinate system of SAM3D, the complete placement transformation is

$$
T _ {\mathrm{place}} ^ {i} = \left[ \begin{array}{c c} s _ {i} R _ {i} & P _ {t} - s _ {i} R _ {i} P _ {o} \\ \mathbf {0} ^ {\top} & 1 \end{array} \right] T _ {l 2 c} ^ {i}.\tag{13}
$$

The translation term maps $P_{o}$ exactly to $P_{t}$. If $T_{l2c}^{i}$ has already been baked into the exported mesh vertices, the rightmost $T_{l2c}^{i}$ is omitted to avoid a duplicate transformation. Finally, to reduce slight floating caused by mesh discretization and single-view depth errors, we jointly search the anchor depth and isotropic scale along the terrain-camera ray while preserving the 2D projection. The search terminates when the contact ratio between the bottom object voxels and terrain reaches a threshold; otherwise, the candidate with the highest contact ratio is retained.

#### 2.3.3 Scene Refinement

![](images/d29628e1b98c6f5b987cdbfab511f3db049a5bdc5a67a5bd738faf213ca3eb2e.webp)  
Figure 3 Scene refinement. (a) Object Refinement processes objects from a report queue, evaluates pose, mesh quality, and scale against semantic and regional context, applies targeted edits, and verifies the result through re-rendering. (b) Terrain Refinement examines support-surface quality and object-terrain collisions, applies local co-deformation to defects such as floating, and updates the report after re-rendering.

Although the preceding stages provide independent object meshes and their initial terrain-aligned placements, a regional scene may still contain inconsistent object scales or poses, insufficient local geometry or appearance quality, and object-terrain contact defects such as floating, excessive penetration, or unstable support. We therefore introduce a scene refinement agent that connects to a 3D engine such as Blender through an executable interface such as the Model Context Protocol (MCP). As shown in Fig. 3, the agent maintains a task queue consisting of diagnostic renders and status reports, and performs object refinement followed by terrain refinement.

Object Refinement. As illustrated in Fig. 3(a), for each pending object, the agent evaluates pose, mesh quality, and scale using its semantic category and geometric properties together with the design and object composition of the surrounding region. Objects with inconsistent scales or implausible orientations are corrected by updating their placement transformations. For SAM3D reconstructions with insufficient geometry or appearance quality, we further condition Hunyuan3D on both the scale-calibrated coarse mesh and the object-centric image. The coarse mesh provides a structural constraint, while the image supplies shape and appearance cues, allowing Hunyuan3D [32, 38] to improve local surface geometry and generate higher-quality textures or PBR materials while limiting unintended changes to object identity and overall shape. The refined asset inherits the existing $T_{\mathrm{place}}^i$, and can therefore replace the coarse reconstruction without repeating placement. The agent then re-renders the processing object and updates its report until pose, mesh quality, and scale pass the corresponding checks.

Terrain Refinement. Once all objects in the pending queue have been refined, the agent proceeds to terrain refinement. As shown in Fig. 3(b), this stage evaluates terrain-surface quality together with object-terrain collision and contact, focusing on floating, excessive penetration, and unstable support. When a defect is detected, the agent performs object-terrain co-deformation within the local support region. Depending on the object category and contact state, the object may be vertically repositioned or partially embedded, while the supporting terrain is locally displaced, flattened, or smoothed to conform to the object footprint. All modifications are restricted to the support region to preserve the global landform and neighboring terrain structures. After each edit, the agent re-renders the scene from diagnostic viewpoints and updates the terrain report according to the support-surface and collision checks. Refinement continues until the current task passes the checks or reaches the predefined iteration budget.

## 3 Experiments

In this section, we first report the implementation details of WorldClaw, including the foundation models, scene-construction configuration, refinement settings and rendering setup. We then present qualitative results across diverse open-world prompts from both global orbit and local walk views. Finally, we compare WorldClaw with representative text-driven 3D scene generation methods.

### 3.1 Implementation Details

WorldClaw uses Claude Opus 4.8 [2] as the underlying agent model. We develop a set of task-specific agent skills that extend the agent with the pretrained foundation models (GPT-Image-2, SAM3, SAM3D, and Hunyuan3D) and executable 3D tools required for scene generation. During object quality refinement based on HunYuan3D, we provide $2048 \times 2048$ PBR texture maps for large objects and $1024 \times 1024$ maps for small objects. All experiments are run on a server equipped with 4 NVIDIA H20 GPUs. Terrain generation, object generation and placement, scene refinement and image rendering are conducted in Blender 5.1.1.

### 3.2 Qualitative Results

Figures 4–7 show four representative worlds generated from open-ended prompts: a tropical pirate island, a river canyon with tribal settlements, a desert battlefield, and a snow-covered mountain valley with futuristic facilities. The cases span different terrain structures, scene scales, content densities, and visual styles. Each figure contains the input prompt, a global view, regional views, and walk views followed by their instance, depth, and normal rendering images.

The global orbit views highlight the diversity of the generated world structures. The tropical island contains irregular coastlines and separated land regions; the canyon is organized around a continuous river and

![](images/871a695ee68229a46b5d55c90acd885c7d63d19f085b252b9988ab24902239e7.webp)

Please create a tropical island that serves as a pirate stronghold, inspired by the adventurous atmosphere of One Piece.

![](images/13e6b9bf77600fc25aed649744be2e037c6c65271906e35460bebda5167c1263.webp)  
Figure 4 Tropical pirate stronghold. An island terrain organizes dense vegetation, settlements, docks, and ships into distinct coastal regions. The figure presents the global composition, regional close-ups, local walk views, and their corresponding instance, depth, and normal renderings.

![](images/fb9dc7b6a9bc6fa16e8680f504deee434eb01a2e450ebdc4d353b3476f3c060c.webp)

Please create a canyon scene with a river flowing through the entire canyon. Primitive tribal villages are scattered along the surrounding cliffs and valley floor.

![](images/fe17fe6aaeab4d14c73d89772f450671985fd72bf4b3a0fdadffbe746e61fdd2.webp)  
Figure 5 Canyon with tribal settlements. A continuous river connects the canyon, valley floor, vegetation, and settlement regions across substantial elevation changes. Global and regional views are complemented by local walk views and the corresponding instance, depth, and normal renderings.

![](images/00376697fd2783912bb9e4e36cbe35c24c185ef93c7eab3ff042d4e36306c190.webp)

Please create a desert battlefield inspired by PUBG's desert maps, designed as an open environment suitable for large-scale PvP combat.

![](images/6812a967df2619016f6aaa00d8689119a6ab64f26d85b4cdc3eb1635c1bacbb6.webp)  
Figure 6 Thrilling battlefield in the desert. Layered rocky landforms surround open combat areas and populated compounds containing buildings, defensive structures, and vehicles. The figure shows the global and regional organization together with local walk views and their instance, depth, and normal renderings.

![](images/6efa937abb19995bc438a034ccd2b8d6f9e3302b612892511270ca91295cfef0.webp)

Please create a realistic snow-covered mountain valley inspired by the style of Command & Conquer: Red Alert, featuring a variety of futuristic high-tech buildings scattered throughout the landscape.

![](images/625efe45246b2ba79cc66971f8db36336aa4856be754ca2ccf835f77731932e1.webp)  
Figure 7 Snow-covered mountain valley with style of Command & Conquer: Red Alert. The enclosing mountain terrain contains multiple regions populated with futuristic facilities, communication structures, and vehicles. Global, regional, and local walk views are shown with the corresponding instance, depth, and normal renderings.

substantial elevation variation; the desert combines broad open areas with layered rocky landforms; and the snow-covered scene forms an enclosed mountain valley containing multiple functional regions. These examples show that WorldClaw can express different landform compositions within a coherent terrain foundation, rather than constructing the world as a collection of disconnected local scenes.

The local walk views further reveal region-specific content, including settlement buildings, vegetation, docks, defensive structures, communication facilities, and vehicles. Their distributions vary according to the terrain and function of each region, while open areas are retained where required by the scene design. The corresponding instance, depth, and normal renderings expose the independent scene components, terrain relief, and explicit object surfaces. The final scenes generally maintain plausible object scales, orientations, and object-terrain contacts over both approximately level and sloped surfaces. Together, these visualizations are consistent with the explicit representation of WorldClaw, in which the global terrain and regional objects remain independently manageable textured meshes.

### 3.3 Qualitative Comparison

As shown in Fig. 8, we qualitatively compare SynCity [18], Marble [87], MajutsuCity [31], WorldGen [80], GPT 5.6 Sol [61] and WorldClaw. For each method, we show four immersive walk views covering different parts of the generated world.

Terrain and Region Organization. We first compare the geometric expressiveness of the generated terrain and the spatial organization of semantically different regions. SynCity supports scene-scale synthesis through block-wise 3D latents, although its generated regions exhibit weaker long-range organization and less clearly articulated transitions between terrain types. Marble achieves high visual richness in individual views, but the displayed terrain lacks explicit region-level organization. MajutsuCity yields structured building and asset layouts, but its city-oriented design emphasizes instance arrangement over large-scale landform construction, leading to comparatively regular ground geometry. WorldGen produces a coherent and traversable village environment, but its displayed views are dominated by relatively flat and homogeneous terrain. GPT-5.6 Sol demonstrates that a coding agent equipped with structured planning and domain-specific skills can construct a complete terrain-and-object layout. However, its terrain is realized using relatively simple geometric forms, resulting in less expressive landforms and coarser transitions between regions. In contrast, WorldClaw uses a semantic layout map to construct a continuous global terrain, producing pronounced elevation variation and semantically distinct yet spatially connected regions.

Content Richness and Prompt Alignment. We next assess the richness of the generated scene content and its semantic alignment with the input prompt. SynCity captures the overall medieval theme, but some local regions contain relatively coarse or highly repeated structures, reducing the specificity of the generated content. Marble produces visually rich individual views, but its content is dominated by buildings and vegetation, with comparatively few object categories. This results in lower scene diversity and weaker coverage of the requested elements. MajutsuCity produces well-arranged buildings and assets, reflecting its strength in instance-level layout generation; however, its content remains primarily organized around urban structures and therefore aligns less closely with the requested village setting. WorldGen generates detailed local structures and coherent village content, but exhibits relatively limited content variation across the displayed views. GPT-5.6 Sol captures the main semantic elements of the prompt, but represents many objects using simplified or repeated geometry with limited surface detail and stylistic variation. Although the resulting scene contains the requested content, its assembled, blockout-like appearance is less visually polished. WorldClaw retains open terrain where required and selectively introduces settlements, vegetation, animals, and environmental objects into different regions. This results in richer content variation and closer alignment between the requested scene elements and their regional functions.

Free-Viewpoint Appearance and Scene Representation. The four ground-level views further reveal differences in geometric stability and scene representation. SynCity produces a persistent 3D representation, although its block-wise generation can result in coarse local geometry and visible inconsistencies between neighboring regions. Marble maintains high visual fidelity within a limited spatial neighborhood, but its quality degrades as the camera moves over longer distances. Distant regions exhibit increasingly incomplete

![](images/0062c3889e11ca06d4c75c8deaa11bc2a68bbeb5e762876224aeb4403b00ed80.webp)  
Figure 8 Qualitative comparison with the representative text-driven 3D scene generation methods. All methods are conditioned on prompts that share the same medieval-village theme and comparable scene requirements, with the wording adapted when necessary to each method's input format.

or distorted geometry, while close-range views can expose discrete Gaussian primitives and unstable surfaces. Both SynCity and Marble represent the generated output primarily at the scene level and do not expose independently controllable object assets. MajutsuCity retains independently controllable assets, but its free-viewpoint results are more strongly shaped by its regular city layouts. WorldGen produces explicit textured meshes and maintains stable local structures across traversable views, making it the closest baseline to WorldClaw in terms of downstream usability. GPT-5.6 Sol also produces explicit 3D geometry and independently controllable objects. Nevertheless, its simplified object geometry, basic materials, and limited visual coherence reduce the fidelity and aesthetic quality of the walk views. WorldClaw combines an explicit global terrain with independently reconstructed and placed object meshes. Consequently, the displayed views preserve both large-scale terrain structure and populated local content while retaining instance-level editability.

## 4 Related Work

3D scene generation has attracted increasing attention in computer vision and graphics $[20, 77, 85]$. In this section, we review representative studies on static 3D scene generation and categorize existing methods into four paradigms: procedural generation (Section 4.1), visual-prior-based generation (Section 4.2), native 3D generation (Section 4.3), and LLM-driven generation (Section 4.4).

### 4.1 Procedural 3D Scene Generation

Procedural generation synthesizes scene content through predefined algorithms, rules, and executable programs, and has long served as a fundamental paradigm for virtual environment creation. According to the evolution of generation paradigms, existing procedural approaches can be broadly categorized into classical procedural generation and LLM-guided procedural generation.

Classical procedural generation. Classical procedural methods construct virtual environments by explicitly encoding generation rules, stochastic models, or grammar-based algorithms. They have been extensively applied to the synthesis of terrains $[23, 59]$, vegetation $[15, 84]$, and buildings and cities $[58, 63, 86]$, and have become a standard content-generation technique in games, films, simulation, and virtual-world creation $[25, 75]$. Owing to their controllability, scalability, and repeatability, procedural methods are also well suited for constructing synthetic datasets with automatically generated geometry, materials, and annotations for computer vision. Representative examples include the Infinigen series: Infinigen $[67]$, which procedurally synthesizes natural environments containing terrains, vegetation, animals, and materials; Infinigen Indoors $[68]$, which extends the framework to complete indoor environments; and Infinigen-Articulated $[34]$, which further introduces articulated assets with physical properties and simulator-ready annotations.

LLM-guided procedural generation. Recent advances in large language models (LLMs) and multimodal foundation models have enabled procedural generation to be driven by natural language and visual conditions. Rather than manually specifying procedural parameters, these methods employ LLMs to interpret user intent, organize generation workflows, and coordinate procedural modules. CityX $[107]$ and SceneX $[110]$ utilize LLM planners and multi-agent systems to orchestrate procedural pipelines for large-scale urban scenes and natural environments. LatticeWorld $[17]$ translates multimodal instructions into symbolic layouts and environmental configurations that are executed in Unreal Engine, while LandCraft $[53]$ combines semantic layouts, height maps, and procedural terrain modules to synthesize structured landscapes. Compared with classical procedural generation, these methods substantially improve semantic controllability and automation. Nevertheless, scene synthesis still fundamentally depends on predefined procedural operators and handcrafted generation modules, limiting the flexibility and generality of procedural world construction.

### 4.2 Visual-Prior-Based 3D Scene Generation

Visual-prior-based methods leverage pretrained image or video generative models to synthesize visual observations and lift them into 3D through depth estimation, geometric reprojection, multi-view fusion, or explicit representation optimization. Based on their dominant scene-construction strategies, existing methods can be broadly organized into progressive scene expansion, global scene initialization, structured scene generation, and video-guided world generation.

Progressive scene expansion. One line of research progressively synthesizes and integrates visual observations along camera trajectories to extend scene coverage and construct an explorable 3D environment. Infinite

Nature [49], InfiniteNature-Zero [44], Persistent Nature [8], and DiffDreamer [5] primarily focus on extending natural scenes over long-range camera motion. SceneScape [21] combines text-conditioned view synthesis with monocular depth estimation to generate geometrically consistent long-term views, while WonderJourney [104] constructs sequences of diverse yet semantically connected point-cloud scenes. ScenePainter [89] further improves long-range consistency by mitigating semantic drift during successive scene expansion.

Other methods following this incremental construction paradigm place greater emphasis on integrating generated observations into a persistent scene-level representation. Text2Room $[26]$ progressively synthesizes RGB-D observations from selected viewpoints and fuses the resulting geometry into a seamless textured mesh of an indoor environment. LucidDreamer $[13]$ alternates between image inpainting, depth-based point-cloud expansion, and geometric alignment before optimizing the accumulated observations as a unified 3D Gaussian scene. RealmDreamer $[74]$ similarly constructs a forward-facing 3D Gaussian representation using diffusion-based inpainting and monocular depth supervision. WonderTurbo $[60]$ accelerates incremental geometry and appearance construction through efficient depth completion, Gaussian updates, and lightweight diffusion inpainting. Beyond individual environments, WonderWorld $[105]$ enables low-latency, user-controlled expansion of connected 3D scenes, whereas Infinicity $[47]$, CityDreamer $[91]$, and GaussianCity $[92]$ extend generative scene construction toward large-scale urban environments.

Global scene initialization. Rather than constructing a scene solely through sequential extrapolation, another line of work first establishes a globally coherent visual proxy, typically in the form of an omnidirectional panorama, and subsequently lifts it into 3D. PERF [81] represents an early attempt to reconstruct a panoramic neural radiance field from a single panorama by combining panoramic depth estimation with progressive RGB-D inpainting. More recent methods combine generative panoramic priors with efficient 3D Gaussian Splatting. FastScene [56] generates a text-conditioned indoor panorama, synthesizes additional observations through progressive inpainting, and reconstructs the environment using panoramic Gaussian splatting. DreamScene360 [111] generates a globally coherent panorama and lifts it into an unconstrained 3D Gaussian scene. HoloDreamer [108] employs a high-resolution equirectangular panorama as a holistic scene initialization and adopts a two-stage Gaussian reconstruction process to produce view-consistent, enclosed 3D worlds. SceneDreamer360 [43] further improves text-conditioned panoramic generation and introduces point-cloud-based initialization for spatially consistent panoramic Gaussian reconstruction.

Beyond direct panoramic lifting, LayerPano3D $[95]$ and Scene4U $[30]$ decompose panoramic observations into multiple depth or semantic layers to recover occluded content and obtain more structured scene representations. HunyuanWorld 1.0 $[78]$ further integrates panoramic generation, geometric reconstruction, and semantic scene decomposition into a unified framework for producing explorable and structured 3D environments. Global initialization provides a more coherent scene-level prior and reduces the long-range drift associated with sequential extrapolation.

Structured scene generation. More recent methods seek to construct scenes as collections of semantically meaningful instances or independently manageable 3D components, rather than representing the entire environment as a single mesh or 3D Gaussian. General image-to-3D models such as SAM3D $[12]$ provide open-set object reconstruction priors that can be applied to individual scene elements. MIDI $[29]$ extends pretrained object-generation priors to jointly generate multiple 3D instances while modeling their interactions and spatial relationships. SceneTransporter $[82]$ similarly recovers multiple scene entities and their structural arrangements from visual observations.

A modular line of research explicitly decomposes scene construction into object-level stages. SceneMaker $[73]$ separates object de-occlusion, 3D generation, and pose estimation to improve open-set scene construction under severe occlusion. CAST $[100]$ and related approaches recover individual objects together with their spatial configurations, while Sketch2Scene $[93]$ extracts semantic components and layout information from a generated isometric image and instantiates the resulting scene through a procedural game-engine pipeline. Other methods incorporate hierarchical parsing, background reconstruction, and structural or physical constraints to obtain independently editable or replaceable scene components $[16, 71]$. WorldGen $[80]$ combines language-based layout reasoning, procedural blockouts, navigation constraints, reference-image generation, holistic reconstruction, scene decomposition, and object-level enhancement to produce traversable and editable 3D worlds compatible with standard game engines. Compared with monolithic scene representations, these methods provide stronger support for instance-level manipulation and downstream interaction.

Video-guided world generation. Video generative models provide temporally coherent visual observations under continuous camera motion, offering denser multi-view evidence for static 3D scene construction. Scene Splatter $[106]$ uses video diffusion to synthesize consistent novel views and iteratively refine a global 3D Gaussian representation, whereas Wonderland $[45]$ directly predicts a 3D scene representation from camera-conditioned video latents. To enlarge the range of exploration, WorldExplorer $[72]$ coordinates multiple autoregressive camera trajectories using persistent scene memory, while FlexWorld $[11]$ progressively integrates generated observations through geometry-aware fusion. More recently, HY-World 2.0 $[33]$ unifies video-based world expansion with feed-forward 3D reconstruction in a multi-modal world model, using video diffusion to generate extended scene observations and WorldMirror 2.0 $[52]$ to recover geometrically consistent 3D world representations from multi-view images or videos.

### 4.3 Native 3D Scene Generation

Native 3D methods directly model scene geometry or its latent 3D representations without relying on lifting independently generated visual observations, thereby avoiding the geometric ambiguities and structural inconsistencies introduced by image- or video-based reconstruction. According to their scene generation strategies, existing methods can be broadly categorized into holistic scene generation, progressive scene expansion, and synchronized scene generation.

Holistic scene generation. Early native 3D methods directly synthesize complete scenes within a predefined spatial extent. DiffInDScene $[36]$ generates global occupancy using cascaded sparse diffusion and reconstructs indoor details through overlapping TSDF blocks. XCube $[69]$ adopts hierarchical sparse-voxel diffusion to improve scene resolution and semantic attribute capacity. Frankenstein $[94]$ jointly decodes multiple semantic signed distance fields from a shared tri-plane representation, preserving separable indoor components, while L3DG $[70]$ introduces diffusion in a compressed 3D Gaussian latent space for renderable room generation. For outdoor environments, CADD $[27]$ and CymbaDiff $[46]$ synthesize semantic scene volumes through multi-scale discrete diffusion, sparse absorbing refinement, and structured spatial sequence modeling. More recently, NuiWorld $[40]$ represents varying numbers of scene chunks as variable-length latent sequences, enabling more flexible scene extents while still generating all chunks jointly within a single global generative process. Although these methods produce globally consistent scene representations, their generation capacity remains coupled to a predefined spatial support.

Progressive scene expansion. Progressive methods relax the fixed-scene assumption by formulating scene generation as conditional 3D continuation. Starting from a seed region, they repeatedly synthesize neighboring scene content conditioned on previously generated geometry. BlockFusion [88] constrains overlapping latent tri-planes with known scene content throughout reverse diffusion, enabling iterative extrapolation of new mesh blocks. SceneFactor [4] decomposes scene generation into semantic latent outpainting followed by geometry refinement through unsigned distance fields, while SemCity [41] progressively extends outdoor semantic voxel fields via tri-plane manipulation. NuiScene [39] instead explicitly learns conditional distributions between neighboring vector-set scene chunks, avoiding repeated diffusion resampling during inference. WorldGrow [42] further introduces object-level structured latents and performs coarse-to-fine 3D block inpainting to jointly generate geometry and appearance. GaussianGPT [79] serializes quantized 3D Gaussians into autoregressive tokens, supporting unified scene generation, completion, and continuation. Although progressive generation enables scalable scene expansion, its locally conditioned synthesis remains generation-order dependent and may accumulate layout drift and long-range semantic inconsistencies.

Synchronized scene generation. Rather than generating scene blocks sequentially, synchronized methods jointly optimize multiple overlapping regions to improve global consistency. LT3SD $[57]$ establishes coarse global structures through latent-tree outpainting before jointly denoising overlapping latent patches at finer resolutions. TRELLISWorld $[10]$ applies object-level 3D diffusion priors across all overlapping latent tiles and aggregates their predictions throughout the denoising process. Extend3D $[103]$ enlarges the latent space of pretrained object models and generates larger scenes by coupling the denoising trajectories of neighboring subregions. WorldFlow3D $[35]$ instead formulates scene generation as hierarchical flow matching from coarse geometry to fine geometry and appearance, synchronizing overlapping volumetric regions through merged velocity fields. Compared with progressive expansion, synchronized generation substantially improves global coherence and boundary consistency between neighboring regions, but typically requires the target scene extent to be specified in advance, with computation and memory consumption increasing rapidly as scene scale grows.

### 4.4 LLM-Driven 3D Scene Generation

LLM-driven methods leverage large language models to interpret user intent, reason about spatial relationships, generate executable scene representations, and orchestrate downstream generation tools. According to the evolution of system capabilities, existing approaches can be broadly categorized into language-guided scene planning, hierarchical and interactive scene construction, and agentic scene generation.

Language-guided scene planning. Early work primarily employs LLMs to translate natural language into scene layouts, object relationships, or executable scene descriptions. Holodeck $[99]$ and I-Design $[7]$ infer object sets and spatial relationships from user instructions, followed by asset retrieval and geometric layout optimization. 3D-GPT $[76]$ converts textual descriptions into procedural functions and parameterized scene representations, while SceneCraft $[28]$ further compiles relational scene graphs into executable Blender Python programs. These methods enable natural language to directly participate in high-level scene planning and procedural execution, but typically rely on one-shot planning with limited iterative refinement.

Hierarchical and interactive scene construction. Subsequent research extends LLM-driven generation toward larger-scale planning, richer scene hierarchies, and visually grounded interaction. HSM $[66]$ and OptiScene $[98]$ improve hierarchical indoor scene organization and preference-aware layout generation. CityCraft $[14]$, MajutsuCity $[31]$, Yo'City $[54]$, and MANSION $[9]$ further expand LLM planning to city-scale environments, architectural styles, functional zoning, and multi-floor buildings. Meanwhile, SceneThesis $[48]$, spatially contextualized VLM agents $[51]$, and HOLODECK 2.0 $[3]$ incorporate image guidance, structured spatial memory, and interactive editing, gradually transforming LLM-driven scene generation from one-shot layout prediction toward visually grounded and iterative scene construction. Although these methods significantly improve planning quality and interaction capability, scene generation is still largely constrained by predefined generation pipelines and limited feedback mechanisms.

Agentic scene generation. More recent work formulates 3D scene generation as an observable, executable, and self-correcting agentic process. SceneWeaver [96], SAGE [90], and SceneSmith [65] iteratively modify scenes through tool invocation, visual feedback, and physical verification. VIGA [102] adopts a code–execute–render–inspect loop for long-horizon optimization of graphics programs, while SceneCode [83] compiles user requests into executable scene-generation programs and supports local regeneration through code repair and render-based verification. By explicitly integrating reasoning, execution, observation, and feedback, these agent-based systems substantially improve the autonomy and robustness of scene generation.

## 5 Limitations

While WorldClaw demonstrates the potential of agentic pipelines for open-world 3D scene generation, several limitations remain.

High dependency on underlying models. WorldClaw decomposes world construction into multiple stages coordinated by heterogeneous models: large language models perform planning and procedural design, image generation models produce semantic layouts and regional object compositions, and 3D generation models reconstruct individual assets. Although this decoupling improves stage-wise controllability, it places strong demands on the generalization capabilities of the underlying models. In our experiments, current open-source language models often struggled to generate procedural terrain and materials that were both executable and consistent with user requirements. Likewise, open-source image generation models frequently failed to produce usable semantic layout maps or to preserve object appearance and pose during object-image generation and extraction. The visual quality of the final scene is also directly bounded by the 3D generation backbone, as low-fidelity geometry and textures noticeably reduce immersion. Consequently, fully validating this decoupled pipeline at the current stage still requires capable models such as Claude Opus 4.8, GPT-Image-2, and Hunyuan3D.

Stability risks in code generation. Several stages of WorldClaw rely on LLM-generated programs for terrain construction, procedural material generation, asset placement, and local refinement. However, consistently translating high-level natural-language requirements into concrete programs remains difficult. Errors in scale estimation, numerical parameters, or node connectivity directly manifest in the resulting 3D scene as inconsistent landforms, inaccurate material effects, or object layouts that deviate from the user intent, often necessitating multiple render-inspect-refine iterations. This issue is particularly evident for professional 3D creation software such as Blender, whose APIs and complex node-based workflows remain challenging for current language models. Consequently, material effects that artists can construct with sophisticated node graphs are often reduced to relatively simple approximations in generated programs.

Efficiency overhead in scene generation. To construct richly populated 3D scenes with instance-level editability, WorldClaw generates and reconstructs individual objects separately and performs multiple rounds of agentic refinement over the terrain, assets, and their contact relationships. This long-horizon pipeline incurs substantial inference latency and computational cost, both of which increase with the number of objects and refinement iterations. Although this overhead provides additional editability for complex scenes that require fine-grained control, the pipeline can be unnecessarily lengthy and inefficient for simpler scenes that holistic generation methods can synthesize in fewer steps. This efficiency limitation becomes more pronounced when constructing larger or denser 3D worlds.

## 6 Conclusion

In this work, we presented WorldClaw, a coarse-to-fine agentic framework for generating explicit, explorable, and editable 3D worlds from open-ended text prompts. The central design of WorldClaw is to decouple global world organization from local instance-level content generation. The system first translates user intent into a structured scene specification and constructs a global terrain with region-aware semantics and multi-scale landform structures. It then selectively generates and places independent 3D objects in regions that require fine-grained content, enriching local scene composition while preserving the established global spatial organization. Render-guided agents further refine terrain appearance, object quality, spatial arrangements, and object-terrain contacts. The resulting worlds consist of explicit terrain and independently manageable textured meshes, supporting free-viewpoint exploration, object-level editing and reuse, and integration with conventional rendering, animation-authoring, and game-engine workflows. Our experiments demonstrate that WorldClaw can generate 3D worlds with diverse landforms, clear regional organization, and rich object composition from open-ended prompts, while achieving an effective balance among scene scale, visual quality, and editability.

The current framework still relies primarily on generative 3D models to reconstruct regional objects. Although such models provide substantial geometric and appearance diversity, they do not consistently recover explicit part hierarchies, parametric structures, articulation definitions, or interaction logic. As foundation models continue to improve in code generation, spatial reasoning, and tool use, code-native 3D modeling offers a complementary direction for addressing these limitations $[22, 55, 97, 109]$. In WorldClaw, we have already explored this direction for terrain appearance generation, where the agent constructs terrain materials through executable procedures such as Blender material-node graphs and shader scripts. These code-driven materials achieve encouraging visual results while remaining explicitly parameterized and readily editable, suggesting that executable programs can effectively represent not only object geometry, but also complex scene appearance. Future work may extend this strategy to replace selected object-generation stages with executable modeling programs, or combine programmatic structure and material construction with generative geometry and appearance priors. Compared with approaches that produce fixed meshes or textures alone, executable representations can explicitly encode object composition, material logic, adjustable parameters, and motion constraints, thereby improving the controllability, reusability, and animatability of generated assets. As the coding capabilities of foundation models continue to advance, we believe that increasingly complete immersive 3D worlds may eventually be constructed primarily, or even entirely, through executable code.

Another important direction is to integrate WorldClaw with more mature production-oriented scene-construction and procedural-content-generation tools. Our current implementation primarily relies on Blender, which provides convenient scriptable access to geometry, materials, and rendering, but large-scale game-world construction additionally requires runtime systems for procedural generation, navigation, physics, and interaction. Game engines such as Unreal Engine provide a more comprehensive ecosystem of procedural-content-generation tools and real-time scene capabilities. Recent efforts that construct generative worlds using game-engine procedural tools further indicate the potential of this direction $[37, 50]$. Integrating the planning and code-generation capabilities of WorldClaw with procedural generation, level editing, shader authoring, physical simulation, and runtime interaction systems in such engines could improve the efficiency, scalability, and practical applicability of large-scale 3D world generation.

More broadly, we envision WorldClaw as a step toward extending generative visual intelligence beyond static output synthesis to the construction of executable, editable, and production-ready 3D content. By combining explicit 3D representations, programmatic geometry and material modeling, and agentic tool use, future generative systems may produce not only the visual appearance of a scene, but also complete 3D worlds whose geometry, materials, internal structures, animation capabilities, and interactive behaviors are jointly defined through executable representations. Such systems could further narrow the gap between open-ended generative models and practical 3D content-production workflows.

Looking further ahead, we hope that world creation will no longer be constrained by the need to manually prepare scene assets, material libraries, or shader programs. Creators would no longer need to devote substantial effort to searching for suitable models, constructing complex material graphs, or implementing specific visual effects. Instead, these technical processes could be handled automatically by agents equipped with code-generation, visual-understanding, and tool-use capabilities. At that point, the central question of 3D content creation would no longer be how to construct every underlying component, but what kind of world the creator wishes to express. We would only need to focus on imagining and creating a world that is uniquely our own—and nothing more.

## 7 Additional Results

Figures 9–15 present additional scenes generated from diverse prompts. These examples include a medieval-style village, snow-covered riverside village, a desert adventure camp surrounded by dragons, an island with Japanese-style towns, a volcanic demon lair, a gemstone mining site, and a mountain valley containing Hobbit-style villages. These results show that WorldClaw can accommodate markedly different world layouts, thematic requirements, and levels of local complexity, underscoring its broad applicability to open-ended world creation. As in the main text, each example is shown through a global view, regional views, and local walk views, accompanied by instance, depth, and normal renderings that expose the underlying explicit scene representation.

## 8 Contributors

Project Leaders: Chunchao Guo, Yang Li

Local Scene Generation: Jinpeng Li, Yang Li, Zilong Huang

Global Terrain Generation: Zilong Huang, Yang Li, Jinpeng Li

## References

[1] ahujasid. Blender-MCP: Open-source MCP to use Blender with any LLM. https://github.com/ahujasid/blender-mcp, 2025.

[2] Anthropic. Claude Opus 4.8. https://www.anthropic.com/news/claude-opus-4-8, 2026.

[3] Zixuan Bian, Ruohan Ren, Yue Yang, and Chris Callison-Burch. Holodeck 2.0: Vision-language-guided 3d world generation with editing. arXiv preprint arXiv:2508.05899, 2025.

[4] Aleksey Bokhovkin, Quan Meng, Shubham Tulsiani, and Angela Dai. Scenefactor: Factored latent 3d diffusion for controllable 3d scene generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 628–639, 2025.

[5] Shengqu Cai, Eric Ryan Chan, Songyou Peng, Mohamad Shahbazi, Anton Obukhov, Luc Van Gool, and Gordon Wetzstein. Diffdreamer: Towards consistent unsupervised single-view scene extrapolation with conditional diffusion models. In Proceedings of the IEEE/CVF international conference on computer vision, pages 2139–2150, 2023.

[6] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, et al. Sam 3: Segment anything with concepts. arXiv preprint arXiv:2511.16719, 2025.

[7] Ata Çelen, Guo Han, Konrad Schindler, Luc Van Gool, Iro Armeni, Anton Obukhov, and Xi Wang. I-design: Personalized llm interior designer. In European Conference on Computer Vision, pages 217–234. Springer, 2024.

[8] Lucy Chai, Richard Tucker, Zhengqi Li, Phillip Isola, and Noah Snavely. Persistent nature: A generative model of unbounded 3d worlds. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 20863-20874, 2023.

[9] Lirong Che, Shuo Wen, Shan Huang, Chuang Wang, Yuzhe Yang, Gregory Dudek, Xueqian Wang, and Jian Su. Mansion: Multi-floor language-to-3d scene generation for long-horizon tasks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 37175–37185, 2026.

[10] Hanke Chen, Yuan Liu, and Minchen Li. Trellisworld: Training-free world generation from object generators. arXiv preprint arXiv:2510.23880, 2025.

[11] Luxi Chen, Zihan Zhou, Min Zhao, Yikai Wang, Ge Zhang, Wenhao Huang, Hao Sun, Ji-Rong Wen, and Chongxuan Li. Flexworld: Progressively expanding 3d scenes for flexible-view exploration. Advances in Neural Information Processing Systems, 38:172270–172299, 2026.

[12] Xingyu Chen, Fu-Jen Chu, Pierre Gleize, Kevin J Liang, Alexander Sax, Hao Tang, Weiyao Wang, Michelle Guo, Thibaut Hardin, Xiang Li, et al. Sam 3d: 3dfy anything in images. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 7220–7232, 2026.

[13] Jaeyoung Chung, Suyoung Lee, Hyeongjin Nam, Jaerin Lee, and Kyoung Mu Lee. Luciddreamer: Domain-free generation of 3d gaussian splatting scenes. arXiv preprint arXiv:2311.13384, 2023.

[14] Jie Deng, Wenhao Chai, Junsheng Huang, Zhonghan Zhao, Qixuan Huang, Mingyan Gao, Jianshu Guo, Shengyu Hao, Wenhao Hu, Jenq-Neng Hwang, et al. Citycraft: A real crafter for 3d city generation. arXiv preprint arXiv:2406.04983, 2024.

[15] Oliver Deussen, Pat Hanrahan, Bernd Lintermann, Radomír Měch, Matt Pharr, and Przemyslaw Prusinkiewicz. Realistic modeling and rendering of plant ecosystems. In Proceedings of the 25th annual conference on Computer graphics and interactive techniques, pages 275–286, 1998.

[16] Wenqi Dong, Bangbang Yang, Zesong Yang, Yuan Li, Tao Hu, Hujun Bao, Yuewen Ma, and Zhaopeng Cui. Hiscene: creating hierarchical 3d scenes with isometric view generation. In Proceedings of the 33rd ACM International Conference on Multimedia, pages 9783–9792, 2025.

[17] Yinglin Duan, Zhengxia Zou, Tongwei Gu, Wei Jia, Zhan Zhao, Luyi Xu, Xinzhu Liu, Yenan Lin, Hao Jiang, Kang Chen, et al. Latticeworld: A multimodal large language model-empowered framework for interactive complex world generation. arXiv preprint arXiv:2509.05263, 2025.

[18] Paul Engstler, Aleksandar Shtedritski, Iro Laina, Christian Rupprecht, and Andrea Vedaldi. Syncity: Training-free generation of 3d worlds. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 27585–27595, 2025.

[19] Kaituo Feng, Manyuan Zhang, Shuang Chen, Yunlong Lin, Kaixuan Fan, Yilei Jiang, Hongyu Li, Dian Zheng, Chenyang Wang, and Xiangyu Yue. Gen-searcher: Reinforcing agentic search for image generation. arXiv preprint arXiv:2603.28767, 2026.

[20] Awal Ahmed Fime, Saifuddin Mahmud, Arpita Das, Md Sunzidul Islam, and Jong-Hoon Kim. Automatic scene generation: State-of-the-art techniques, models, datasets, challenges, and future prospects. IEEE Access, 2025.

[21] Rafail Fridman, Amit Abecasis, Yoni Kasten, and Tali Dekel. Scenescape: Text-driven consistent scene generation. Advances in Neural Information Processing Systems, 36:39897–39914, 2023.

[22] Yipeng Gao, Lei Shu, Genzhi Ye, Xi Xiong, Ameesh Makadia, Meiqi Guo, Laurent Itti, and Jindong Chen. 3dcodebench: Benchmarking agentic procedural 3d modeling via code. arXiv preprint arXiv:2606.01057, 2026.

[23] Jean-David Génevaux, Éric Galin, Eric Guérin, Adrien Peytavie, and Bedrich Benes. Terrain generation using procedural models based on hydrology. ACM Transactions on Graphics (TOG), 32(4):1–13, 2013.

[24] Jun He, Junyan Ye, Zilong Huang, Dongzhi Jiang, Chenjue Zhang, Leqi Zhu, Renrui Zhang, Xiang Zhang, and Weijia Li. Mind-brush: Integrating agentic cognitive search and reasoning into image generation. arXiv preprint arXiv:2602.01756, 2026.

[25] Mark Hendrikx, Sebastiaan Meijer, Joeri Van Der Velden, and Alexandru Iosup. Procedural content generation for games: A survey. ACM Transactions on Multimedia Computing, Communications, and Applications (TOMM), 9(1):1–22, 2013.

[26] Lukas Höllein, Ang Cao, Andrew Owens, Justin Johnson, and Matthias Nießner. Text2room: Extracting textured 3d meshes from 2d text-to-image models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 7909–7920, 2023.

[27] Qianjiang Hu and Wei Hu. Large scene generation with cube-absorb discrete diffusion. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 25186-25196, 2025.

[28] Ziniu Hu, Ahmet Iscen, Aashi Jain, Thomas Kipf, Yisong Yue, David A Ross, Cordelia Schmid, and Alireza Fathi. Scenecraft: An llm agent for synthesizing 3d scenes as blender code. In Forty-first International Conference on Machine Learning, 2024.

[29] Zehuan Huang, Yuan-Chen Guo, Xingqiao An, Yunhan Yang, Yangguang Li, Zi-Xin Zou, Ding Liang, Xihui Liu, Yan-Pei Cao, and Lu Sheng. Midi: Multi-instance diffusion for single image to 3d scene generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 23646–23657, 2025.

[30] Zilong Huang, Jun He, Junyan Ye, Lihan Jiang, Weijia Li, Yiping Chen, and Ting Han. Scene4u: Hierarchical layered 3d scene reconstruction from single panoramic image for your immerse exploration. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 26723–26733, 2025.

[31] Zilong Huang, Jun He, Xiaobin Huang, Ziyi Xiong, Yang Luo, Junyan Ye, Weijia Li, Yiping Chen, and Ting Han. Majutsucity: Language-driven aesthetic-adaptive city generation with controllable 3d assets and layouts. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 31608–31618, 2026.

[32] Team Hunyuan3D, Shuhui Yang, Mingxin Yang, Yifei Feng, Xin Huang, Sheng Zhang, Zebin He, Di Luo, Haolin Liu, Yunfei Zhao, et al. Hunyuan3d 2.1: From images to high-fidelity 3d assets with production-ready pbr material. arXiv preprint arXiv:2506.15442, 2025.

[33] Team HY-World, Chenjie Cao, Xuhui Zuo, Zhenwei Wang, Yisu Zhang, Junta Wu, Zhenyang Liu, Yuning Gong, Yang Liu, Bo Yuan, et al. Hy-world 2.0: A multi-modal world model for reconstructing, generating, and simulating 3d worlds. arXiv preprint arXiv:2604.14268, 2026.

[34] Abhishek Joshi. Procedural generation of articulated simulation-ready assets. Master's thesis, Princeton University, 2026.

[35] Amogh Joshi, Julian Ost, and Felix Heide. Worldflow3d: Flowing through 3d distributions for unbounded world generation. arXiv preprint arXiv:2603.29089, 2026.

[36] Xiaoliang Ju, Zhaoyang Huang, Yijin Li, Guofeng Zhang, Yu Qiao, and Hongsheng Li. Diffindscene: Diffusion-based high-quality 3d indoor scene generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 4526–4535, 2024.

[37] Haoqiang Kang, Xiaokang Ye, Yuhan Liu, Siddhant Hitesh Mantri, Lingjun Mao, James Fleming, Drishti Regmi, and Lianhui Qin. Simworld studio: Automatic environment generation with evolving coding agent for embodied agent learning. arXiv preprint arXiv:2605.09423, 2026.

[38] Zeqiang Lai, Yunfei Zhao, Haolin Liu, Zibo Zhao, Qingxiang Lin, Huiwen Shi, Xianghui Yang, Mingxin Yang, Shuhui Yang, Yifei Feng, et al. Hunyuan3d 2.5: Towards high-fidelity 3d assets generation with ultimate details. arXiv preprint arXiv:2506.16504, 2025.

[39] Han-Hung Lee, Qinghong Han, and Angel X Chang. Nuiscene: Exploring efficient generation of unbounded outdoor scenes. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 26509-26518, 2025.

[40] Han-Hung Lee, Cheng-Yu Yang, Yu-Lun Liu, and Angel X Chang. Nuiworld: Exploring a scalable framework for end-to-end controllable world generation. arXiv preprint arXiv:2601.19048, 2026.

[41] Jumin Lee, Sebin Lee, Changho Jo, Woobin Im, Juhyeong Seon, and Sung-Eui Yoon. Semcity: Semantic scene generation with triplane diffusion. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 28337-28347, 2024.

[42] Sikuang Li, Chen Yang, Jiemin Fang, Taoran Yi, Jia Lu, Jiazhong Cen, Lingxi Xie, Wei Shen, and Qi Tian. Worldgrow: Generating infinite 3d world. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 6433–6441, 2026.

[43] Wenrui Li, Fucheng Cai, Yapeng Mi, Zhe Yang, Wangmeng Zuo, Xingtao Wang, and Xiaopeng Fan. Scene-dreamer360: Text-driven 3d-consistent scene generation with panoramic gaussian splatting. arXiv preprint arXiv:2408.13711, 2024.

[44] Zhengqi Li, Qianqian Wang, Noah Snavely, and Angjoo Kanazawa. Infinitenature-zero: Learning perpetual view generation of natural scenes from single images. In European conference on computer vision, pages 515-534. Springer, 2022.

[45] Hanwen Liang, Junli Cao, Vidit Goel, Guocheng Qian, Sergei Korolev, Demetri Terzopoulos, Konstantinos N Plataniotis, Sergey Tulyakov, and Jian Ren. Wonderland: Navigating 3d scenes from a single image. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 798–810, 2025.

[46] Li Liang, Bo Miao, Xinyu Wang, Naveed Akhtar, Jordan Vice, and Ajmal Mian. Cymbadiff: Structured spatial diffusion for sketch-based 3d semantic urban scene generation. Advances in Neural Information Processing Systems, 38:81114–81138, 2026.

[47] Chieh Hubert Lin, Hsin-Ying Lee, Willi Menapace, Menglei Chai, Aliaksandr Siarohin, Ming-Hsuan Yang, and Sergey Tulyakov. Infinicity: Infinite-scale city synthesis. In Proceedings of the IEEE/CVF international conference on computer vision, pages 22808–22818, 2023.

[48] Lu Ling, Chen-Hsuan Lin, Tsung-Yi Lin, Yifan Ding, Yu Zeng, Yichen Sheng, Yunhao Ge, Ming-Yu Liu, Aniket Bera, and Zhaoshuo Li. Scenethesis: A language and vision agentic framework for 3d scene generation. arXiv preprint arXiv:2505.02836, 2025.

[49] Andrew Liu, Richard Tucker, Varun Jampani, Ameesh Makadia, Noah Snavely, and Angjoo Kanazawa. Infinite nature: Perpetual view generation of natural scenes from a single image. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 14458–14467, 2021.

[50] Chunjiang Liu, Xiaoyuan Wang, Haoyu Chen, Yizhou Zhao, Ming-Hsuan Yang, and László A Jeni. Simworlds: A multi-agent system for dynamic 3d scene creation. arXiv preprint arXiv:2607.01766, 2026.

[51] Xinhang Liu, Yu-Wing Tai, and Chi-Keung Tang. Agentic 3d scene generation with spatially contextualized vlms. arXiv preprint arXiv:2505.20129, 2025.

[52] Yifan Liu, Zhiyuan Min, Zhenwei Wang, Junta Wu, Tengfei Wang, Yixuan Yuan, Yawei Luo, and Chunchao Guo. Worldmirror: Universal 3d world reconstruction with any-prior prompting. arXiv preprint arXiv:2510.10726, 2025.

[53] Zhihao Liu, Fang Liu, Weihao Xuan, and Naoto Yokoya. Landcraft: Designing the structured 3d landscapes via text guidance. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 7467–7475, 2026.

[54] Keyang Lu, Sifan Zhou, Hongbin Xu, Gang Xu, Zhifei Yang, Yikai Wang, Zhen Xiao, Jieyi Long, and Ming Li. Yo'city: Personalized and boundless 3d realistic city scene generation via self-critic expansion. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 3219–3230, 2026.

[55] Sining Lu, Guan Chen, Nam Anh Dinh, Itai Lang, Ari Holtzman, and Rana Hanocka. Ll3m: Large language 3d modelers. arXiv preprint arXiv:2508.08228, 2025.

[56] Yikun Ma, Dandan Zhan, and Zhi Jin. Fastscene: Text-driven fast 3d indoor scene generation via panoramic gaussian splatting. arXiv preprint arXiv:2405.05768, 2024.

[57] Quan Meng, Lei Li, Matthias Nießner, and Angela Dai. Lt3sd: Latent trees for 3d scene diffusion. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 650–660, 2025.

[58] Pascal Müller, Peter Wonka, Simon Haegler, Andreas Ulmer, and Luc Van Gool. Procedural modeling of buildings. In ACM SIGGRAPH 2006 Papers, pages 614–623. 2006.

[59] F Kenton Musgrave, Craig E Kolb, and Robert S Mace. The synthesis and rendering of eroded fractal terrains. ACM Siggraph Computer Graphics, 23(3):41-50, 1989.

[60] Chaojun Ni, Xiaofeng Wang, Zheng Zhu, Weijie Wang, Haoyun Li, Guosheng Zhao, Jie Li, Wenkang Qin, Guan Huang, and Wenjun Mei. Wonderturbo: Generating interactive 3d world in 0.72 seconds. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 27423–27434, 2025.

[61] OpenAI. GPT-5.6 Sol. https://developers.openai.com/api/docs/models/gpt-5.6-sol, 2026.

[62] OpenAI. GPT-Image-2. https://developers.openai.com/api/docs/models/gpt-image-2, 2026.

[63] Yoav IH Parish and Pascal Müller. Procedural modeling of cities. In Proceedings of the 28th annual conference on Computer graphics and interactive techniques, pages 301-308, 2001.

[64] Amit J. Patel. Making maps with noise functions, 2015. URL https://www.redblobgames.com/maps/terrain-from-noise/.

[65] Nicholas Pfaff, Thomas Cohn, Sergey Zakharov, Rick Cory, and Russ Tedrake. Scenesmith: Agentic generation of simulation-ready indoor scenes. arXiv preprint arXiv:2602.09153, 2026.

[66] Hou In Derek Pun, Hou In Ivan Tam, Austin T Wang, Xiaoliang Huo, Angel X Chang, and Manolis Savva. Hsm: Hierarchical scene motifs for multi-scale indoor scene generation. In 2026 International Conference on 3D Vision (3DV), pages 1356–1367. IEEE, 2026.

[67] Alexander Raistrick, Lahav Lipson, Zeyu Ma, Lingjie Mei, Mingzhe Wang, Yiming Zuo, Karhan Kayan, Hongyu Wen, Beining Han, Yihan Wang, et al. Infinite photorealistic worlds using procedural generation. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 12630–12641, 2023.

[68] Alexander Raistrick, Lingjie Mei, Karhan Kayan, David Yan, Yiming Zuo, Beining Han, Hongyu Wen, Meenal Parakh, Stamatis Alexandropoulos, Lahav Lipson, et al. Infinigen indoors: Photorealistic indoor scenes using procedural generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 21783–21794, 2024.

[69] Xuanchi Ren, Jiahui Huang, Xiaohui Zeng, Ken Museth, Sanja Fidler, and Francis Williams. Xcube: Large-scale 3d generative modeling using sparse voxel hierarchies. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 4209–4219, 2024.

[70] Barbara Roessle, Norman Müller, Lorenzo Porzi, Samuel Rota Bulò, Peter Kontschieder, Angela Dai, and Matthias Nießner. L3dg: Latent 3d gaussian diffusion. In SIGGRAPH Asia 2024 Conference Papers, pages 1–11, 2024.

[71] Tobias Sautter, Jan-Niklas Dihlmann, and Hendrik P A Lensch. 3d-re-gen: 3d reconstruction of indoor scenes with a generative framework. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 528–537, 2026.

[72] Manuel-Andreas Schneider, Lukas Höllein, and Matthias Nießner. Worldexplorer: Towards generating fully navigable 3d scenes. In Proceedings of the SIGGRAPH Asia 2025 Conference Papers, pages 1–11, 2025.

[73] Yukai Shi, Weiyu Li, Zihao Wang, Hongyang Li, Xingyu Chen, Ping Tan, and Lei Zhang. Scenemaker: Open-set 3d scene generation with decoupled de-occlusion and pose estimation model. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 27146–27156, 2026.

[74] Jaidev Shriram, Alex Trevithick, Lingjie Liu, and Ravi Ramamoorthi. Realmdreamer: Text-driven 3d scene generation with inpainting and depth diffusion. arXiv preprint arXiv:2404.07199, 2024.

[75] Ruben M Smelik, Tim Tutenel, Rafael Bidarra, and Bedrich Benes. A survey on procedural modelling for virtual worlds. In Computer graphics forum, volume 33, pages 31–50. Wiley Online Library, 2014.

[76] Chunyi Sun, Junlin Han, Weijian Deng, Xinlong Wang, Zishan Qin, and Stephen Gould. 3d-gpt: Procedural 3d modeling with large language models. In 2025 International Conference on 3D Vision (3DV), pages 1253-1263. IEEE, 2025.

[77] Xiang Tang, Ruotong Li, and Xiaopeng Fan. Recent advances in 3d object and scene generation: A survey. arXiv preprint arXiv:2504.11734, 2025.

[78] HunyuanWorld Team, Zhenwei Wang, Yuhao Liu, Junta Wu, Zixiao Gu, Haoyuan Wang, Xuhui Zuo, Tianyu Huang, Wenhuan Li, Sheng Zhang, et al. Hunyuanworld 1.0: Generating immersive, explorable, and interactive 3d worlds from words or pixels. arXiv preprint arXiv:2507.21809, 2025.

[79] Nicolas von Lützow, Barbara Rössle, Katharina Schmid, and Matthias Nießner. Gaussiangpt: Towards autoregressive 3d gaussian scene generation. arXiv preprint arXiv:2603.26661, 2026.

[80] Dilin Wang, Hyunyoung Jung, Tom Monnier, Kihyuk Sohn, Chuhang Zou, Xiaoyu Xiang, Yu-Ying Yeh, Di Liu, Zixuan Huang, Thu Nguyen-Phuoc, et al. Worldgen: From text to traversable and interactive 3d worlds. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 27124–27135, 2026.

[81] Guangcong Wang, Peng Wang, Zhaoxi Chen, Wenping Wang, Chen Change Loy, and Ziwei Liu. Perf: Panoramic neural radiance field from a single panorama. IEEE Transactions on Pattern Analysis and Machine Intelligence, 46(10):6905–6918, 2024.

[82] Ling Wang, Hao-Xiang Guo, Xinzhou Wang, Fuchun Sun, Kai Sun, Pengkun Liu, Hang Xiao, Zhong Wang, Guangyuan Fu, Eric Li, et al. Scenetransporter: Optimal transport-guided compositional latent diffusion for single-image structured 3d scene generation. arXiv preprint arXiv:2602.22785, 2026.

[83] Puyi Wang, Yuhao Wang, Linjie Li, Zhengyuan Yang, Kevin Qinghong Lin, Yangguang Li, and Yu Cheng. Scenecode: Executable world programs for editable indoor scenes with articulated objects. arXiv preprint arXiv:2605.19587, 2026.

[84] Jason Weber and Joseph Penn. Creation and rendering of realistic trees. In Proceedings of the 22nd annual conference on Computer graphics and interactive techniques, pages 119–128, 1995.

[85] Beichen Wen, Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. 3d scene generation: A survey. arXiv preprint arXiv:2505.05474, 2025.

[86] Peter Wonka, Michael Wimmer, François Sillion, and William Ribarsky. Instant architecture. ACM Transactions on Graphics (TOG), 22(3):669–677, 2003.

[87] World Labs. Marble. https://marble.worldlabs.ai/, 2026. Accessed: 2026-07-17.

[88] Zhennan Wu, Yang Li, Han Yan, Taizhang Shang, Weixuan Sun, Senbo Wang, Ruikai Cui, Weizhe Liu, Hiroyuki Sato, Hongdong Li, et al. Blockfusion: Expandable 3d scene generation using latent tri-plane extrapolation. ACM Transactions on Graphics (ToG), 43(4):1–17, 2024.

[89] Chong Xia, Shengjun Zhang, Fangfu Liu, Chang Liu, Khodchaphun Hirunyaratsameewong, and Yueqi Duan. Scenepainter: Semantically consistent perpetual 3d scene generation with concept relation alignment. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 28808–28817, 2025.

[90] Hongchi Xia, Xuan Li, Zhaoshuo Li, Qianli Ma, Jiashu Xu, Ming-Yu Liu, Yin Cui, Tsung-Yi Lin, Wei-Chiu Ma, Shenlong Wang, et al. Sage: Scalable agentic 3d scene generation for embodied ai. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 22358–22368, 2026.

[91] Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. Citydreamer: Compositional generative model of unbounded 3d cities. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 9666–9675, 2024.

[92] Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. Generative gaussian splatting for unbounded 3d city generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 6111–6120, 2025.

[93] Yongzhi Xu, Yonhon Ng, Yifu Wang, Inkyu Sa, Yunfei Duan, Zhenhong Sun, Yang Li, Pan Ji, and Hongdong Li. Sketch2scene: Automatic generation of interactive 3d game scenes from user's casual sketches. arXiv preprint arXiv:2408.04567, 2024.

[94] Han Yan, Yang Li, Zhennan Wu, Shenzhou Chen, Weixuan Sun, Taizhang Shang, Weizhe Liu, Tian Chen, Xiaqiang Dai, Chao Ma, et al. Frankenstein: Generating semantic-compositional 3d scenes in one tri-plane. In SIGGRAPH Asia 2024 Conference Papers, pages 1–11, 2024.

[95] Shuai Yang, Jing Tan, Mengchen Zhang, Tong Wu, Gordon Wetzstein, Ziwei Liu, and Dahua Lin. Layerpano3d: Layered 3d panorama for hyper-immersive scene generation. In Proceedings of the special interest group on computer graphics and interactive techniques conference conference papers, pages 1–10, 2025.

[96] Yandan Yang, Baoxiong Jia, Shujie Zhang, and Siyuan Huang. Sceneweaver: All-in-one 3d scene synthesis with an extensible and self-reflective agent. Advances in neural information processing systems, 38:140319–140351, 2026.

[97] Yikang Yang, Zhanpeng Hu, Youtian Lin, Mengqi Zhou, Jingxi Xu, Feihu Zhang, Jiaheng Liu, and Yao Yao. P3d-bench: Benchmarking mllms for parametric 3d generation and structural reasoning. arXiv preprint arXiv:2606.11152, 2026.

[98] Yixuan Yang, Zhen Luo, Tongsheng Ding, Junru Lu, Mingqi Gao, Jinyu Yang, Victor Sanchez, and Feng Zheng. Optiscene: Llm-driven indoor scene layout generation via scaled human-aligned data synthesis and multi-stage preference optimization. Advances in Neural Information Processing Systems, 38:42499–42529, 2026.

[99] Yue Yang, Fan-Yun Sun, Luca Weihs, Eli VanderBilt, Alvaro Herrasti, Winson Han, Jiajun Wu, Nick Haber, Ranjay Krishna, Lingjie Liu, et al. Holodeck: Language guided generation of 3d embodied ai environments. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 16227–16237, 2024.

[100] Kaixin Yao, Longwen Zhang, Xinhao Yan, Yan Zeng, Qixuan Zhang, Lan Xu, Wei Yang, Jiayuan Gu, and Jingyi Yu. Cast: Component-aligned 3d scene reconstruction from an rgb image. ACM Transactions on Graphics (TOG), 44(4):1–19, 2025.

[101] Junyan Ye, Jun He, Zilong Huang, Dongzhi Jiang, Xuan Yang, Rui Chen, and Weijia Li. Genclaw: Code-driven agentic image generation. arXiv preprint arXiv:2605.30248, 2026.

[102] Shaofeng Yin, Jiaxin Ge, Zora Zhiruo Wang, Chenyang Wang, Xiuyu Li, Michael J Black, Trevor Darrell, Angjoo Kanazawa, and Haiwen Feng. Vision-as-inverse-graphics agent via interleaved multimodal reasoning. arXiv preprint arXiv:2601.11109, 2026.

[103] Seungwoo Yoon, Jinmo Kim, and Jaesik Park. Extend3d: Town-scale 3d generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5892-5901, 2026.

[104] Hong-Xing Yu, Haoyi Duan, Junhwa Hur, Kyle Sargent, Michael Rubinstein, William T Freeman, Forrester Cole, Deqing Sun, Noah Snavely, Jiajun Wu, et al. Wonderjourney: Going from anywhere to everywhere. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6658–6667, 2024.

[105] Hong-Xing Yu, Haoyi Duan, Charles Herrmann, William T Freeman, and Jiajun Wu. Wonderworld: Interactive 3d scene generation from a single image. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 5916–5926, 2025.

[106] Shengjun Zhang, Jinzhao Li, Xin Fei, Hao Liu, and Yueqi Duan. Scene splatter: Momentum 3d scene generation from single image with video diffusion model. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 6089–6098, 2025.

[107] Shougao Zhang, Mengqi Zhou, Yuxi Wang, Chuanchen Luo, Rongyu Wang, Yiwei Li, Zhaoxiang Zhang, and Junran Peng. Cityx: Controllable procedural content generation for unbounded 3d cities. arXiv preprint arXiv:2407.17572, 2024.

[108] Haiyang Zhou, Xinhua Cheng, Wangbo Yu, Yonghong Tian, and Li Yuan. Holodreamer: Holistic 3d panoramic world generation from text descriptions. arXiv preprint arXiv:2407.15187, 2024.

[109] Matt Zhou, Ruining Li, Xiaoyang Lyu, Zhaomou Song, Zhening Huang, Chuanxia Zheng, Christian Rupprecht, Andrea Vedaldi, and Shangzhe Wu. Articraft: An agentic system for scalable articulated 3d asset generation. arXiv preprint arXiv:2605.15187, 2026.

[110] Mengqi Zhou, Yuxi Wang, Jun Hou, Shougao Zhang, Yiwei Li, Chuanchen Luo, Junran Peng, and Zhaoxiang Zhang. Scenex: Procedural controllable large-scale scene generation. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 10806–10814, 2025.

[111] Shijie Zhou, Zhiwen Fan, Dejia Xu, Haoran Chang, Pradyumna Chari, Tejas Bharadwaj, Suya You, Zhangyang Wang, and Achuta Kadambi. Dreamscene360: Unconstrained text-to-3d scene generation with panoramic gaussian splatting. In European Conference on Computer Vision, pages 324–342. Springer, 2024.

![](images/17e9c3455ea39ddc867f405ed8e96a0851b67384b960c0612f0a22baec829782.webp)

Please create a medieval-style village scene with diverse terrain, including snow-capped mountains, plains, bodies of water, and a desert, populated with animals.

![](images/e8a1e0d6b4383c62f7b05515940495011e499405661b828bb001b7301f764b72.webp)  
Figure 9 Medieval-style village across diverse terrain. The scene combines snow-capped mountains, forested plains, waterways, and desert areas, with village buildings, windmills, vegetation, and animals distributed across the different regions. The figure shows the global layout, regional close-ups, local walk views, and their corresponding instance, depth, and normal renderings.

![](images/429caf710c179fced08052f4990341a68fff201890906594577dfc7f0f69963f.webp)

Please create a snow-covered village scene set in a frozen landscape, with the village distributed along both sides of a river.

![](images/d6eb78f541e6701135d4b64cc58bb02b8b6aaf3e192af3b4c42f95604f95d3f3.webp)  
Figure 10 Snow-covered riverside village. The village extends along both sides of a frozen river within a mountainous landscape. The figure shows the global layout, regional close-ups, and local walk views together with instance, depth, and normal renderings.

![](images/94b7feee1d22174b9d7598395e2d2f8405f1690934d056bfd1f01f4f696971ee.webp)

Please create a desert adventure camp surrounded by several massive dragons coiling around the landscape.

![](images/667a37f5dfa6a8586d1593ec3a11b6fd70943721359cdd0b019e940a2672693f.webp)  
Figure 11 Desert adventure camp surrounded by dragons. The scene combines layered desert terrain, settlements, watchtowers, and dragons distributed around the camp. Global, regional, and local walk views are shown with the corresponding instance, depth, and normal renderings.

![](images/6c5133f51018b192df711b7114ba8345a1de24d63e334e0ce05f65c817330f3a.webp)

![](images/7dc05807f0e5b02553db9bb549113c08b8c2da1223a9378f8b5cbf46518d1afe.webp)  
Figure 12 Island with Japanese-style towns. Multiple settlements are distributed across an island containing coastlines, vegetation, hills, and water. The figure presents the global and regional organization as well as local walk views and their instance, depth, and normal renderings.

Please create an island scene with multiple Japanese-style towns scattered across the island, surrounded by the ocean.

![](images/5599c8c43e02c8b2ad2c522acc5b7c91f9590db571a687e4da2e71cdeac291a4.webp)

Please create a volcanic landscape filled with glowing lava, where the entire volcano resembles the lair of a powerful demon.

![](images/b6f785da897a59613083b7d2a57a6782cfedf4ba886f39d25e5df96edaebad05.webp)  
Figure 13 Volcanic demon lair. Lava flows, volcanic landforms, and demonic structures form a unified environment around the central lair. Global and regional views are complemented by local walk views and the corresponding instance, depth, and normal renderings.

![](images/fb07017eaef1557bd5df3392fec0162ea01104538e498e52d896cfbf32175d33.webp)

Please create a mining site filled with rich gemstones deposits, with excavation equipment and construction areas actively extracting the resources.

![](images/e4d07ac5066ba4926fa42f9e802e9c9a318a13b095992e2369c925194e95f0ab.webp)  
Figure 14 Gemstone mining site. The scene organizes excavation regions, exposed gemstone deposits, construction structures, and mining equipment within a terraced mine. Global, regional, and local walk views are shown with instance, depth, and normal renderings.

![](images/f53834ba3d775c71f653d39f71e27e6aac80720e743268440e9b26c06778e90b.webp)

Please create a realistic mountain valley with scattered Hobbit-style villages nestled beneath the surrounding hills.

![](images/eeba2505d941b5f521180942ed02b3be3250c96d08a1f062e2e270325f9c8a14.webp)  
Figure 15 Mountain valley with Hobbit-style villages. Scattered settlements are embedded within a valley surrounded by steep hills, vegetation, and water. The figure shows the global composition, regional close-ups, local walk views, and their instance, depth, and normal renderings.
