---
id: tencent:hunyuan3d-worldclaw
title: WorldClaw: Agentic 3D Open-World Generation at Scale
source_url: https://arxiv.org/abs/2608.05248v1
source_sha256: 8369dfddc7fa5658fb589bb2723f11057c3dffc35f14b081cec0463980758a03
arxiv_id: 2608.05248
arxiv_version: v1
arxiv_eprint_sha256: e44a94cf2db502b05d66aa2b77131c4e4984d3ea4a7d34812135b1e87dbf7f71
arxiv_main_tex: paper.tex
---
# WorldClaw: Agentic 3D Open-World Generation at Scale

# 1 Introduction

Generating freely explorable 3D worlds from a single sentence remains one of the most compelling yet difficult goals in generative content creation. Video games, film production, virtual reality, embodied intelligence, and robot simulation all rely on explicit 3D scenes that preserve coherent geometry, appearance, and semantics throughout a continuous space. Unlike an image or a video locked to a predefined camera path, such a world must not only look plausible, but also be walkable, structurally consistent, and editable. Together, these properties turn generated content from a fixed visual artifact into a persistent, reusable environment that supports exploration, interaction, simulation, and iterative creation.

Open-world 3D scene generation has been studied extensively for decades and has recently gained renewed attention with the emergence of *3D world models*, which aim to create explorable, immersive visual experiences. Nevertheless, generating large-scale 3D scenes with rich, diverse, and high-quality content remains a challenge. We categorize the existing methods into four categories: Procedural Content Generation (PCG), Image/Video-Lifting, Native 3D Diffusion, and Multi-Modal LLM Agents (MLLM-Agents) based methods. **PCG** builds terrain, vegetation, and buildings with rules and executable programs, offering strong controllability and scalability as seen in Infinigen \[67\]. The PCG methods are often constrained by limited representation capacity, as they rely on hard-coded rules and programs to generate content, which is limited by the expressiveness of the rules and programs. **Image/Video-Lifting** methods leverage image or video generators to synthesize scene observations and lift them into 3D representations such as meshes or 3D Gaussians via depth estimation or multi-view reconstruction. Notable products include Marble \[87\]. Video-generation models offer rich content but often lack global consistency and geometric fidelity. They are also computationally inefficient: for example, generating a complete 3D house scene requires a long video clip that circles the house to capture multiple views, resulting in the generation of many frames. Otherwise, novel viewpoints not covered by the generated video tend to exhibit blurring and incoherent geometry. **Native 3D Diffusion** methods learn scene distributions directly over 3D voxels, distance fields, or Gaussians, improving geometric fidelity and cross-view consistency \[69, 88, 58\]. They can efficiently generate high-quality geometry and textures in a single diffusion rollout, but their content diversity is limited by the scarcity of large-scale 3D scene datasets. **MLLM Agents** leverage the world knowledge of multimodal large language models for intent understanding, spatial planning, tool orchestration, and render-based refinement, enabling natural-language instructions to drive executable scene-construction pipelines \[95, 99, 90, 65\]. However, despite excelling at global planning and semantic-level task execution, they lack precise 3D spatial control. For example, when asked to adjust a single object’s position, they may overcorrect because of inadequate spatial scale awareness, limiting their ability to generate scenes with complex object relationships.

In this report, we present **WorldClaw**, a coarse-to-fine agentic framework for generating explorable 3D worlds from open-ended text. Its design is guided by a central insight: a globally coherent world need not be generated everywhere at once. Shared constraints, including scene semantics, spatial organization, and the terrain foundation, can first be established globally, while the objects and local relationships that distinguish individual regions are progressively realized where needed. Following this global-to-regional principle, WorldClaw proceeds through three stages: *intent analysis and planning* (Section 2.1), *global terrain generation* (Section 2.2), and *regional object generation and placement* (Section 2.3). It first transforms the user prompt into a structured scene specification describing regions, terrain, objects, appearance, and spatial relationships; it then constructs an irregular terrain with explicit regional semantics to anchor scene scale and spatial layout; and finally, it generates, places, and refines instance-level content in regions that require further development. Throughout this process, specialized agents translate high-level intent into executable plans, orchestrate the required procedural and generative tools, and inspect and refine the resulting terrain and objects.

At the global terrain generation stage, guided by a structured terrain plan and semantic layout map, WorldClaw combines region-aware procedural terrain construction with generated materials and reusable assets to create irregular, regionally organized landforms. Then Render-based refinement further improves geometry and appearance, yielding a controllable global foundation for subsequent regional content generation.

After establishing the global terrain, WorldClaw selectively populates regions that require instance-level content. For each selected region, it renders the local terrain as a 2D image and uses an image-editing model to populate the image with objects. The editing prompt incorporates both global scene context and local terrain information. The inserted objects are then reconstructed as 3D assets using image-to-3D models and placed on the terrain. This approach enriches the scene with spatially coherent content while preserving its global structure. A subsequent agentic refinement stage further improves object quality and resolves object–terrain contact issues.

The main contributions of this work are summarized as follows:

- We propose a semantic-layout-guided procedural terrain generator that creates controllable, region-aware landforms across spatial scales.

- We translate global scene and local terrain constraints into executable regional plans that yield diverse, spatially coherent object layouts with fine-grained regional control.

- We introduce an agentic refinement loop that iteratively improves terrain and object quality, corrects object scale and pose, and resolves object-terrain contact issues.

WorldClaw represents scenes as independently editable textured meshes with explicit terrain placements, supporting free-viewpoint rendering, asset reuse, and conventional game-engine workflows.

# 2 Method

Given an open-ended user prompt $q$, WorldClaw aims to construct an explicit 3D world $\mathcal{S}$ whose global organization, terrain geometry, surface appearance, and object composition are consistent with the user intent. The resulting world should support free-viewpoint exploration and preserve terrain and object instances as editable 3D content. Rather than synthesizing the entire world in a single pass, WorldClaw adopts a coarse-to-fine, global-to-regional construction strategy. It first establishes the scene-wide semantics, regional organization, and terrain foundation, and then selectively realizes detailed instance-level content in regions that require further development.

As illustrated in Fig. 1, the construction process consists of three sequential stages: $$\begin{equation}
    \mathcal{P}
    = F_{\mathrm{plan}}(q), \qquad
    \mathcal{T}
    = F_{\mathrm{terrain}}(\mathcal{P}), \qquad
    \mathcal{O}
    = F_{\mathrm{region}}(\mathcal{P}, \mathcal{T}),
\end{equation}$$ where $\mathcal{P}$ denotes the structured scene specification, $\mathcal{T}$ denotes the global terrain representation, and $\mathcal{O}$ denotes the set of generated and placed regional object instances. The final world is composed as $$\begin{equation}
    \mathcal{S} = \operatorname{Compose}(\mathcal{T}, \mathcal{O}).
\end{equation}$$

The *intent analysis and planning* stage (Section 2.1) converts $q$ into $\mathcal{P}$, which specifies the regions, terrain requirements, object categories, appearance attributes, and spatial relationships of the target world. The *global terrain generation* stage (Section 2.2) instantiates the terrain and regional constraints in $\mathcal{P}$ as a coherent terrain foundation $\mathcal{T}$. Conditioned on both $\mathcal{P}$ and $\mathcal{T}$, the *regional object generation and placement* stage (Section 2.3) constructs the object set $\mathcal{O}$, determines instance-level placements, and refines local object–terrain relationships. Specialized agents execute the three stages and communicate through shared structured intermediate representations, allowing local generation and refinement to preserve the globally established scene organization.

## 2.1 Intent Analysis and Planning

Users typically describe a target scene using a short, open-ended text prompt, whereas constructing a complete 3D outdoor scene requires substantially more detailed specifications, including terrain structure, regional organization, object composition, material style, environmental atmosphere, and spatial relationships. Directly passing the raw prompt to downstream generation modules introduces two major challenges. First, users often specify only a small number of salient concepts while omitting the spatial, geometric, and appearance attributes required for scene construction. Second, category references, qualitative spatial relationships, and high-level style descriptions may be ambiguous and interpreted inconsistently across different generation stages. Inspired by prior work \[32, 25, 20, 101\], WorldClaw introduces an intent analysis and planning module

![](images/07296213bfff197f221d254780e817a153358ae2f2185c794ddb3322f70e2067.webp)

Figure 1: **Overview of WorldClaw.** Given an open-ended text prompt, WorldClaw constructs an explicit, explorable, and editable 3D world through a three-stage global-to-regional pipeline. (1) *Intent Analysis and Planning* translates the prompt into a structured scene specification. (2) *Global Terrain Generation* establishes a region-aware terrain foundation with coherent geometry, appearance, and spatial semantics. (3) *Regional Object Generation and Placement* populates planned regions with editable 3D assets and refines their arrangements and interactions with terrain.

composed of an intent analysis agent and a scene planning agent. Together, they convert the open-ended user prompt into a structured scene specification $\mathcal{P}$, which serves as the shared semantic interface for subsequent terrain construction and regional object generation.

#### **Intent Analysis.**

Given the user prompt $q$, the intent analysis agent extracts and normalizes the constraints explicitly expressed by the user, including the scene type, theme and visual style, key regions and objects, spatial relationships, and user preferences. This stage only summarizes information already contained in the prompt and neither introduces new scene content nor completes unspecified attributes. By separating explicit constraint extraction from missing-information completion, it preserves the original user intent and provides reliable constraints for subsequent scene planning.

#### **Scene-Level Planning.**

Conditioned on the original prompt and its explicit constraints, the scene planning agent resolves ambiguous descriptions while preserving the user requirements and completes unspecified information required by downstream generation modules according to a predefined scene-specification schema. The resulting scene plan is organized as $$\begin{equation}
\mathcal{P}
=
\left(
\mathcal{R},
\mathcal{C}_{\mathrm{terrain}},
\mathcal{C}_{\mathrm{object}}
\right),
\end{equation}$$

where $\mathcal{R}$ describes the major scene regions, their attributes, and their spatial relationships. The terrain specification $\mathcal{C}_{\mathrm{terrain}}$ describes the terrain types, landform characteristics, surface appearance, and terrain-associated assets required by each region, while the object specification $\mathcal{C}_{\mathrm{object}}$ specifies the required object categories, appearance attributes, approximate densities, and region-level spatial relationships. Global properties, including the scene theme, overall visual style, material preferences, and environmental atmosphere, are retained as shared attributes of the corresponding fields, ensuring that terrain and object generation follow consistent visual and semantic conditions.

This stage produces the structured scene specification required by subsequent scene construction, rather than directly generating terrain geometry or object instances. The resulting specification $\mathcal{P}$ serves as a shared set of semantic and spatial constraints, ensuring a consistent interpretation of the user intent, regional organization, visual style, and scene content across downstream modules.

## 2.2 Global Terrain Generation

Terrain is not only the geometric foundation of a 3D world, but also a global structure that organizes regional semantics, spatial hierarchy, surface appearance, and environmental content. Large-scale landforms determine the overall world shape, perceived scale, and explorable extent, while local relief and surface details further affect navigability, visual realism, and stylistic expression. However, many existing scene-generation pipelines simplify the ground as a planar or weakly varying support and organize scene content primarily by placing objects on top of it. Such planar assumptions cannot adequately represent geometrically expressive landforms, including mountains, canyons, dunes, and terraces, and limit the continuous yet semantically distinct organization of different regions.

WorldClaw therefore introduces a global terrain generation module that transforms the structured scene specification $\mathcal{P}$ produced by intent analysis and planning into a global terrain representation $\mathcal{T}$. The module progressively realizes the terrain requirements through explicit, inspectable, and editable intermediate representations. It comprises three stages: terrain planning refines high-level semantic constraints into an executable terrain specification; terrain asset generation constructs a semantic layout map, reusable terrain-asset prototypes, and surface materials; and terrain generation and refinement instantiates these conditions as a renderable 3D terrain with region-aware semantics, composite landforms, surface appearance, and environmental details. The resulting $\mathcal{T}$ provides a shared geometric foundation and spatial semantics for subsequent regional content generation in Section 2.3.

### 2.2.1 Terrain Planning

The structured scene specification $\mathcal{P}$ describes the regional composition, spatial relationships, and high-level terrain requirements of the target world, but does not yet provide all information required for direct terrain construction. For example, it may not fully specify region boundaries, world scale, landform parameters, asset densities, or material implementations. Directly generating terrain from such high-level constraints would require a single generative process to simultaneously perform semantic interpretation, missing-information completion, and spatial and geometric instantiation. Since the same semantic description may admit multiple plausible terrain designs, the result can appear visually reasonable while deviating from the desired regional relationships, landform hierarchy, or content composition. To bridge the gap between high-level scene semantics and executable terrain construction, we employ a terrain planning agent to produce a structured terrain specification.

#### **Structured Terrain Specification.**

The terrain planning agent converts the terrain-related constraints in $\mathcal{P}$ into a structured terrain specification $$\begin{equation}
\mathcal{P}_{\mathrm{terrain}}
=
\left(
\mathbf{p}_{\mathrm{layout}},
\mathbf{p}_{\mathrm{asset}},
\mathbf{p}_{\mathrm{material}},
\boldsymbol{\theta}_{\mathrm{terrain}}
\right),
\end{equation}$$ where $\mathbf{p}_{\mathrm{layout}}$ specifies region categories, relative positions, adjacency relationships, and approximate coverage; $\mathbf{p}_{\mathrm{asset}}$ describes terrain-associated asset categories, regional affinities, and target densities; $\mathbf{p}_{\mathrm{material}}$ defines the surface types, visual styles, and texture requirements of different regions; and $\boldsymbol{\theta}_{\mathrm{terrain}}$ contains numerical parameters such as world scale, region-specific base elevations, noise frequencies and amplitudes, geomorphic operators and their weights, and boundary-blending widths. We define a standardized schema for these components so that $\mathcal{P}_{\mathrm{terrain}}$ serves as an explicit interface among terrain planning, asset generation, and geometric construction.

#### **Tool-Augmented Planning.**

When the scene specification contains concepts that require external knowledge, the agent invokes a search tool to retrieve relevant references. When textual constraints are insufficient to express complex spatial relationships or visual styles, the agent additionally generates a scene concept image $\mathbf{I}_{\mathrm{concept}}$ as visual conditioning for landform composition, regional layout, and artistic style. The retrieved references and concept image supplement $\mathcal{P}_{\mathrm{terrain}}$ without replacing explicit user constraints; $\mathbf{I}_{\mathrm{concept}}$ is subsequently used as an optional condition for terrain asset generation and regional planning.

### 2.2.2 Terrain Asset Generation

To convert the textual terrain specification into explicit visual and geometric conditions, the terrain asset generation agent takes $\mathcal{P}_{\mathrm{terrain}}$ and the optional concept image $\mathbf{I}_{\mathrm{concept}}$ as conditions and produces $$\begin{equation}
\mathcal{A}_{\mathrm{terrain}}
=
\left(
    \mathbf{I}_{\mathrm{layout}},
    \mathcal{I}_{\mathrm{asset}},
    \mathcal{O}_{\mathrm{asset}},
    \mathcal{M}_{\mathrm{terrain}}
\right),
\end{equation}$$ where $\mathbf{I}_{\mathrm{layout}}$ is a scene layout map that constrains regional distributions, $\mathcal{I}_{\mathrm{asset}}$ is a set of representative asset images, $\mathcal{O}_{\mathrm{asset}}$ is a set of 3D assets intended for subsequent global scattering, and $\mathcal{M}_{\mathrm{terrain}}$ is a set of materials defining surface appearance. These intermediate assets are constructed using image, 3D, and material generation capabilities and serve as explicit inputs to subsequent terrain construction. Both $\mathbf{I}_{\mathrm{layout}}$ and $\mathcal{I}_{\mathrm{asset}}$ are generated by GPT-Image-2 \[63\]

#### **Scene Layout Map.**

Indoor-scene generation commonly represents spatial layouts using floor plans or structured room representations \[90, 65\]. These representations are designed primarily for regular walls and approximately planar regions and are therefore not directly suited to natural terrain with curved boundaries and irregular shapes. We instead generate a global semantic layout map $\mathbf{I}_{\mathrm{layout}}$ from $\mathbf{p}_{\mathrm{layout}}$, using distinct colors to encode predefined terrain categories. The layout map converts textual descriptions of region categories, relative positions, adjacency relationships, and coverage into a unified 2D spatial partition, which is subsequently used for region-mask extraction, height-field generation, material assignment, and asset scattering.

#### **Terrain Asset Prototypes.**

For environmental elements that are repeatedly instantiated across the global terrain, this stage generates reusable 3D asset prototypes without determining instance-specific positions, scales, or orientations. Given the asset requirements $\mathbf{p}_{\mathrm{asset}}$, the agent first generates a representative image set $\mathcal{I}_{\mathrm{asset}}$, including terrain-associated categories such as rocks, vegetation clusters, and landform attachments. The system then uses the image-to-3D capability of Hunyuan3D\[33, 39\] to convert these references into the reusable 3D asset-prototype set $\mathcal{O}_{\mathrm{asset}}$, which provides geometric candidates for subsequent environmental scattering.

#### **Terrain Materials.**

To balance expressive local surfaces with scalable large-area coverage, we employ two complementary pathways, namely generative texture synthesis and procedural material generation, to construct $\mathcal{M}_{\mathrm{terrain}}$ according to $\mathbf{p}_{\mathrm{material}}$. The generative pathway produces texture channels such as albedo, normal, and roughness maps for local surfaces with complex appearance or irregular details. The procedural pathway programmatically assembles Blender material nodes to create tileable and parameter-adjustable surface materials for large-scale regions. Materials from both pathways are associated with the semantic regions in $\mathbf{I}_{\mathrm{layout}}$, ensuring consistency between regional organization and surface appearance.

### 2.2.3 Terrain Generation & Refinement

![](images/181937e0c103ef52bb723c7e46e7fe2dd45406208219e9ff43503ca400338f60.webp)

Figure 2: **Overview of global terrain generation and refinement.**(a) *Initial Height-Field Generation* constructs composite terrain geometry from the semantic layout map and region-specific terrain parameters and assigns materials to the corresponding regions.(b) *Global Terrain Asset Scattering* instantiates terrain-associated assets according to regional semantics and local surface conditions.(c) *Terrain Refinement* renders, inspects, and locally edits the terrain to correct geometric transitions, material scales, asset distributions, and rendering artifacts.

Given the structured terrain specification $\mathcal{P}_{\mathrm{terrain}}$ and the intermediate asset package $\mathcal{A}_{\mathrm{terrain}}$, the terrain generation agent constructs the global terrain representation $\mathcal{T}$. The representation comprises terrain geometry, regional semantics, surface materials, and scattered terrain-associated assets. The process consists of initial height-field generation, global terrain asset scattering, and terrain refinement.

#### **Initial Height-Field Generation.**

As illustrated in Fig. 2(a), the agent parses the scene layout map $\mathbf{I}_{\mathrm{layout}}$, maps its color codes to predefined terrain categories, and extracts a mask for each region $r$. Boundary smoothing produces normalized soft weights $\widetilde{m}_{r}$, allowing height-field generation, material assignment, and subsequent asset scattering to share the same semantic partition. Given the region-level terrain parameters $\boldsymbol{\theta}_{\mathrm{terrain}}$, the global height field is represented as $$\begin{equation}
H(\mathbf{x})
=
\sum_{r}
\widetilde{m}_{r}(\mathbf{x})
\left[
h_{r}
+
\sum_{k} w_{r,k}N_{r,k}(\mathbf{x})
+
\sum_{j}\alpha_{r,j}G_{r,j}(\mathbf{x})
\right],
\end{equation}$$ where $\mathbf{x}$ denotes a 2D position in the terrain domain, $h_r$ is the base elevation of region $r$, $N_{r,k}$ is a noise component at a particular spatial frequency, $G_{r,j}$ is a geomorphic operator such as peak, dune, terrace, or erosion, and $w_{r,k}$ and $\alpha_{r,j}$ control the respective contributions of noise and geomorphic operators \[1\]. Region-specific composition allows different landforms to form a continuous composite height field with irregular boundaries, while explicit scale parameters allow the same construction logic to accommodate different spatial extents. The same regional weights are subsequently used to assign and blend materials from $\mathcal{M}_{\mathrm{terrain}}$ over the corresponding surfaces.

#### **Global Terrain Asset Scattering.**

After establishing the base terrain geometry, the system supplements it with mid-scale environmental details using reusable prototypes from $\mathcal{O}_{\mathrm{asset}}$, as illustrated in Fig. 2(b). This stage handles only basic elements closely associated with terrain and ecological distributions, such as rocks, vegetation clusters, and landform attachments. Objects with explicit functions, instance identities, or complex spatial relationships are deferred to the subsequent regional object generation stage. For each terrain-asset category, the agent samples candidate locations within the corresponding layout masks according to the regional affinities and target densities in $\mathbf{p}_{\mathrm{asset}}$. Local elevation, slope, and surface normals are then used to filter or adjust the sampled instances. Their final scales and orientations are adapted to the local surface to reduce floating, penetration, and unnatural distributions.

#### **Terrain Refinement.**

As illustrated in Fig. 2(c), the initial terrain may still contain abrupt regional transitions, inconsistent landform scales, mismatched texture proportions, unnatural asset distributions, or local rendering artifacts. Powered by BlenderMCP \[2\], the terrain refinement agent re-renders the scene from predefined viewpoints, inspects its geometry, materials, scattering results, and rendering configuration, and performs localized corrections according to the detected issues. Editable variables include region-specific terrain parameters, boundary blending, material texture scales, asset densities and transforms, and, when necessary, environment lighting and rendering settings. The loop continues until no substantial issue is detected or a predefined iteration budget is reached, improving local geometry and visual quality while preserving the semantic layout and global spatial organization.

## 2.3 Regional Object Generation and Placement

Section 2.2 constructs a global terrain with explicit region-level semantics, but primarily focuses on large-scale landforms, basic surface appearance, and terrain-associated elements, leaving fine-grained scene objects with explicit functions and spatial relationships uninstantiated. To populate selected regions while preserving the global terrain structure, we introduce a regional object generation and placement module. The module combines the scene specification $\mathcal{P}$ from Section 2.1 with the generated terrain $\mathcal{T}$, and plans, generates, and edits only those regions that require further development. This regionalized formulation avoids processing the complete scene in a single pass and provides fine-grained control over regional functions, object compositions, spatial layouts, and visual styles. The overall process comprises regional planning, object generation and placement, and scene refinement.

### 2.3.1 Regional Planning

The region set $\mathcal{R}$ and object requirements $\mathcal{C}_{\mathrm{object}}$ in the scene specification describe the global regional organization and high-level object requirements, but do not yet determine which regions should be refined or provide executable regional object configurations. The regional planning agent therefore jointly examines $\mathcal{P}$ and $\mathcal{T}$, prioritizes regions with uninstantiated object requirements whose local terrain can support the requested functions, selects a subset $\mathcal{R}^{+}\subseteq\mathcal{R}$ for further development, and refines the scene-level constraints into

$$\begin{equation}
\mathcal{P}_{\mathrm{regional}}
=
\left\{
\left(
r,
\phi_{r},
\mathcal{C}^{\mathrm{object}}_{r},
\mathbf{p}^{\mathrm{spatial}}_{r},
\mathbf{p}^{\mathrm{appearance}}_{r}
\right)
\;\middle|\;
r\in\mathcal{R}^{+}
\right\},
\end{equation}$$

where each tuple, denoted $\mathcal{P}_r$, corresponds to a selected region $r\in\mathcal{R}^{+}$: $\phi_r$ denotes its functional role, $\mathcal{C}^{\mathrm{object}}_r$ specifies the categories, counts, and densities of objects to be introduced, $\mathbf{p}^{\mathrm{spatial}}_r$ describes object–object and object–terrain relationships, and $\mathbf{p}^{\mathrm{appearance}}_r$ defines region-level appearance and style requirements. Regional planning completes only the region-level information that remains uninstantiated in the scene specification, while preserving the existing region semantics and relationships in $\mathcal{R}$. When textual constraints are insufficient to specify the desired appearance, the optional concept image $\mathbf{I}_{\mathrm{concept}}$ supplements the regional specification as a visual reference without replacing explicit constraints derived from the user intent. Consequently, $\mathcal{P}_{\mathrm{regional}}$ serves as an explicit interface between global scene planning and subsequent object generation and placement.

### 2.3.2 Object Generation & Placement

To support controllable object generation and placement over the generated terrain, we decompose this stage into three sequential and reusable skills: *region composition*, *object generation*, and *object placement*. Region composition produces a terrain-conditioned 2D layout prior, object generation separates and reconstructs individual instances from the composition image, and object placement recovers their positions, scales, and orientations in the terrain coordinate system. For each region $r$, this stage produces an object set

$$\begin{equation}
\mathcal{O}_{r}
=
\left\{
\left(
M_i,
\mathcal{U}_i,
T_{\mathrm{place}}^{i}
\right)
\right\}_{i=1}^{n_r},
\end{equation}$$

where $M_i$, $\mathcal{U}_i$, and $T_{\mathrm{place}}^{i}$ denote the geometry, appearance attributes, and placement transformation of object $i$, respectively. By coordinating the three skills, the regional agent progressively converts $\mathcal{P}_r$ into a 3D object layout consistent with both the synthesized composition and the underlying terrain, while retaining an instance-level representation for subsequent editing and refinement.

#### **Region Composition.**

For each selected region $r$, the agent first renders the existing terrain and records the associated camera parameters $\kappa_r=(K_t,E_t)$, producing a terrain image $\mathbf{I}^{\mathrm{terrain}}_r$. In contrast to directly synthesizing an isolated regional image, this rendering preserves local topography, material appearance, viewing direction, and surrounding spatial context. The agent then converts $\mathcal{P}_r$ into a structured regional prompt and generates a region composition image conditioned on the terrain rendering, regional specification, and optional concept image:

$$\begin{equation}
\mathbf{I}^{\mathrm{comp}}_r
=
\mathcal{G}_{\mathrm{image}}
\left(
\mathbf{I}^{\mathrm{terrain}}_r,
\mathcal{P}_r,
\mathbf{I}_{\mathrm{concept}}
\right).
\end{equation}$$

The terrain rendering and camera parameters provide explicit guidance for retaining the underlying topography and viewpoint, while the regional specification controls the categories, styles, densities, and spatial relationships of newly introduced content. The composition $\mathbf{I}^{\mathrm{comp}}_r$ is not treated as final 3D geometry; instead, it serves as an explicit 2D layout prior that jointly constrains object appearance and spatial organization in the subsequent reconstruction and placement stages.

#### **Object Generation.**

The region composition typically contains multiple objects with substantially different scales and poses. Reconstructing the complete image as a single 3D scene makes it difficult to preserve instance-level reconstruction quality, separate object boundaries, and recover accurate placements. We therefore employ text-guided SAM3 \[7\] to extract individual 2D object instances from $\mathbf{I}^{\mathrm{comp}}_r$. In addition to full-image inference, overlapping sliding-window inference improves recall across object scales. Local predictions are mapped back to the region-composition image coordinate system and then deduplicated and merged according to semantic labels and spatial overlap.

For each segmented instance $i$, we construct an object-centric image $\mathbf{I}_i$ and mask $S_i$ by cropping and enlarging its corresponding region. Let $A_i$ denote the homogeneous affine transformation from the region-composition coordinates to the object-centric image coordinates. Given the regional terrain-camera intrinsics $K_t$, the equivalent intrinsics after cropping are $$\begin{equation}
\widehat{K}_{i}
=
A_iK_t.
\end{equation}$$

In homogeneous image coordinates, a pixel in the object-centric image can be mapped back to the region composition using $A_i^{-1}$. Because cropping and resizing modify only the image coordinate system, the camera extrinsics remain $E_t$. Recording $A_i$ and $\widehat{K}_i$ therefore preserves the original image location and its geometric relationship with the terrain camera when a small object is enlarged.

SAM3D \[13\] then takes $\mathbf{I}_i$ and $S_i$ as input and predicts an object mesh $M_i$, appearance attributes $\mathcal{U}_i$, a local-to-object-camera transformation $T_{l2c}^{i}$, and reconstruction-camera intrinsics $K_i^{o}$. We distinguish the cropped terrain camera from the object reconstruction camera internally estimated by SAM3D. Let $M_i^{c}=T_{l2c}^{i}M_i$ denote the reconstructed mesh in the object-camera space. Because single-view reconstruction may introduce scale deviations, we perform image-space scale calibration. Let $\mathcal{B}(\mathbf{I})$ denote the ratio between the foreground bounding-box area and the image area, and let $b_i^{\mathrm{ref}}=\mathcal{B}(\mathbf{I}_i)$. We iteratively adjust a scale factor $\lambda_i$ about the mesh center until $$\begin{equation}
-\epsilon_i^{-}
\leq
\mathcal{B}\!\left(\Pi\!\left(K_i^{o},\lambda_i M_i^{c}\right)\right)-b_i^{\mathrm{ref}}
\leq
\epsilon_i^{+},
\end{equation}$$

where $\Pi(\cdot)$ denotes rendering projection, and $\epsilon_i^{-}$ and $\epsilon_i^{+}$ control the tolerances for under- and over-projection, respectively. The asymmetric tolerance more strongly suppresses oversized reconstructions while allowing slight under-coverage caused by segmentation boundaries and single-view ambiguity. This calibration corrects the reconstructed scale within the object-camera coordinate system; the subsequent placement scale transfers the calibrated object from the object-camera coordinate system to the terrain-camera coordinate system.

#### **Object Placement.**

After generating each object, we recover its 3D placement using a pair of corresponding rays from the object reconstruction camera and the regional terrain camera. We first cast a ray through the object-center pixel and intersect it with the camera-space mesh $M_i^c$, obtaining an object reference point $P_o$ and its depth $Z_o$. The focused-image center is then mapped back to the region composition using $A_i^{-1}$, and a second ray is cast from the terrain camera through the mapped pixel. The nearest positive intersection with the terrain mesh $M_t$ defines the target terrain anchor $P_t$ and its depth $Z_t$. Because $\widehat{K}_i=A_iK_t$ and the extrinsics remain unchanged, the ray from the focused-image center is geometrically equivalent to this inverse-mapped ray. This property allows high-resolution object reconstruction without sacrificing subsequent placement accuracy.

Under the assumptions of approximately square pixels and locally uniform perspective scaling, the initial 3D scale that preserves the apparent object size between the object-camera and terrain-camera coordinate systems is $$\begin{equation}
s_i
=
\frac{Z_t}{Z_o}
\frac{f_i^{o}}{\widehat{f}_i},
\end{equation}$$

where $f_i^{o}$ denotes the focal length of the object reconstruction camera, while $\widehat{f}_i$ is obtained directly from the equivalent intrinsics $\widehat{K}_i$. Let $R_i$ denote the relative rotation determined by the two camera extrinsics. For a mesh retained in the local coordinate system of SAM3D, the complete placement transformation is $$\begin{equation}
T_{\mathrm{place}}^{i}
=
\begin{bmatrix}
s_iR_i & P_t-s_iR_iP_o \\
\mathbf{0}^{\mathsf T} & 1
\end{bmatrix}
T_{l2c}^{i}.
\end{equation}$$

The translation term maps $P_o$ exactly to $P_t$. If $T_{l2c}^{i}$ has already been baked into the exported mesh vertices, the rightmost $T_{l2c}^{i}$ is omitted to avoid a duplicate transformation. Finally, to reduce slight floating caused by mesh discretization and single-view depth errors, we jointly search the anchor depth and isotropic scale along the terrain-camera ray while preserving the 2D projection. The search terminates when the contact ratio between the bottom object voxels and terrain reaches a threshold; otherwise, the candidate with the highest contact ratio is retained.

### 2.3.3 Scene Refinement

![](images/8fdbfc5131a887ccb1320756f08a47886a444d2e66c0da439b6ea37d5d325d3b.webp)

Figure 3: **Scene refinement.** (a) *Object Refinement* processes objects from a report queue, evaluates pose, mesh quality, and scale against semantic and regional context, applies targeted edits, and verifies the result through re-rendering. (b) *Terrain Refinement* examines support-surface quality and object-terrain collisions, applies local co-deformation to defects such as floating, and updates the report after re-rendering.

Although the preceding stages provide independent object meshes and their initial terrain-aligned placements, a regional scene may still contain inconsistent object scales or poses, insufficient local geometry or appearance quality, and object-terrain contact defects such as floating, excessive penetration, or unstable support. We therefore introduce a scene refinement agent that connects to a 3D engine such as Blender through an executable interface such as the Model Context Protocol (MCP). As shown in Fig. 3, the agent maintains a task queue consisting of diagnostic renders and status reports, and performs object refinement followed by terrain refinement.

#### **Object Refinement.**

As illustrated in Fig. 3(a), for each pending object, the agent evaluates pose, mesh quality, and scale using its semantic category and geometric properties together with the design and object composition of the surrounding region. Objects with inconsistent scales or implausible orientations are corrected by updating their placement transformations. For SAM3D reconstructions with insufficient geometry or appearance quality, we further condition Hunyuan3D on both the scale-calibrated coarse mesh and the object-centric image. The coarse mesh provides a structural constraint, while the image supplies shape and appearance cues, allowing Hunyuan3D \[33, 39\] to improve local surface geometry and generate higher-quality textures or PBR materials while limiting unintended changes to object identity and overall shape. The refined asset inherits the existing $T_{\mathrm{place}}^{i}$, and can therefore replace the coarse reconstruction without repeating placement. The agent then re-renders the processing object and updates its report until pose, mesh quality, and scale pass the corresponding checks.

#### **Terrain Refinement.**

Once all objects in the pending queue have been refined, the agent proceeds to terrain refinement. As shown in Fig. 3(b), this stage evaluates terrain-surface quality together with object–terrain collision and contact, focusing on floating, excessive penetration, and unstable support. When a defect is detected, the agent performs object–terrain co-deformation within the local support region. Depending on the object category and contact state, the object may be vertically repositioned or partially embedded, while the supporting terrain is locally displaced, flattened, or smoothed to conform to the object footprint. All modifications are restricted to the support region to preserve the global landform and neighboring terrain structures. After each edit, the agent re-renders the scene from diagnostic viewpoints and updates the terrain report according to the support-surface and collision checks. Refinement continues until the current task passes the checks or reaches the predefined iteration budget.

# 3 Experiments

In this section, we first report the implementation details of WorldClaw, including the foundation models, scene-construction configuration, refinement settings and rendering setup. We then present qualitative results across diverse open-world prompts from both global orbit and local walk views. Finally, we compare WorldClaw with representative text-driven 3D scene generation methods.

## 3.1 Implementation Details

WorldClaw uses Claude Opus 4.8 \[3\] as the underlying agent model. We develop a set of task-specific agent skills that extend the agent with the pretrained foundation models (GPT-Image-2, SAM3, SAM3D, and Hunyuan3D) and executable 3D tools required for scene generation. During object quality refinement based on HunYuan3D, we provide $2048\times2048$ PBR texture maps for large objects and $1024\times1024$ maps for small objects. All experiments are run on a server equipped with 4 NVIDIA H20 GPUs. Terrain generation, object generation and placement, scene refinement and image rendering are conducted in Blender 5.1.1.

## 3.2 Qualitative Results

Figures 4–7 show four representative worlds generated from open-ended prompts: a tropical pirate island, a river canyon with tribal settlements, a desert battlefield, and a snow-covered mountain valley with futuristic facilities. The cases span different terrain structures, scene scales, content densities, and visual styles. Each figure contains the input prompt, a global view, regional views, and walk views followed by their instance, depth, and normal rendering images.

The global orbit views highlight the diversity of the generated world structures. The tropical island contains irregular coastlines and separated land regions; the canyon is organized around a continuous river and

![](images/e7208aafaf4974cb882241acb3041fd13ef6c214dd2e2a99d24eb23359a3bde4.webp)

Figure 4: **Tropical pirate stronghold.** An island terrain organizes dense vegetation, settlements, docks, and ships into distinct coastal regions. The figure presents the global composition, regional close-ups, local walk views, and their corresponding instance, depth, and normal renderings.

![](images/6bb9fc53cc25fa1a12c01505d8eba8f5882b9dc8fe68826e8b780c19133f461f.webp)

Figure 5: **Canyon with tribal settlements.** A continuous river connects the canyon, valley floor, vegetation, and settlement regions across substantial elevation changes. Global and regional views are complemented by local walk views and the corresponding instance, depth, and normal renderings.

![](images/af953566831f497a56689d2a7bdb7b27c8c1f4744ae79b0f21f5c6b139cb90f2.webp)

Figure 6: **Thrilling battlefield in the desert.** Layered rocky landforms surround open combat areas and populated compounds containing buildings, defensive structures, and vehicles. The figure shows the global and regional organization together with local walk views and their instance, depth, and normal renderings.

![](images/a65454dfaa67d71c2a24eb4688ea64b7a21102cdaf3c737440750506321dbf4e.webp)

Figure 7: **Snow-covered mountain valley with style of Command &amp; Conquer: Red Alert.** The enclosing mountain terrain contains multiple regions populated with futuristic facilities, communication structures, and vehicles. Global, regional, and local walk views are shown with the corresponding instance, depth, and normal renderings.

substantial elevation variation; the desert combines broad open areas with layered rocky landforms; and the snow-covered scene forms an enclosed mountain valley containing multiple functional regions. These examples show that WorldClaw can express different landform compositions within a coherent terrain foundation, rather than constructing the world as a collection of disconnected local scenes.

The local walk views further reveal region-specific content, including settlement buildings, vegetation, docks, defensive structures, communication facilities, and vehicles. Their distributions vary according to the terrain and function of each region, while open areas are retained where required by the scene design. The corresponding instance, depth, and normal renderings expose the independent scene components, terrain relief, and explicit object surfaces. The final scenes generally maintain plausible object scales, orientations, and object–terrain contacts over both approximately level and sloped surfaces. Together, these visualizations are consistent with the explicit representation of WorldClaw, in which the global terrain and regional objects remain independently manageable textured meshes.

## 3.3 Qualitative Comparison

As shown in Fig. 8, we qualitatively compare SynCity \[19\], Marble \[87\], MajutsuCity \[32\], WorldGen \[83\], GPT 5.6 Sol \[62\] and WorldClaw. For each method, we show four immersive walk views covering different parts of the generated world.

#### **Terrain and Region Organization.**

We first compare the geometric expressiveness of the generated terrain and the spatial organization of semantically different regions. SynCity supports scene-scale synthesis through block-wise 3D latents, although its generated regions exhibit weaker long-range organization and less clearly articulated transitions between terrain types. Marble achieves high visual richness in individual views, but the displayed terrain lacks explicit region-level organization. MajutsuCity yields structured building and asset layouts, but its city-oriented design emphasizes instance arrangement over large-scale landform construction, leading to comparatively regular ground geometry. WorldGen produces a coherent and traversable village environment, but its displayed views are dominated by relatively flat and homogeneous terrain. GPT-5.6 Sol demonstrates that a coding agent equipped with structured planning and domain-specific skills can construct a complete terrain-and-object layout. However, its terrain is realized using relatively simple geometric forms, resulting in less expressive landforms and coarser transitions between regions. In contrast, WorldClaw uses a semantic layout map to construct a continuous global terrain, producing pronounced elevation variation and semantically distinct yet spatially connected regions.

#### **Content Richness and Prompt Alignment.**

We next assess the richness of the generated scene content and its semantic alignment with the input prompt. SynCity captures the overall medieval theme, but some local regions contain relatively coarse or highly repeated structures, reducing the specificity of the generated content. Marble produces visually rich individual views, but its content is dominated by buildings and vegetation, with comparatively few object categories. This results in lower scene diversity and weaker coverage of the requested elements. MajutsuCity produces well-arranged buildings and assets, reflecting its strength in instance-level layout generation; however, its content remains primarily organized around urban structures and therefore aligns less closely with the requested village setting. WorldGen generates detailed local structures and coherent village content, but exhibits relatively limited content variation across the displayed views. GPT-5.6 Sol captures the main semantic elements of the prompt, but represents many objects using simplified or repeated geometry with limited surface detail and stylistic variation. Although the resulting scene contains the requested content, its assembled, blockout-like appearance is less visually polished. WorldClaw retains open terrain where required and selectively introduces settlements, vegetation, animals, and environmental objects into different regions. This results in richer content variation and closer alignment between the requested scene elements and their regional functions.

#### **Free-Viewpoint Appearance and Scene Representation.**

The four ground-level views further reveal differences in geometric stability and scene representation. SynCity produces a persistent 3D representation, although its block-wise generation can result in coarse local geometry and visible inconsistencies between neighboring regions. Marble maintains high visual fidelity within a limited spatial neighborhood, but its quality degrades as the camera moves over longer distances. Distant regions exhibit increasingly incomplete

![](images/72395000674ecfd17f15d2df26e6f4d585a5e3a5494bd020cfb6c6201131c22e.webp)

Figure 8: Qualitative comparison with the representative text-driven 3D scene generation methods. All methods are conditioned on prompts that share the same medieval-village theme and comparable scene requirements, with the wording adapted when necessary to each method’s input format.

or distorted geometry, while close-range views can expose discrete Gaussian primitives and unstable surfaces. Both SynCity and Marble represent the generated output primarily at the scene level and do not expose independently controllable object assets. MajutsuCity retains independently controllable assets, but its free-viewpoint results are more strongly shaped by its regular city layouts. WorldGen produces explicit textured meshes and maintains stable local structures across traversable views, making it the closest baseline to WorldClaw in terms of downstream usability. GPT-5.6 Sol also produces explicit 3D geometry and independently controllable objects. Nevertheless, its simplified object geometry, basic materials, and limited visual coherence reduce the fidelity and aesthetic quality of the walk views. WorldClaw combines an explicit global terrain with independently reconstructed and placed object meshes. Consequently, the displayed views preserve both large-scale terrain structure and populated local content while retaining instance-level editability.

# 4 Related Work

3D scene generation has attracted increasing attention in computer vision and graphics \[85, 77, 21\]. In this section, we review representative studies on static 3D scene generation and categorize existing methods into four paradigms: *procedural generation* (Section 4.1), *visual-prior-based generation* (Section 4.2), *native 3D generation* (Section 4.3), and *LLM-driven generation* (Section 4.4).

## 4.1 Procedural 3D Scene Generation

Procedural generation synthesizes scene content through predefined algorithms, rules, and executable programs, and has long served as a fundamental paradigm for virtual environment creation. According to the evolution of generation paradigms, existing procedural approaches can be broadly categorized into classical procedural generation and LLM-guided procedural generation.

**Classical procedural generation.** Classical procedural methods construct virtual environments by explicitly encoding generation rules, stochastic models, or grammar-based algorithms. They have been extensively applied to the synthesis of terrains \[60, 24\], vegetation \[84, 16\], and buildings and cities \[64, 86, 59\], and have become a standard content-generation technique in games, films, simulation, and virtual-world creation \[26, 75\]. Owing to their controllability, scalability, and repeatability, procedural methods are also well suited for constructing synthetic datasets with automatically generated geometry, materials, and annotations for computer vision. Representative examples include the Infinigen series: Infinigen \[67\], which procedurally synthesizes natural environments containing terrains, vegetation, animals, and materials; Infinigen Indoors \[68\], which extends the framework to complete indoor environments; and Infinigen-Articulated \[35\], which further introduces articulated assets with physical properties and simulator-ready annotations.

**LLM-guided procedural generation.** Recent advances in large language models (LLMs) and multimodal foundation models have enabled procedural generation to be driven by natural language and visual conditions. Rather than manually specifying procedural parameters, these methods employ LLMs to interpret user intent, organize generation workflows, and coordinate procedural modules. CityX \[106\] and SceneX \[110\] utilize LLM planners and multi-agent systems to orchestrate procedural pipelines for large-scale urban scenes and natural environments. LatticeWorld \[18\] translates multimodal instructions into symbolic layouts and environmental configurations that are executed in Unreal Engine, while LandCraft \[53\] combines semantic layouts, height maps, and procedural terrain modules to synthesize structured landscapes. Compared with classical procedural generation, these methods substantially improve semantic controllability and automation. Nevertheless, scene synthesis still fundamentally depends on predefined procedural operators and handcrafted generation modules, limiting the flexibility and generality of procedural world construction.

## 4.2 Visual-Prior-Based 3D Scene Generation

Visual-prior-based methods leverage pretrained image or video generative models to synthesize visual observations and lift them into 3D through depth estimation, geometric reprojection, multi-view fusion, or explicit representation optimization. Based on their dominant scene-construction strategies, existing methods can be broadly organized into progressive scene expansion, global scene initialization, structured scene generation, and video-guided world generation.

**Progressive scene expansion.** One line of research progressively synthesizes and integrates visual observations along camera trajectories to extend scene coverage and construct an explorable 3D environment. Infinite Nature \[50\], InfiniteNature-Zero \[43\], Persistent Nature \[9\], and DiffDreamer \[6\] primarily focus on extending natural scenes over long-range camera motion. SceneScape \[22\] combines text-conditioned view synthesis with monocular depth estimation to generate geometrically consistent long-term views, while WonderJourney \[104\] constructs sequences of diverse yet semantically connected point-cloud scenes. ScenePainter \[89\] further improves long-range consistency by mitigating semantic drift during successive scene expansion.

Other methods following this incremental construction paradigm place greater emphasis on integrating generated observations into a persistent scene-level representation. Text2Room \[27\] progressively synthesizes RGB-D observations from selected viewpoints and fuses the resulting geometry into a seamless textured mesh of an indoor environment. LucidDreamer \[14\] alternates between image inpainting, depth-based point-cloud expansion, and geometric alignment before optimizing the accumulated observations as a unified 3D Gaussian scene. RealmDreamer \[74\] similarly constructs a forward-facing 3D Gaussian representation using diffusion-based inpainting and monocular depth supervision. WonderTurbo \[61\] accelerates incremental geometry and appearance construction through efficient depth completion, Gaussian updates, and lightweight diffusion inpainting. Beyond individual environments, WonderWorld \[105\] enables low-latency, user-controlled expansion of connected 3D scenes, whereas Infinicity \[48\], CityDreamer \[91\], and GaussianCity \[92\] extend generative scene construction toward large-scale urban environments.

**Global scene initialization.** Rather than constructing a scene solely through sequential extrapolation, another line of work first establishes a globally coherent visual proxy, typically in the form of an omnidirectional panorama, and subsequently lifts it into 3D. PERF \[80\] represents an early attempt to reconstruct a panoramic neural radiance field from a single panorama by combining panoramic depth estimation with progressive RGB-D inpainting. More recent methods combine generative panoramic priors with efficient 3D Gaussian Splatting. FastScene \[57\] generates a text-conditioned indoor panorama, synthesizes additional observations through progressive inpainting, and reconstructs the environment using panoramic Gaussian splatting. DreamScene360 \[108\] generates a globally coherent panorama and lifts it into an unconstrained 3D Gaussian scene. HoloDreamer \[109\] employs a high-resolution equirectangular panorama as a holistic scene initialization and adopts a two-stage Gaussian reconstruction process to produce view-consistent, enclosed 3D worlds. SceneDreamer360 \[44\] further improves text-conditioned panoramic generation and introduces point-cloud-based initialization for spatially consistent panoramic Gaussian reconstruction.

Beyond direct panoramic lifting, LayerPano3D \[96\] and Scene4U \[31\] decompose panoramic observations into multiple depth or semantic layers to recover occluded content and obtain more structured scene representations. HunyuanWorld 1.0 \[78\] further integrates panoramic generation, geometric reconstruction, and semantic scene decomposition into a unified framework for producing explorable and structured 3D environments. Global initialization provides a more coherent scene-level prior and reduces the long-range drift associated with sequential extrapolation.

**Structured scene generation.** More recent methods seek to construct scenes as collections of semantically meaningful instances or independently manageable 3D components, rather than representing the entire environment as a single mesh or 3D Gaussian. General image-to-3D models such as SAM3D \[13\] provide open-set object reconstruction priors that can be applied to individual scene elements. MIDI \[30\] extends pretrained object-generation priors to jointly generate multiple 3D instances while modeling their interactions and spatial relationships. SceneTransporter \[82\] similarly recovers multiple scene entities and their structural arrangements from visual observations.

A modular line of research explicitly decomposes scene construction into object-level stages. SceneMaker \[73\] separates object de-occlusion, 3D generation, and pose estimation to improve open-set scene construction under severe occlusion. CAST \[100\] and related approaches recover individual objects together with their spatial configurations, while Sketch2Scene \[93\] extracts semantic components and layout information from a generated isometric image and instantiates the resulting scene through a procedural game-engine pipeline. Other methods incorporate hierarchical parsing, background reconstruction, and structural or physical constraints to obtain independently editable or replaceable scene components \[17, 71\]. WorldGen \[83\] combines language-based layout reasoning, procedural blockouts, navigation constraints, reference-image generation, holistic reconstruction, scene decomposition, and object-level enhancement to produce traversable and editable 3D worlds compatible with standard game engines. Compared with monolithic scene representations, these methods provide stronger support for instance-level manipulation and downstream interaction.

**Video-guided world generation.** Video generative models provide temporally coherent visual observations under continuous camera motion, offering denser multi-view evidence for static 3D scene construction. Scene Splatter \[107\] uses video diffusion to synthesize consistent novel views and iteratively refine a global 3D Gaussian representation, whereas Wonderland \[46\] directly predicts a 3D scene representation from camera-conditioned video latents. To enlarge the range of exploration, WorldExplorer \[72\] coordinates multiple autoregressive camera trajectories using persistent scene memory, while FlexWorld \[12\] progressively integrates generated observations through geometry-aware fusion. More recently, HY-World 2.0 \[34\] unifies video-based world expansion with feed-forward 3D reconstruction in a multi-modal world model, using video diffusion to generate extended scene observations and WorldMirror 2.0 \[52\] to recover geometrically consistent 3D world representations from multi-view images or videos.

## 4.3 Native 3D Scene Generation

Native 3D methods directly model scene geometry or its latent 3D representations without relying on lifting independently generated visual observations, thereby avoiding the geometric ambiguities and structural inconsistencies introduced by image- or video-based reconstruction. According to their scene generation strategies, existing methods can be broadly categorized into holistic scene generation, progressive scene expansion, and synchronized scene generation.

**Holistic scene generation.** Early native 3D methods directly synthesize complete scenes within a predefined spatial extent. DiffInDScene \[37\] generates global occupancy using cascaded sparse diffusion and reconstructs indoor details through overlapping TSDF blocks. XCube \[69\] adopts hierarchical sparse-voxel diffusion to improve scene resolution and semantic attribute capacity. Frankenstein \[94\] jointly decodes multiple semantic signed distance fields from a shared tri-plane representation, preserving separable indoor components, while L3DG \[70\] introduces diffusion in a compressed 3D Gaussian latent space for renderable room generation. For outdoor environments, CADD \[29\] and CymbaDiff \[47\] synthesize semantic scene volumes through multi-scale discrete diffusion, sparse absorbing refinement, and structured spatial sequence modeling. More recently, NuiWorld \[42\] represents varying numbers of scene chunks as variable-length latent sequences, enabling more flexible scene extents while still generating all chunks jointly within a single global generative process. Although these methods produce globally consistent scene representations, their generation capacity remains coupled to a predefined spatial support.

**Progressive scene expansion.** Progressive methods relax the fixed-scene assumption by formulating scene generation as conditional 3D continuation. Starting from a seed region, they repeatedly synthesize neighboring scene content conditioned on previously generated geometry. BlockFusion \[88\] constrains overlapping latent tri-planes with known scene content throughout reverse diffusion, enabling iterative extrapolation of new mesh blocks. SceneFactor \[5\] decomposes scene generation into semantic latent outpainting followed by geometry refinement through unsigned distance fields, while SemCity \[40\] progressively extends outdoor semantic voxel fields via tri-plane manipulation. NuiScene \[41\] instead explicitly learns conditional distributions between neighboring vector-set scene chunks, avoiding repeated diffusion resampling during inference. WorldGrow \[45\] further introduces object-level structured latents and performs coarse-to-fine 3D block inpainting to jointly generate geometry and appearance. GaussianGPT \[79\] serializes quantized 3D Gaussians into autoregressive tokens, supporting unified scene generation, completion, and continuation. Although progressive generation enables scalable scene expansion, its locally conditioned synthesis remains generation-order dependent and may accumulate layout drift and long-range semantic inconsistencies.

**Synchronized scene generation.** Rather than generating scene blocks sequentially, synchronized methods jointly optimize multiple overlapping regions to improve global consistency. LT3SD \[58\] establishes coarse global structures through latent-tree outpainting before jointly denoising overlapping latent patches at finer resolutions. TRELLISWorld \[11\] applies object-level 3D diffusion priors across all overlapping latent tiles and aggregates their predictions throughout the denoising process. Extend3D \[103\] enlarges the latent space of pretrained object models and generates larger scenes by coupling the denoising trajectories of neighboring subregions. WorldFlow3D \[36\] instead formulates scene generation as hierarchical flow matching from coarse geometry to fine geometry and appearance, synchronizing overlapping volumetric regions through merged velocity fields. Compared with progressive expansion, synchronized generation substantially improves global coherence and boundary consistency between neighboring regions, but typically requires the target scene extent to be specified in advance, with computation and memory consumption increasing rapidly as scene scale grows.

## 4.4 LLM-Driven 3D Scene Generation

LLM-driven methods leverage large language models to interpret user intent, reason about spatial relationships, generate executable scene representations, and orchestrate downstream generation tools. According to the evolution of system capabilities, existing approaches can be broadly categorized into language-guided scene planning, hierarchical and interactive scene construction, and agentic scene generation.

**Language-guided scene planning.** Early work primarily employs LLMs to translate natural language into scene layouts, object relationships, or executable scene descriptions. Holodeck \[95\] and I-Design \[8\] infer object sets and spatial relationships from user instructions, followed by asset retrieval and geometric layout optimization. 3D-GPT \[76\] converts textual descriptions into procedural functions and parameterized scene representations, while SceneCraft \[28\] further compiles relational scene graphs into executable Blender Python programs. These methods enable natural language to directly participate in high-level scene planning and procedural execution, but typically rely on one-shot planning with limited iterative refinement.

**Hierarchical and interactive scene construction.** Subsequent research extends LLM-driven generation toward larger-scale planning, richer scene hierarchies, and visually grounded interaction. HSM \[66\] and OptiScene \[97\] improve hierarchical indoor scene organization and preference-aware layout generation. CityCraft \[15\], MajutsuCity \[32\], Yo’City \[56\], and MANSION \[10\] further expand LLM planning to city-scale environments, architectural styles, functional zoning, and multi-floor buildings. Meanwhile, SceneThesis \[49\], spatially contextualized VLM agents \[51\], and HOLODECK 2.0 \[4\] incorporate image guidance, structured spatial memory, and interactive editing, gradually transforming LLM-driven scene generation from one-shot layout prediction toward visually grounded and iterative scene construction. Although these methods significantly improve planning quality and interaction capability, scene generation is still largely constrained by predefined generation pipelines and limited feedback mechanisms.

**Agentic scene generation.** More recent work formulates 3D scene generation as an observable, executable, and self-correcting agentic process. SceneWeaver \[99\], SAGE \[90\], and SceneSmith \[65\] iteratively modify scenes through tool invocation, visual feedback, and physical verification. VIGA \[102\] adopts a code–execute–render–inspect loop for long-horizon optimization of graphics programs, while SceneCode \[81\] compiles user requests into executable scene-generation programs and supports local regeneration through code repair and render-based verification. By explicitly integrating reasoning, execution, observation, and feedback, these agent-based systems substantially improve the autonomy and robustness of scene generation.

# 5 Limitations

While WorldClaw demonstrates the potential of agentic pipelines for open-world 3D scene generation, several limitations remain.

**High dependency on underlying models.** WorldClaw decomposes world construction into multiple stages coordinated by heterogeneous models: large language models perform planning and procedural design, image generation models produce semantic layouts and regional object compositions, and 3D generation models reconstruct individual assets. Although this decoupling improves stage-wise controllability, it places strong demands on the generalization capabilities of the underlying models. In our experiments, current open-source language models often struggled to generate procedural terrain and materials that were both executable and consistent with user requirements. Likewise, open-source image generation models frequently failed to produce usable semantic layout maps or to preserve object appearance and pose during object-image generation and extraction. The visual quality of the final scene is also directly bounded by the 3D generation backbone, as low-fidelity geometry and textures noticeably reduce immersion. Consequently, fully validating this decoupled pipeline at the current stage still requires capable models such as Claude Opus 4.8, GPT-Image-2, and Hunyuan3D.

**Stability risks in code generation.** Several stages of WorldClaw rely on LLM-generated programs for terrain construction, procedural material generation, asset placement, and local refinement. However, consistently translating high-level natural-language requirements into concrete programs remains difficult. Errors in scale estimation, numerical parameters, or node connectivity directly manifest in the resulting 3D scene as inconsistent landforms, inaccurate material effects, or object layouts that deviate from the user intent, often necessitating multiple render–inspect–refine iterations. This issue is particularly evident for professional 3D creation software such as Blender, whose APIs and complex node-based workflows remain challenging for current language models. Consequently, material effects that artists can construct with sophisticated node graphs are often reduced to relatively simple approximations in generated programs.

**Efficiency overhead in scene generation.** To construct richly populated 3D scenes with instance-level editability, WorldClaw generates and reconstructs individual objects separately and performs multiple rounds of agentic refinement over the terrain, assets, and their contact relationships. This long-horizon pipeline incurs substantial inference latency and computational cost, both of which increase with the number of objects and refinement iterations. Although this overhead provides additional editability for complex scenes that require fine-grained control, the pipeline can be unnecessarily lengthy and inefficient for simpler scenes that holistic generation methods can synthesize in fewer steps. This efficiency limitation becomes more pronounced when constructing larger or denser 3D worlds.

# 6 Conclusion

In this work, we presented **WorldClaw**, a coarse-to-fine agentic framework for generating explicit, explorable, and editable 3D worlds from open-ended text prompts. The central design of WorldClaw is to decouple global world organization from local instance-level content generation. The system first translates user intent into a structured scene specification and constructs a global terrain with region-aware semantics and multi-scale landform structures. It then selectively generates and places independent 3D objects in regions that require fine-grained content, enriching local scene composition while preserving the established global spatial organization. Render-guided agents further refine terrain appearance, object quality, spatial arrangements, and object–terrain contacts. The resulting worlds consist of explicit terrain and independently manageable textured meshes, supporting free-viewpoint exploration, object-level editing and reuse, and integration with conventional rendering, animation-authoring, and game-engine workflows. Our experiments demonstrate that WorldClaw can generate 3D worlds with diverse landforms, clear regional organization, and rich object composition from open-ended prompts, while achieving an effective balance among scene scale, visual quality, and editability.

The current framework still relies primarily on generative 3D models to reconstruct regional objects. Although such models provide substantial geometric and appearance diversity, they do not consistently recover explicit part hierarchies, parametric structures, articulation definitions, or interaction logic. As foundation models continue to improve in code generation, spatial reasoning, and tool use, code-native 3D modeling offers a complementary direction for addressing these limitations \[55, 111, 23, 98\]. In WorldClaw, we have already explored this direction for terrain appearance generation, where the agent constructs terrain materials through executable procedures such as Blender material-node graphs and shader scripts. These code-driven materials achieve encouraging visual results while remaining explicitly parameterized and readily editable, suggesting that executable programs can effectively represent not only object geometry, but also complex scene appearance. Future work may extend this strategy to replace selected object-generation stages with executable modeling programs, or combine programmatic structure and material construction with generative geometry and appearance priors. Compared with approaches that produce fixed meshes or textures alone, executable representations can explicitly encode object composition, material logic, adjustable parameters, and motion constraints, thereby improving the controllability, reusability, and animatability of generated assets. As the coding capabilities of foundation models continue to advance, we believe that increasingly complete immersive 3D worlds may eventually be constructed primarily, or even entirely, through executable code.

Another important direction is to integrate WorldClaw with more mature production-oriented scene-construction and procedural-content-generation tools. Our current implementation primarily relies on Blender, which provides convenient scriptable access to geometry, materials, and rendering, but large-scale game-world construction additionally requires runtime systems for procedural generation, navigation, physics, and interaction. Game engines such as Unreal Engine provide a more comprehensive ecosystem of procedural-content-generation tools and real-time scene capabilities. Recent efforts that construct generative worlds using game-engine procedural tools further indicate the potential of this direction \[54, 38\]. Integrating the planning and code-generation capabilities of WorldClaw with procedural generation, level editing, shader authoring, physical simulation, and runtime interaction systems in such engines could improve the efficiency, scalability, and practical applicability of large-scale 3D world generation.

More broadly, we envision WorldClaw as a step toward extending generative visual intelligence beyond static output synthesis to the construction of executable, editable, and production-ready 3D content. By combining explicit 3D representations, programmatic geometry and material modeling, and agentic tool use, future generative systems may produce not only the visual appearance of a scene, but also complete 3D worlds whose geometry, materials, internal structures, animation capabilities, and interactive behaviors are jointly defined through executable representations. Such systems could further narrow the gap between open-ended generative models and practical 3D content-production workflows.

Looking further ahead, we hope that world creation will no longer be constrained by the need to manually prepare scene assets, material libraries, or shader programs. Creators would no longer need to devote substantial effort to searching for suitable models, constructing complex material graphs, or implementing specific visual effects. Instead, these technical processes could be handled automatically by agents equipped with code-generation, visual-understanding, and tool-use capabilities. At that point, the central question of 3D content creation would no longer be how to construct every underlying component, but what kind of world the creator wishes to express. We would only need to focus on imagining and creating a world that is uniquely our own—and nothing more.

# 7 Additional Results

Figures 9–15 present additional scenes generated from diverse prompts. These examples include a medieval-style village, snow-covered riverside village, a desert adventure camp surrounded by dragons, an island with Japanese-style towns, a volcanic demon lair, a gemstone mining site, and a mountain valley containing Hobbit-style villages. These results show that WorldClaw can accommodate markedly different world layouts, thematic requirements, and levels of local complexity, underscoring its broad applicability to open-ended world creation. As in the main text, each example is shown through a global view, regional views, and local walk views, accompanied by instance, depth, and normal renderings that expose the underlying explicit scene representation.

![](images/7cd149945345205fe83a146b31cc08c6f40d879b158687bdcb04214fb728e0c7.webp)

Figure 9: **Medieval-style village across diverse terrain.** The scene combines snow-capped mountains, forested plains, waterways, and desert areas, with village buildings, windmills, vegetation, and animals distributed across the different regions. The figure shows the global layout, regional close-ups, local walk views, and their corresponding instance, depth, and normal renderings.

![](images/4f87708451106e9107dfbe839aacc2506bf1a5285ca0d700d3015c32b00dbdcd.webp)

Figure 10: **Snow-covered riverside village.** The village extends along both sides of a frozen river within a mountainous landscape. The figure shows the global layout, regional close-ups, and local walk views together with instance, depth, and normal renderings.

![](images/69b9697679609a64353b1d894fe41a3d06c4c7ae88fafeb3ef17e4f661a3b5b7.webp)

Figure 11: **Desert adventure camp surrounded by dragons.** The scene combines layered desert terrain, settlements, watchtowers, and dragons distributed around the camp. Global, regional, and local walk views are shown with the corresponding instance, depth, and normal renderings.

![](images/490b2aa681f9e4637ad3ae3475ead6532a9fb289ce8c68e5d46050daaac0b047.webp)

Figure 12: **Island with Japanese-style towns.** Multiple settlements are distributed across an island containing coastlines, vegetation, hills, and water. The figure presents the global and regional organization as well as local walk views and their instance, depth, and normal renderings.

![](images/e0b420d253198f4de75bbe5ed2879e7a52881267390004ccb11310dc4139b2c3.webp)

Figure 13: **Volcanic demon lair.** Lava flows, volcanic landforms, and demonic structures form a unified environment around the central lair. Global and regional views are complemented by local walk views and the corresponding instance, depth, and normal renderings.

![](images/4ff6d8a4cb0efb76818f8772da4932c38cf76227fc565b7536fec81fe9046f55.webp)

Figure 14: **Gemstone mining site.** The scene organizes excavation regions, exposed gemstone deposits, construction structures, and mining equipment within a terraced mine. Global, regional, and local walk views are shown with instance, depth, and normal renderings.

![](images/1d2ad173e590606891f8aca7f2256fed59c7f73de2a8ac6b99df1eb81cf88584.webp)

Figure 15: **Mountain valley with Hobbit-style villages.** Scattered settlements are embedded within a valley surrounded by steep hills, vegetation, and water. The figure shows the global composition, regional close-ups, local walk views, and their instance, depth, and normal renderings.

# 8 Contributors

Project Leaders: **Chunchao Guo**, **Yang Li**

Local Scene Generation: **Jinpeng Li**, **Yang Li**, **Zilong Huang**

Global Terrain Generation: **Zilong Huang**, **Yang Li**, **Jinpeng Li**

## References

[1] Amit J. Patel. Making maps with noise functions, 2015.

[2] ahujasid. . <https://github.com/ahujasid/blender-mcp>, 2025.

[3] Anthropic. . <https://www.anthropic.com/news/claude-opus-4-8>, 2026.

[4] Zixuan Bian, Ruohan Ren, Yue Yang, and Chris Callison-Burch. Holodeck 2.0: Vision-language-guided 3d world generation with editing. , 2025.

[5] Aleksey Bokhovkin, Quan Meng, Shubham Tulsiani, and Angela Dai. Scenefactor: Factored latent 3d diffusion for controllable 3d scene generation. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 628–639, 2025.

[6] Shengqu Cai, Eric Ryan Chan, Songyou Peng, Mohamad Shahbazi, Anton Obukhov, Luc Van Gool, and Gordon Wetzstein. Diffdreamer: Towards consistent unsupervised single-view scene extrapolation with conditional diffusion models. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 2139–2150, 2023.

[7] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, et al. Sam 3: Segment anything with concepts. , 2025.

[8] Ata Çelen, Guo Han, Konrad Schindler, Luc Van Gool, Iro Armeni, Anton Obukhov, and Xi Wang. I-design: Personalized llm interior designer. In *European Conference on Computer Vision*, pages 217–234. Springer, 2024.

[9] Lucy Chai, Richard Tucker, Zhengqi Li, Phillip Isola, and Noah Snavely. Persistent nature: A generative model of unbounded 3d worlds. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 20863–20874, 2023.

[10] Lirong Che, Shuo Wen, Shan Huang, Chuang Wang, Yuzhe Yang, Gregory Dudek, Xueqian Wang, and Jian Su. Mansion: Multi-floor language-to-3d scene generation for long-horizon tasks. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 37175–37185, 2026.

[11] Hanke Chen, Yuan Liu, and Minchen Li. Trellisworld: Training-free world generation from object generators. , 2025.

[12] Luxi Chen, Zihan Zhou, Min Zhao, Yikai Wang, Ge Zhang, Wenhao Huang, Hao Sun, Ji-Rong Wen, and Chongxuan Li. Flexworld: Progressively expanding 3d scenes for flexible-view exploration. , 38:172270–172299, 2026.

[13] Xingyu Chen, Fu-Jen Chu, Pierre Gleize, Kevin J Liang, Alexander Sax, Hao Tang, Weiyao Wang, Michelle Guo, Thibaut Hardin, Xiang Li, et al. Sam 3d: 3dfy anything in images. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 7220–7232, 2026.

[14] Jaeyoung Chung, Suyoung Lee, Hyeongjin Nam, Jaerin Lee, and Kyoung Mu Lee. Luciddreamer: Domain-free generation of 3d gaussian splatting scenes. , 2023.

[15] Jie Deng, Wenhao Chai, Junsheng Huang, Zhonghan Zhao, Qixuan Huang, Mingyan Gao, Jianshu Guo, Shengyu Hao, Wenhao Hu, Jenq-Neng Hwang, et al. Citycraft: A real crafter for 3d city generation. , 2024.

[16] Oliver Deussen, Pat Hanrahan, Bernd Lintermann, Radomı́r Měch, Matt Pharr, and Przemyslaw Prusinkiewicz. Realistic modeling and rendering of plant ecosystems. In *Proceedings of the 25th annual conference on Computer graphics and interactive techniques*, pages 275–286, 1998.

[17] Wenqi Dong, Bangbang Yang, Zesong Yang, Yuan Li, Tao Hu, Hujun Bao, Yuewen Ma, and Zhaopeng Cui. Hiscene: creating hierarchical 3d scenes with isometric view generation. In *Proceedings of the 33rd ACM International Conference on Multimedia*, pages 9783–9792, 2025.

[18] Yinglin Duan, Zhengxia Zou, Tongwei Gu, Wei Jia, Zhan Zhao, Luyi Xu, Xinzhu Liu, Yenan Lin, Hao Jiang, Kang Chen, et al. Latticeworld: A multimodal large language model-empowered framework for interactive complex world generation. , 2025.

[19] Paul Engstler, Aleksandar Shtedritski, Iro Laina, Christian Rupprecht, and Andrea Vedaldi. Syncity: Training-free generation of 3d worlds. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 27585–27595, 2025.

[20] Kaituo Feng, Manyuan Zhang, Shuang Chen, Yunlong Lin, Kaixuan Fan, Yilei Jiang, Hongyu Li, Dian Zheng, Chenyang Wang, and Xiangyu Yue. Gen-searcher: Reinforcing agentic search for image generation. , 2026.

[21] Awal Ahmed Fime, Saifuddin Mahmud, Arpita Das, Md Sunzidul Islam, and Jong-Hoon Kim. Automatic scene generation: State-of-the-art techniques, models, datasets, challenges, and future prospects. , 2025.

[22] Rafail Fridman, Amit Abecasis, Yoni Kasten, and Tali Dekel. Scenescape: Text-driven consistent scene generation. , 36:39897–39914, 2023.

[23] Yipeng Gao, Lei Shu, Genzhi Ye, Xi Xiong, Ameesh Makadia, Meiqi Guo, Laurent Itti, and Jindong Chen. 3dcodebench: Benchmarking agentic procedural 3d modeling via code. , 2026.

[24] Jean-David Génevaux, Éric Galin, Eric Guérin, Adrien Peytavie, and Bedrich Benes. Terrain generation using procedural models based on hydrology. , 32(4):1–13, 2013.

[25] Jun He, Junyan Ye, Zilong Huang, Dongzhi Jiang, Chenjue Zhang, Leqi Zhu, Renrui Zhang, Xiang Zhang, and Weijia Li. Mind-brush: Integrating agentic cognitive search and reasoning into image generation. , 2026.

[26] Mark Hendrikx, Sebastiaan Meijer, Joeri Van Der Velden, and Alexandru Iosup. Procedural content generation for games: A survey. , 9(1):1–22, 2013.

[27] Lukas Höllein, Ang Cao, Andrew Owens, Justin Johnson, and Matthias Nießner. Text2room: Extracting textured 3d meshes from 2d text-to-image models. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 7909–7920, 2023.

[28] Ziniu Hu, Ahmet Iscen, Aashi Jain, Thomas Kipf, Yisong Yue, David A Ross, Cordelia Schmid, and Alireza Fathi. Scenecraft: An llm agent for synthesizing 3d scenes as blender code. In *Forty-first International Conference on Machine Learning*, 2024.

[29] Qianjiang Hu and Wei Hu. Large scene generation with cube-absorb discrete diffusion. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 25186–25196, 2025.

[30] Zehuan Huang, Yuan-Chen Guo, Xingqiao An, Yunhan Yang, Yangguang Li, Zi-Xin Zou, Ding Liang, Xihui Liu, Yan-Pei Cao, and Lu Sheng. Midi: Multi-instance diffusion for single image to 3d scene generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 23646–23657, 2025.

[31] Zilong Huang, Jun He, Junyan Ye, Lihan Jiang, Weijia Li, Yiping Chen, and Ting Han. Scene4u: Hierarchical layered 3d scene reconstruction from single panoramic image for your immerse exploration. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 26723–26733, 2025.

[32] Zilong Huang, Jun He, Xiaobin Huang, Ziyi Xiong, Yang Luo, Junyan Ye, Weijia Li, Yiping Chen, and Ting Han. Majutsucity: Language-driven aesthetic-adaptive city generation with controllable 3d assets and layouts. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 31608–31618, 2026.

[33] Team Hunyuan3D, Shuhui Yang, Mingxin Yang, Yifei Feng, Xin Huang, Sheng Zhang, Zebin He, Di Luo, Haolin Liu, Yunfei Zhao, et al. Hunyuan3d 2.1: From images to high-fidelity 3d assets with production-ready pbr material. , 2025.

[34] Team HY-World, Chenjie Cao, Xuhui Zuo, Zhenwei Wang, Yisu Zhang, Junta Wu, Zhenyang Liu, Yuning Gong, Yang Liu, Bo Yuan, et al. Hy-world 2.0: A multi-modal world model for reconstructing, generating, and simulating 3d worlds. , 2026.

[35] Abhishek Joshi. Procedural generation of articulated simulation-ready assets. Master’s thesis, Princeton University, 2026.

[36] Amogh Joshi, Julian Ost, and Felix Heide. Worldflow3d: Flowing through 3d distributions for unbounded world generation. , 2026.

[37] Xiaoliang Ju, Zhaoyang Huang, Yijin Li, Guofeng Zhang, Yu Qiao, and Hongsheng Li. Diffindscene: Diffusion-based high-quality 3d indoor scene generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 4526–4535, 2024.

[38] Haoqiang Kang, Xiaokang Ye, Yuhan Liu, Siddhant Hitesh Mantri, Lingjun Mao, James Fleming, Drishti Regmi, and Lianhui Qin. Simworld studio: Automatic environment generation with evolving coding agent for embodied agent learning. , 2026.

[39] Zeqiang Lai, Yunfei Zhao, Haolin Liu, Zibo Zhao, Qingxiang Lin, Huiwen Shi, Xianghui Yang, Mingxin Yang, Shuhui Yang, Yifei Feng, et al. Hunyuan3d 2.5: Towards high-fidelity 3d assets generation with ultimate details. , 2025.

[40] Jumin Lee, Sebin Lee, Changho Jo, Woobin Im, Juhyeong Seon, and Sung-Eui Yoon. Semcity: Semantic scene generation with triplane diffusion. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 28337–28347, 2024.

[41] Han-Hung Lee, Qinghong Han, and Angel X Chang. Nuiscene: Exploring efficient generation of unbounded outdoor scenes. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 26509–26518, 2025.

[42] Han-Hung Lee, Cheng-Yu Yang, Yu-Lun Liu, and Angel X Chang. Nuiworld: Exploring a scalable framework for end-to-end controllable world generation. , 2026.

[43] Zhengqi Li, Qianqian Wang, Noah Snavely, and Angjoo Kanazawa. Infinitenature-zero: Learning perpetual view generation of natural scenes from single images. In *European conference on computer vision*, pages 515–534. Springer, 2022.

[44] Wenrui Li, Fucheng Cai, Yapeng Mi, Zhe Yang, Wangmeng Zuo, Xingtao Wang, and Xiaopeng Fan. Scenedreamer360: Text-driven 3d-consistent scene generation with panoramic gaussian splatting. , 2024.

[45] Sikuang Li, Chen Yang, Jiemin Fang, Taoran Yi, Jia Lu, Jiazhong Cen, Lingxi Xie, Wei Shen, and Qi Tian. Worldgrow: Generating infinite 3d world. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 40, pages 6433–6441, 2026.

[46] Hanwen Liang, Junli Cao, Vidit Goel, Guocheng Qian, Sergei Korolev, Demetri Terzopoulos, Konstantinos N Plataniotis, Sergey Tulyakov, and Jian Ren. Wonderland: Navigating 3d scenes from a single image. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 798–810, 2025.

[47] Li Liang, Bo Miao, Xinyu Wang, Naveed Akhtar, Jordan Vice, and Ajmal Mian. Cymbadiff: Structured spatial diffusion for sketch-based 3d semantic urban scene generation. , 38:81114–81138, 2026.

[48] Chieh Hubert Lin, Hsin-Ying Lee, Willi Menapace, Menglei Chai, Aliaksandr Siarohin, Ming-Hsuan Yang, and Sergey Tulyakov. Infinicity: Infinite-scale city synthesis. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 22808–22818, 2023.

[49] Lu Ling, Chen-Hsuan Lin, Tsung-Yi Lin, Yifan Ding, Yu Zeng, Yichen Sheng, Yunhao Ge, Ming-Yu Liu, Aniket Bera, and Zhaoshuo Li. Scenethesis: A language and vision agentic framework for 3d scene generation. , 2025.

[50] Andrew Liu, Richard Tucker, Varun Jampani, Ameesh Makadia, Noah Snavely, and Angjoo Kanazawa. Infinite nature: Perpetual view generation of natural scenes from a single image. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 14458–14467, 2021.

[51] Xinhang Liu, Yu-Wing Tai, and Chi-Keung Tang. Agentic 3d scene generation with spatially contextualized vlms. , 2025.

[52] Yifan Liu, Zhiyuan Min, Zhenwei Wang, Junta Wu, Tengfei Wang, Yixuan Yuan, Yawei Luo, and Chunchao Guo. Worldmirror: Universal 3d world reconstruction with any-prior prompting. , 2025.

[53] Zhihao Liu, Fang Liu, Weihao Xuan, and Naoto Yokoya. Landcraft: Designing the structured 3d landscapes via text guidance. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 40, pages 7467–7475, 2026.

[54] Chunjiang Liu, Xiaoyuan Wang, Haoyu Chen, Yizhou Zhao, Ming-Hsuan Yang, and László A Jeni. Simworlds: A multi-agent system for dynamic 3d scene creation. , 2026.

[55] Sining Lu, Guan Chen, Nam Anh Dinh, Itai Lang, Ari Holtzman, and Rana Hanocka. Ll3m: Large language 3d modelers. , 2025.

[56] Keyang Lu, Sifan Zhou, Hongbin Xu, Gang Xu, Zhifei Yang, Yikai Wang, Zhen Xiao, Jieyi Long, and Ming Li. Yo’city: Personalized and boundless 3d realistic city scene generation via self-critic expansion. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 3219–3230, 2026.

[57] Yikun Ma, Dandan Zhan, and Zhi Jin. Fastscene: Text-driven fast 3d indoor scene generation via panoramic gaussian splatting. , 2024.

[58] Quan Meng, Lei Li, Matthias Nießner, and Angela Dai. Lt3sd: Latent trees for 3d scene diffusion. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 650–660, 2025.

[59] Pascal Müller, Peter Wonka, Simon Haegler, Andreas Ulmer, and Luc Van Gool. Procedural modeling of buildings. In *ACM SIGGRAPH 2006 Papers*, pages 614–623. 2006.

[60] F Kenton Musgrave, Craig E Kolb, and Robert S Mace. The synthesis and rendering of eroded fractal terrains. , 23(3):41–50, 1989.

[61] Chaojun Ni, Xiaofeng Wang, Zheng Zhu, Weijie Wang, Haoyun Li, Guosheng Zhao, Jie Li, Wenkang Qin, Guan Huang, and Wenjun Mei. Wonderturbo: Generating interactive 3d world in 0.72 seconds. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 27423–27434, 2025.

[62] OpenAI. . <https://developers.openai.com/api/docs/models/gpt-5.6-sol>, 2026.

[63] OpenAI. . <https://developers.openai.com/api/docs/models/gpt-image-2>, 2026.

[64] Yoav IH Parish and Pascal Müller. Procedural modeling of cities. In *Proceedings of the 28th annual conference on Computer graphics and interactive techniques*, pages 301–308, 2001.

[65] Nicholas Pfaff, Thomas Cohn, Sergey Zakharov, Rick Cory, and Russ Tedrake. Scenesmith: Agentic generation of simulation-ready indoor scenes. , 2026.

[66] Hou In Derek Pun, Hou In Ivan Tam, Austin T Wang, Xiaoliang Huo, Angel X Chang, and Manolis Savva. Hsm: Hierarchical scene motifs for multi-scale indoor scene generation. In *2026 International Conference on 3D Vision (3DV)*, pages 1356–1367. IEEE, 2026.

[67] Alexander Raistrick, Lahav Lipson, Zeyu Ma, Lingjie Mei, Mingzhe Wang, Yiming Zuo, Karhan Kayan, Hongyu Wen, Beining Han, Yihan Wang, et al. Infinite photorealistic worlds using procedural generation. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 12630–12641, 2023.

[68] Alexander Raistrick, Lingjie Mei, Karhan Kayan, David Yan, Yiming Zuo, Beining Han, Hongyu Wen, Meenal Parakh, Stamatis Alexandropoulos, Lahav Lipson, et al. Infinigen indoors: Photorealistic indoor scenes using procedural generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 21783–21794, 2024.

[69] Xuanchi Ren, Jiahui Huang, Xiaohui Zeng, Ken Museth, Sanja Fidler, and Francis Williams. Xcube: Large-scale 3d generative modeling using sparse voxel hierarchies. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 4209–4219, 2024.

[70] Barbara Roessle, Norman Müller, Lorenzo Porzi, Samuel Rota Bulò, Peter Kontschieder, Angela Dai, and Matthias Nießner. L3dg: Latent 3d gaussian diffusion. In *SIGGRAPH Asia 2024 Conference Papers*, pages 1–11, 2024.

[71] Tobias Sautter, Jan-Niklas Dihlmann, and Hendrik P A Lensch. 3d-re-gen: 3d reconstruction of indoor scenes with a generative framework. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 528–537, 2026.

[72] Manuel-Andreas Schneider, Lukas Höllein, and Matthias Nießner. Worldexplorer: Towards generating fully navigable 3d scenes. In *Proceedings of the SIGGRAPH Asia 2025 Conference Papers*, pages 1–11, 2025.

[73] Yukai Shi, Weiyu Li, Zihao Wang, Hongyang Li, Xingyu Chen, Ping Tan, and Lei Zhang. Scenemaker: Open-set 3d scene generation with decoupled de-occlusion and pose estimation model. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 27146–27156, 2026.

[74] Jaidev Shriram, Alex Trevithick, Lingjie Liu, and Ravi Ramamoorthi. Realmdreamer: Text-driven 3d scene generation with inpainting and depth diffusion. , 2024.

[75] Ruben M Smelik, Tim Tutenel, Rafael Bidarra, and Bedrich Benes. A survey on procedural modelling for virtual worlds. In *Computer graphics forum*, volume 33, pages 31–50. Wiley Online Library, 2014.

[76] Chunyi Sun, Junlin Han, Weijian Deng, Xinlong Wang, Zishan Qin, and Stephen Gould. 3d-gpt: Procedural 3d modeling with large language models. In *2025 International Conference on 3D Vision (3DV)*, pages 1253–1263. IEEE, 2025.

[77] Xiang Tang, Ruotong Li, and Xiaopeng Fan. Recent advances in 3d object and scene generation: A survey. , 2025.

[78] HunyuanWorld Team, Zhenwei Wang, Yuhao Liu, Junta Wu, Zixiao Gu, Haoyuan Wang, Xuhui Zuo, Tianyu Huang, Wenhuan Li, Sheng Zhang, et al. Hunyuanworld 1.0: Generating immersive, explorable, and interactive 3d worlds from words or pixels. , 2025.

[79] Nicolas von Lützow, Barbara Rössle, Katharina Schmid, and Matthias Nießner. Gaussiangpt: Towards autoregressive 3d gaussian scene generation. , 2026.

[80] Guangcong Wang, Peng Wang, Zhaoxi Chen, Wenping Wang, Chen Change Loy, and Ziwei Liu. Perf: Panoramic neural radiance field from a single panorama. , 46(10):6905–6918, 2024.

[81] Puyi Wang, Yuhao Wang, Linjie Li, Zhengyuan Yang, Kevin Qinghong Lin, Yangguang Li, and Yu Cheng. Scenecode: Executable world programs for editable indoor scenes with articulated objects. , 2026.

[82] Ling Wang, Hao-Xiang Guo, Xinzhou Wang, Fuchun Sun, Kai Sun, Pengkun Liu, Hang Xiao, Zhong Wang, Guangyuan Fu, Eric Li, et al. Scenetransporter: Optimal transport-guided compositional latent diffusion for single-image structured 3d scene generation. , 2026.

[83] Dilin Wang, Hyunyoung Jung, Tom Monnier, Kihyuk Sohn, Chuhang Zou, Xiaoyu Xiang, Yu-Ying Yeh, Di Liu, Zixuan Huang, Thu Nguyen-Phuoc, et al. Worldgen: From text to traversable and interactive 3d worlds. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 27124–27135, 2026.

[84] Jason Weber and Joseph Penn. Creation and rendering of realistic trees. In *Proceedings of the 22nd annual conference on Computer graphics and interactive techniques*, pages 119–128, 1995.

[85] Beichen Wen, Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. 3d scene generation: A survey. , 2025.

[86] Peter Wonka, Michael Wimmer, François Sillion, and William Ribarsky. Instant architecture. , 22(3):669–677, 2003.

[87] World Labs. Marble. <https://marble.worldlabs.ai/>, 2026. Accessed: 2026-07-17.

[88] Zhennan Wu, Yang Li, Han Yan, Taizhang Shang, Weixuan Sun, Senbo Wang, Ruikai Cui, Weizhe Liu, Hiroyuki Sato, Hongdong Li, et al. Blockfusion: Expandable 3d scene generation using latent tri-plane extrapolation. , 43(4):1–17, 2024.

[89] Chong Xia, Shengjun Zhang, Fangfu Liu, Chang Liu, Khodchaphun Hirunyaratsameewong, and Yueqi Duan. Scenepainter: Semantically consistent perpetual 3d scene generation with concept relation alignment. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 28808–28817, 2025.

[90] Hongchi Xia, Xuan Li, Zhaoshuo Li, Qianli Ma, Jiashu Xu, Ming-Yu Liu, Yin Cui, Tsung-Yi Lin, Wei-Chiu Ma, Shenlong Wang, et al. Sage: Scalable agentic 3d scene generation for embodied ai. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 22358–22368, 2026.

[91] Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. Citydreamer: Compositional generative model of unbounded 3d cities. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 9666–9675, 2024.

[92] Haozhe Xie, Zhaoxi Chen, Fangzhou Hong, and Ziwei Liu. Generative gaussian splatting for unbounded 3d city generation. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 6111–6120, 2025.

[93] Yongzhi Xu, Yonhon Ng, Yifu Wang, Inkyu Sa, Yunfei Duan, Zhenhong Sun, Yang Li, Pan Ji, and Hongdong Li. Sketch2scene: Automatic generation of interactive 3d game scenes from user’s casual sketches. , 2024.

[94] Han Yan, Yang Li, Zhennan Wu, Shenzhou Chen, Weixuan Sun, Taizhang Shang, Weizhe Liu, Tian Chen, Xiaqiang Dai, Chao Ma, et al. Frankenstein: Generating semantic-compositional 3d scenes in one tri-plane. In *SIGGRAPH Asia 2024 Conference Papers*, pages 1–11, 2024.

[95] Yue Yang, Fan-Yun Sun, Luca Weihs, Eli VanderBilt, Alvaro Herrasti, Winson Han, Jiajun Wu, Nick Haber, Ranjay Krishna, Lingjie Liu, et al. Holodeck: Language guided generation of 3d embodied ai environments. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 16227–16237, 2024.

[96] Shuai Yang, Jing Tan, Mengchen Zhang, Tong Wu, Gordon Wetzstein, Ziwei Liu, and Dahua Lin. Layerpano3d: Layered 3d panorama for hyper-immersive scene generation. In *Proceedings of the special interest group on computer graphics and interactive techniques conference conference papers*, pages 1–10, 2025.

[97] Yixuan Yang, Zhen Luo, Tongsheng Ding, Junru Lu, Mingqi Gao, Jinyu Yang, Victor Sanchez, and Feng Zheng. Optiscene: Llm-driven indoor scene layout generation via scaled human-aligned data synthesis and multi-stage preference optimization. , 38:42499–42529, 2026.

[98] Yikang Yang, Zhanpeng Hu, Youtian Lin, Mengqi Zhou, Jingxi Xu, Feihu Zhang, Jiaheng Liu, and Yao Yao. P3d-bench: Benchmarking mllms for parametric 3d generation and structural reasoning. , 2026.

[99] Yandan Yang, Baoxiong Jia, Shujie Zhang, and Siyuan Huang. Sceneweaver: All-in-one 3d scene synthesis with an extensible and self-reflective agent. , 38:140319–140351, 2026.

[100] Kaixin Yao, Longwen Zhang, Xinhao Yan, Yan Zeng, Qixuan Zhang, Lan Xu, Wei Yang, Jiayuan Gu, and Jingyi Yu. Cast: Component-aligned 3d scene reconstruction from an rgb image. , 44(4):1–19, 2025.

[101] Junyan Ye, Jun He, Zilong Huang, Dongzhi Jiang, Xuan Yang, Rui Chen, and Weijia Li. Genclaw: Code-driven agentic image generation. , 2026.

[102] Shaofeng Yin, Jiaxin Ge, Zora Zhiruo Wang, Chenyang Wang, Xiuyu Li, Michael J Black, Trevor Darrell, Angjoo Kanazawa, and Haiwen Feng. Vision-as-inverse-graphics agent via interleaved multimodal reasoning. , 2026.

[103] Seungwoo Yoon, Jinmo Kim, and Jaesik Park. Extend3d: Town-scale 3d generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 5892–5901, 2026.

[104] Hong-Xing Yu, Haoyi Duan, Junhwa Hur, Kyle Sargent, Michael Rubinstein, William T Freeman, Forrester Cole, Deqing Sun, Noah Snavely, Jiajun Wu, et al. Wonderjourney: Going from anywhere to everywhere. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 6658–6667, 2024.

[105] Hong-Xing Yu, Haoyi Duan, Charles Herrmann, William T Freeman, and Jiajun Wu. Wonderworld: Interactive 3d scene generation from a single image. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 5916–5926, 2025.

[106] Shougao Zhang, Mengqi Zhou, Yuxi Wang, Chuanchen Luo, Rongyu Wang, Yiwei Li, Zhaoxiang Zhang, and Junran Peng. Cityx: Controllable procedural content generation for unbounded 3d cities. , 2024.

[107] Shengjun Zhang, Jinzhao Li, Xin Fei, Hao Liu, and Yueqi Duan. Scene splatter: Momentum 3d scene generation from single image with video diffusion model. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 6089–6098, 2025.

[108] Shijie Zhou, Zhiwen Fan, Dejia Xu, Haoran Chang, Pradyumna Chari, Tejas Bharadwaj, Suya You, Zhangyang Wang, and Achuta Kadambi. Dreamscene360: Unconstrained text-to-3d scene generation with panoramic gaussian splatting. In *European Conference on Computer Vision*, pages 324–342. Springer, 2024.

[109] Haiyang Zhou, Xinhua Cheng, Wangbo Yu, Yonghong Tian, and Li Yuan. Holodreamer: Holistic 3d panoramic world generation from text descriptions. , 2024.

[110] Mengqi Zhou, Yuxi Wang, Jun Hou, Shougao Zhang, Yiwei Li, Chuanchen Luo, Junran Peng, and Zhaoxiang Zhang. Scenex: Procedural controllable large-scale scene generation. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 39, pages 10806–10814, 2025.

[111] Matt Zhou, Ruining Li, Xiaoyang Lyu, Zhaomou Song, Zhening Huang, Chuanxia Zheng, Christian Rupprecht, Andrea Vedaldi, and Shangzhe Wu. Articraft: An agentic system for scalable articulated 3d asset generation. , 2026.
