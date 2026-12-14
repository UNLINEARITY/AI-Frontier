---
id: mistral:crashtral
title: Crashtral: A Foundation Model for Full-Vehicle Crash Simulation
source_url: https://arxiv.org/abs/2612.04257v1
source_sha256: 2191d935bbdf6623b5bdadc818745686adb6cb9b4e12bbb3b1c37877855f13e8
arxiv_id: 2612.04257
arxiv_version: v1
arxiv_eprint_sha256: ce4460158ffaf9af84e25dd21ee76a17e2b5cb5a5c5553f37f3ebf794f32d923
arxiv_main_tex: main.tex
---
# Crashtral: A Foundation Model for Full-Vehicle Crash Simulation

**Abstract**

Explicit finite-element analysis is the main tool for assessing crash safety in vehicle development. Simulations reduce the need for physical crash tests, but they remain expensive. A single full-vehicle run takes hours or days on hundreds to thousands of CPU cores, and tens of thousands of virtual crash tests are needed before a new vehicle reaches production. AI models that approximate the solver output in seconds rather than hours would enable engineers to accelerate this development cycle by orders of magnitude.

We introduce *Crashtral*, the first foundation model for frontal full-vehicle crash simulation. It generalizes across vehicles and across their variations in shape, materials, and part thicknesses. As with large language models, this generalization is unlocked by data and scale. We train on the largest crash dataset to date, with 55k simulations (40k for pretraining), and find that generalization emerges as the model grows: with enough capacity, a single Crashtral model outperforms per-vehicle specialists at equal compute. Crashtral is based on the *Armadillo* architecture, a novel multi-scale transformer using geodesic patches, which advances the accuracy–compute Pareto frontier beyond previous state-of-the-art architectures.

In industrial settings, AI models are limited by data. Each new vehicle or mesh resolution requires new simulations to train on. On meshes ten times finer than in pretraining, close to industrial fidelity, fine-tuning Crashtral reaches 3% relative error with $18\times$ fewer simulations than training from scratch.

The more vehicle designs Crashtral is pretrained on, the more data-efficient fine-tuning becomes, opening a scalable path toward crash simulation models for industrial use.

![image](images/98bf1c06ce36dcde8b5f6a5a8a78ee1d6c1660b88cf17d0af316301a6ca40a16.webp) ![](images/1dea37aa07527352f089a8a1d5d1d7d9474abe49b1279f5c729ad505af6eec14.webp)

# 1 Introduction

Crashworthiness — defined as a vehicle’s ability to protect its occupants in a crash — underpins regulatory certification and every structural design decision when making a car. The most reliable way to assess it is physically crashing the vehicle, but physical tests are expensive and slow; each test requires the building and subsequent destruction of a prototype vehicle. Certification and consumer ratings require many tests per vehicle, across load cases, impact speeds, and occupant sizes, and any design change may require new tests. Automotive original equipment manufacturers (OEMs) have therefore replaced a large share of physical tests with simulation, reporting significant savings in cost and speed \[49, 76\]. Engineers can explore a much broader design space virtually and reserve physical tests for validating the final design.

As a result, crash simulation has become one of the most demanding and repetitive workloads in an OEM’s computer-aided engineering (CAE) pipeline. Each high-fidelity full-vehicle simulation takes hours to days on hundreds to thousands of CPU cores on a high-performance computing (HPC) cluster. While design spaces grow and development timelines shorten, thousands of simulations are needed until a vehicle reaches production. More compute resources do not remove this bottleneck. Explicit solvers need a very large number of small time steps, bounded by the Courant–Friedrichs–Lewy condition \[19, 20\]. While each of these steps parallelizes well \[50\], global operations such as contact search and rigid-body constraints limit how far this approach scales computationally \[82, 18\]. Porting crash solvers to GPUs is one way to combat these scaling issues, but remains an open research problem \[69, 47\]. This has motivated growing interest in complementing the solver with fast AI models trained on Finite Element Analysis (FEA) simulation data \[58\].

A vehicle crash *foundation model* that evaluates designs in seconds rather than hours could completely redefine automotive development cycles. For example, every time a supplier updates a component’s CAD file, a chassis engineer alters a bracket thickness, or a battery team grows the cell pack, thousands of crash variants could be evaluated overnight, surfacing issues the day a part changes. This could even be run as an agentic workflow, designed around this model to explore the design space; an agent could propose changes, check the corresponding crash response, and refine them in a loop, all before engineers review the most promising candidates. To do this reliably, a model has to generalize across many vehicle geometries, impact conditions and other parameters of a crash test.

Building a model that generalizes in this way is no easy feat. A crash foundation model would have to operate over a vast input space spanning vehicle geometries; mesh resolution, quality, and topology; material cards; sheet thicknesses; load cases; boundary conditions; contact definitions; and connectors — such as spot welds, adhesives, and rivets — along with their failure behavior. Beneath this combinatorial complexity lies strongly nonlinear, multi-scale physics. While a vehicle moves at meter-scale, crash outcomes are governed by millimeter-scale events: every buckle, weld failure, or contact change can perturb the entire solution. Resolving these events alongside large deformations, plasticity, fracture, and non-smooth contact makes crash simulation computationally expensive. Additionally, crash dynamics are chaotic: small errors can compound over time, posing a fundamental challenge in accuracy for both learned models and numerical solvers alike.

Across vehicles, model generalization is an open research question: intra-vehicle variations have been studied before \[54, 22\], but, to our knowledge, cross-vehicle transfer has not. It is not obvious that a single model trained on several vehicles can beat vehicle-specific models: it has to spread its capacity across different geometries, while each specialist spends all of its capacity on one. The model must also scale to industry-grade meshes of \>20M nodes, more than an order of magnitude beyond the largest published meshes of $\sim$1M nodes \[22\]. The dataset to train this model would have to be large enough to cover these design variations, both within each vehicle and across many vehicles; existing public datasets fall short of this \[54, 22\].

These issues can explain why the problem remains largely untouched, even in the era of LLMs. Moreover, there are many effects this class of model would have to capture: within a vehicle, the main levers for trading off mass, cost, and crash performance are material properties, sheet thicknesses, and connector properties. Their effects interact, so a model must capture how they combine: a higher-strength steel, for instance, allows a thinner sheet for the same crush force, which saves mass but can change how the part folds. Once again, a dataset for training a foundation model would have to contain enough variety to showcase many instances of this deeply complex behavior. Combine this with the fact that generating simulation data at scale is computationally prohibitive, and it is no surprise that a sufficiently comprehensive dataset does not yet exist for this purpose.

Foundation models have already transformed general-purpose AI \[10, 33, 43\], computer vision \[48, 66\], protein structure prediction \[44, 9\], materials design \[56, 81, 80\], and weather and climate forecasting \[52, 53, 21\]. Whether physics models can follow the same path, with a single pretrained model generalizing across geometries, materials, and simulation fidelities, has remained an open question \[14\]. For Partial Differential Equations (PDEs) \[37, 55\] have shown first promising results in academic settings, but have not scaled to industry-level simulations.

We introduce *Crashtral*, the first crash simulation model to provide evidence that they can. Crashtral is pretrained on 40k full-vehicle simulations of eight base vehicles and their variations in materials, sheet thicknesses, and connectors, drawn from a dataset of 55k simulations. We measure its practical value with the *data-efficiency multiplier*: the factor by which fine-tuning Crashtral reduces the number of simulations needed to reach a given accuracy, compared with training from scratch.

- **Transfer across vehicles.** Crashtral is the first model to show transfer across vehicle geometries: a single model trained on eight base vehicles outperforms specialists trained separately on each one. This transfer only emerges once the model is large enough, a first sign of foundation-model behavior in crash simulation.

- **Cross-vehicle generalization carries over to fine-tuning.** Fine-tuning Crashtral needs about $18\times$ fewer simulations than training from scratch on a mesh ten times finer than in pretraining, and $6.8\times$ to $27\times$ fewer on unseen vehicles. Since data generation is the main cost of adaptation, these are large savings, and they grow as more vehicles are added to the pretraining corpus.

- **Compute efficiency and scalability.** Crashtral’s Armadillo architecture pushes the Pareto frontier of accuracy versus compute beyond existing methods, so training stays affordable as the corpus grows. Its memory grows linearly with mesh size, so industry-scale meshes of tens of millions of nodes fit on a single GPU node.

#### Positioning.

Crashtral is an open-weight model, developed by working backwards from the needs of industry partners spanning OEMs and engineering service providers, with the goal of shortening simulation times in vehicle development. This first release has a deliberately narrow scope and is not yet a production tool: it covers only full-frontal rigid-barrier impacts, simulated with an open-source solver on meshes coarser than industry standards. What it establishes is how to get there. Crash behavior transfers across vehicles in pretraining, and this transfer carries over to fine-tuning, both on new vehicles and on finer meshes. Adapting to meshes ten times finer than in pretraining (12M nodes, against \>20M in production) requires only a few of the expensive high-resolution simulations. Closing the remaining gap means scaling this recipe along five axes: more base geometries, more load cases, more variation within each vehicle, the commercial solvers used in industry, and production-fidelity meshes, which are usually proprietary. Crashtral thus shows that a crash foundation model is within reach, and charts a concrete path to making it industry-ready.

# 2 The Physics of Crashworthiness

In this section, we will provide a quick overview of some fundamental concepts related to vehicle crash properties, crashworthiness, and the numerical simulations commonly used to assess them.

**Vehicle crashworthiness.** Crashworthiness refers to “the ability of a structure \[…\] to protect the occupants in survivable crashes” \[24\]. Vehicle crashworthiness is certified and rated through crash tests, conducted according to the procedures of regulations \[75, 74, 32\] and the protocols of rating agencies worldwide, such as Euro NCAP \[27, 29\] and US NCAP \[60\]. Since the development in the 1980s of explicit FEA codes and of structural (shell) elements adapted to sheet-metal structures \[17, 61\], the automotive industry has been able to assess the crash performance of hundreds of design alternatives per design cycle while limiting costly prototyping and physical crash tests \[24\] by relying on vehicle crash simulations based on FEA tools.

**Momentum balance.** FEA structural simulations \[16\] aim to provide an approximate solution $\boldsymbol{u}$ over the structure to the momentum balance equation $$\begin{equation}
  \rho\ddot{\boldsymbol{u}}=\boldsymbol{\nabla}\cdot\boldsymbol{\sigma}\,+\,\boldsymbol{b}
\end{equation}$$ with $\boldsymbol{u}$ the displacement field, $\rho$ the material density, $\boldsymbol{\sigma}$ the stress tensor representing the material’s resistance to being deformed, and $\boldsymbol{b}$ a vector of volumetric body forces (e.g., $\boldsymbol{b}=\rho\boldsymbol{g}$ with $\boldsymbol{g}$ the gravity). It must be solved under boundary conditions (e.g., walls) and initial conditions (e.g., the vehicle’s initial velocity), while preventing different parts of the structure from interpenetrating.

**Finite Elements.** To this end, the geometry is discretized into a mesh consisting of (1D, 2D and 3D) elements connecting nodes. The nodes carry the degrees of freedom of the mesh, while elements translate these degrees of freedom into a continuous displacement field. Each element carries a material definition prescribing how the stress $\boldsymbol{\sigma}$ depends on other parameters. Industrial vehicle crash simulations can contain thousands of parts, with hundreds of material definitions, discretized into tens of millions of elements \[50\] corresponding to up to about a hundred million degrees of freedom.

**Nonlinearities.** This discretization of the geometry turns the momentum balance equation into a large system of ordinary differential equations in time for the nodal degrees of freedom $\boldsymbol{U}$ \[16\]: $$\begin{equation}
  \boldsymbol{M}\cdot\ddot{\boldsymbol{U}}=\boldsymbol{R}-\boldsymbol{F}
\end{equation}$$ with $\boldsymbol{M}$ the mass matrix, $\boldsymbol{R}$ the external forces and $\boldsymbol{F}$ the internal forces. In vehicle crash simulations, three factors make $\boldsymbol{F}$ highly nonlinear:

- Geometric nonlinearities due to large rotations (e.g., buckling, folding).

- Material nonlinearities, including the plastic behavior of sheet metals through which energy will be absorbed, as well as potential fracture of components.

- Contact both external (ground, wall) and internal to the structure, which leads to sudden high coupling between previously unconnected degrees of freedom.

**Numerical cost.** These nonlinearities as well as the difficulty of identifying new contacts have both limited the use of implicit solvers \[24\] and complicated the development of GPU acceleration for vehicle crash simulations \[69, 47\]. Instead, the industry currently relies on explicit time-integration solvers, which (approximating $\boldsymbol{M}$ as diagonal) do not require any large matrix inversion and allow each simulation to be parallelized over hundreds of CPU cores \[50\]. Explicit methods are conditionally stable \[16\], with a Courant–Friedrichs–Lewy (CFL) condition requiring a time step below a critical value which scales linearly with the size of the smallest element. Consequently, vehicle crash simulations routinely require hundreds of thousands of time-iterations \[24\]. Despite the use of numerous tools to accelerate vehicle crash simulations, such as element-wise mass scaling \[62, 77\] and reduced integration elements \[78, 24\], they remain a bottleneck in modern car design cycles \[58, 30\].

**Bridging length scales.** One of the difficulties of vehicle crash simulations lies in bridging length scales. While a vehicle is several meters long, its response can be governed by features at the millimeter scale or below, e.g., due to localization in plastic hinges, necking and fracture, or steep property gradients in the heat-affected zones of spot welds \[64, 15, 84\]. The CFL condition ties the explicit time step to the smallest element \[16\], making mesh refinement to these scales prohibitively expensive. The 3–5 mm element size typical of industrial models is therefore a trade-off between accuracy and computational cost \[84, 13\]. To mitigate this limitation, the industry has invested in mesh-size-specific material model calibrations \[25, 12\], which tie results to the element size \[15, 84\], and in equivalent connector models \[68, 13\] – both of which remain subjects of active research. Calibrated and validated against physical tests, modern industrial models achieve such high levels of fidelity that simulation results have become an integral part of certain vehicle ratings \[26, 41\].

**Quantities of interest in physical crash tests.** In physical crash tests, instrumented dummies are used to measure quantities such as chest deflection and femur load, and to derive injury criteria such as the head injury criterion (HIC) \[28, 29\]. Ratings are typically complemented by intrusion metrics, where the final geometry of the passenger cabin is measured against the original one \[29\], as well as proxy quantities calculated from the vehicle’s deceleration-time history (crash pulse, CP) \[30\]. For instance, the Occupant Load Criterion (OLC) \[28\] is derived from a vehicle’s CP as the constant deceleration experienced by a virtual occupant after 65 mm of free flight and over a further 235 mm of restraint; in the Euro NCAP MPDB test, the trolley’s OLC is computed to assess compatibility with the crash partner \[27, 29\].

**Relevance in vehicle crash simulations.** Many vehicle crash simulations do not include dummies, but can be used to estimate intrusion and crash pulse metrics \[24, 30\], as well as battery case deformation \[83\], using the predicted displacement history. Other quantities of interest for engineers include material damage and permanent deformation metrics, such as the equivalent plastic strain map \[36, 30\] which can reveal critical areas and guide design iterations. These analyses can be complemented by stress-based metrics, e.g., cross-section force resultants in critical parts, which reveal load paths through the structure \[79, 65\].

# 3 Problem Setup and the Armadillo Architecture

## 3.1 Problem Setup

A vehicle crash simulation starts from a finite-element (FE) model of the vehicle at rest, organized as a hierarchy, as shown in Figure 1. The full *vehicle* is an assembly of *parts*, each of which is composed of multiple *elements* that share the same material and properties, such as the sheet thickness. The elements, in turn, connect *nodes* into shells (e.g., triangles, quads) and solids (mostly hexahedra). Parts are held together by *connectors*, such as spot welds, bolts, joints and adhesives. See Figure 20 for an overview. Connectors carry load between parts and their properties determine part separation.

![](images/b1ab8916b095bfa8b4a8a816b0c00b4f223c0521e46de5e1ff7d0462df98001e.webp)

Figure 1: The FE model of a vehicle as a hierarchy: vehicle, parts, elements and nodes, each with its own quantities, from crash metrics such as the occupant load criterion (OLC) to rigid-body motion, stress and plastic strain, and node displacement.

#### Model inputs.

Given a vehicle and a load case, here a full frontal impact into a rigid barrier, the task is to predict the crashed state at any time $\tau$ after the impact. Each row of $\mathbf{C}$ lists the corner nodes of one shell (triangle or quadrilateral) or solid (tetrahedron or hexahedron) element, padded with $0$ to the eight corners of a hexahedron.

#### Time-conditioned prediction.

For a query time $\tau$, the model predicts the node displacements $\mathbf{U}(\tau)\in\mathbb{R}^{N\times 3}$ and, for the $E_\mathrm{s}$ deformable shell elements, the von Mises stress and the maximum through-thickness effective plastic strain, $\mathbf{S}(\tau)\in\mathbb{R}^{E_\mathrm{s}\times 2}$.

Together, these outputs cover what crash engineers would inspect in practice: the displacements show how the structure deforms, deceleration curves and intrusion into the passenger compartment; the stresses and plastic strains show where the structure carries load and yields. Moreover, because displacements, stresses and plastic strains are coupled through the same kinematics and material laws, supervising them jointly encourages the model to learn mutually consistent, physically grounded representations.

## 3.2 Armadillo: Multi-scale transformer with geodesic patches

Crashtral is built on Armadillo, a transformer architecture  \[6\] whose inductive biases follow the FE hierarchy of nodes, elements, parts and the vehicle, adapted for the multi-scale nature of the prediction problem, as illustrated in Figure 2. Armadillo first embeds the elements and groups them into patches, one token per patch. Then, it mixes information globally between patches, connectors and across parts, followed by decoding the motion at multiple scales.

![](images/d6aec62a3cd0364914ad94195654c5a03d46bac599b2bae7db75d29a63b8220d.webp)

Figure 2: Armadillo architecture overview. Mesh elements are embedded and grouped into geodesic patches, one token per patch as illustrated in Figure 3; connectors are separate tokens that exchange information with the patches through cross-attention. Patch attention mixes information across the vehicle, and part attention models interactions between parts. The output is built from coarse to fine: rigid motion per part, a rigid and a bending correction per patch, and element and node read-outs. All blocks are conditioned on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mn>0</mn></msub><annotation encoding="application/x-tex">v_0</annotation></semantics></math> and the barrier distance, so one forward pass predicts the state at any <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>τ</mi><annotation encoding="application/x-tex">\tau</annotation></semantics></math>.

#### Elements as the basis of the tokenization.

The finite element is the basic unit of Armadillo. Each element is embedded from its node positions relative to its centroid, their distances to the barrier, and the thickness and material of its part. Our meshes have approximately $10^6$ elements, so one token per element would make full attention prohibitively expensive. Transformer surrogates for large 3D simulations reduce the token count in different ways: UPT \[11\] pools the input points into a small set of latent tokens, AB-UPT \[1\] attends over a subset of anchor points and decodes the remaining points from them, and P3D \[39\] compresses local regions of a regular grid with a convolutional encoder. Following vision transformers \[7\], we instead group elements into patches: each patch becomes one *token*, obtained by concatenating its element embeddings in a fixed order and applying a linear projection.

The order in which elements are grouped matters, yet unlike text, an FE mesh has no natural ordering. A common choice in computer vision is a space-filling curve (SFC) \[8\], which places elements that are close in space next to each other. However, as shown in Figure 3, this approach ignores the connectivity of the mesh, which means that the curve can jump between surfaces that are close to each other but not connected; such discontinuities make localized phenomena, such as folding in the crush zone, harder to capture. We therefore propose an alternative: *geodesic patching* within each part. Using geodesic distances along the mesh, each part is recursively bisected between two furthest poles, until each region holds at most $K=128$ elements, and small neighboring regions are then merged up to that size. The full algorithm is given in Section A.2. Every patch is therefore contiguous on the surface and lies within a single part. This patching strategy reduces the number of tokens by a factor of $\approx K$, in our case giving roughly $10^4$ tokens per simulation.

#### Global attention over patches.

The patch tokens pass through a stack of transformer blocks with full self-attention. Positions enter through three-dimensional rotary embeddings \[5\] of the patch centroids at rest, such that the attention only depends on relative, rather than absolute positions. The query time $\tau$, encoded with Fourier features, the impact speed and the vehicle’s initial gap to the barrier form one conditioning vector which modulates every block through adaptive layer normalization \[4\].

#### Attention over parts.

Parts are natural units for crash behavior: they group elements with the same material and section, and much of their motion is rigid, especially far from the crush zone. Thus, explicitly incorporating this notion into the Armadillo architecture gives a useful inductive bias and separates larger-scale whole-body rigid motion from the cm- and mm-scale motions happening in the crush zone. To model parts and their interactions, we mean-pool the patch tokens of each part into a part token, apply self-attention blocks over the part tokens with rotary embeddings of their centroids, and fuse each part token back into the tokens of its patches.

![](images/6eebd01ff6feaa6998efae4a57d18e5b5a00615f32a15779a7e79c3dea6f17e0.webp)

Figure 3a: Hilbert curve vs. geodesic patching

![](images/53e6c553af2038c6de8a7de6febe3249a0a29e094499455ff33268d457cce6b7.webp)

Figure 3b: Geodesic patching of the hood

Figure 3: Patching strategies. (a) Space-filling curves, in our case Hilbert curve on each part, can lead to non-contiguous patches on the surface, whereas the geodesic patching guarantees contiguity by construction. (b) Geodesic patching cuts each part recursively between distant poles until every patch has at most <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow><annotation encoding="application/x-tex">K=128</annotation></semantics></math> elements; the full algorithm is given in Section A.2.

#### Multi-scale prediction.

The decoder follows the same FE hierarchy to capture the multi-scale physics of a crash. (1) First, each part token predicts a rotation and a translation of its part. Parts do not move purely rigidly, though: crush zones fold and bend. Each patch token therefore predicts a rigid correction, composed on top of its part’s motion. The patches of a part thus share its motion by default but can depart from it where the part deforms. The per-patch rigid motions are also derived by applying a smoothing kernel over nearby patches of the same part to avoid kinks in the rigid prediction at patch boundaries. This gives $u_\mathrm{rigid}$. (2) Second, each patch token predicts a quadratic displacement field in the patch’s local coordinates, with one shift, three linear and six quadratic coefficients per axis (30 numbers per patch). This field, $u_\mathrm{quad}$, captures smooth stretching and bending inside the patch. (3) Lastly, a node head $h$ adds the remaining fine-scale deformation, producing the residual displacement shown in Figure 2. The overall predicted displacement is thus: $$\begin{equation}
  \hat u = u_\mathrm{rigid} + u_\mathrm{quad} + 0.1\,h ,
\end{equation}$$ in the normalized units of Section 3.3. The weighting factor on the node head ensures that the large motion comes from the structured terms, and the node head only adds local detail.

#### Element and node readout.

Each decoded patch token is projected to the embeddings of its $K$ elements. To avoid seams at patch boundaries, we add a LIIF-style local decoder \[2\]: each element reads its own patch and the three nearest patches of the same part through a small network that sees the patch token and the element’s position relative to the patch center, and the four results are averaged with weights that decrease with the distance to each patch center. The element head then predicts the von Mises stress and effective plastic strain. Each node averages the embeddings of its incident elements and adds its own input features, and the node head $h$, Equation 3, maps the result to the residual displacement.

#### Connectors.

Connectors strongly influence the crash response: for example, if a spot weld within the front rail fails prematurely, this can disrupt the rail’s progressive folding, cause joint separation and reduce its energy absorption. As shown in Figure 20, each connector is represented as a token built from its type, its properties (e.g. stiffness and failure limits) and the nodes it connects, described by their offsets from the connector center, surface normals and the material properties of the parts they attach to. Connector tokens do not join the self-attention; instead, they exchange information with the patch tokens through cross-attention. Before the first patch block, each connector and the patches containing the nodes it connects read each other; connectors then attend to all patch and connector tokens, and every patch attends to all connectors. Both exchanges are repeated midway through the patch blocks. During decoding, every element within 30 mm of a connector reads up to two nearest connector tokens, as shown in Section B.

![](images/56c1ab27deb359beaa63161834b560f4ea3a223394d63d83aebe43e0b5ca745a.webp)

Figure 4: The predicted motion is decomposed into multiple scales. First, the decoder predicts the rigid motion for each part, then refines it with a separate translation and rotation for each patch (to account for deformed parts that no longer move rigidly). On top of this, a quadratic approximation captures local bending. Stresses and strains are read directly from the element features, which gather information from 4 neighboring patches, while the node head predicts the remaining displacement residual.

## 3.3 Training objective

Our objective combines three node-level and two element-level terms: $$\begin{equation}
    \mathcal{L}
    =
    \underbrace{
        \mathcal{L}_{\mathrm{disp}}
        + \lambda_{\mathrm{res}}\mathcal{L}_{\mathrm{res}}
        + \lambda_{\mathrm{edge}}\mathcal{L}_{\mathrm{edge}}
    }_{\text{node-level terms}}
    +
    \underbrace{
        \lambda_{\mathrm{VM}}\mathcal{L}_{\mathrm{VM}}
        + \lambda_{\mathrm{PS}}\mathcal{L}_{\mathrm{PS}}
    }_{\text{element-level terms}}.
\end{equation}$$ Three terms are mean squared errors on the quantities of interest: displacement, von Mises stress and plastic strain. The remaining two reinforce the inductive biases of Armadillo.

#### Residual loss.

The decoder predicts the displacement at three scales: rigid motion of parts and patches, smooth deformation within patches and node-level residual, but this structure alone does not determine which scale learns what. $\mathcal{L}_\mathrm{res}$ therefore supervises the non-rigid terms $u_\mathrm{quad} + 0.1\,h$ of Equation 3 directly on the residual left after subtracting a patch-wise rigid fit of the ground-truth displacement, giving the small, harder-to-learn deformation its own training signal. The rigid motions themselves receive no separate loss.

#### Edge loss.

The displacement loss scores each node independently, so it cannot tell whether neighboring nodes have moved correctly relative to one another. Two predictions with the same node error can therefore look very different: if neighboring nodes are off in the same direction, the part is merely shifted; if they are off in different directions, it is distorted, with dents and kinks the simulation does not have. The edge loss targets this second kind of error. For every pair of nodes that share an element, edges and diagonals alike, it compares the displacement of one node relative to the other in the prediction and in the simulation, and penalizes the mean squared difference. An error shared by both nodes cancels in this difference, so the loss measures only errors in how each element deforms: stretching, shearing, bending, and local rotation. Because it is computed on the final node displacements, it also covers elements that span two patches, so a seam at a patch boundary (which might occur because of patching artifacts) is penalized like any other distortion.

Full definitions, target transformations and weights are provided in Section A.1.

# 4 Data Corpus: Full-Vehicle Crash Simulations

Our dataset is built from publicly available full-vehicle finite-element models released by the Center for Collision Safety and Analysis (CCSA)[^1] and the National Highway Traffic Safety Administration (NHTSA)[^2]. They cover pickups, SUVs, large cars, and small cars, with 0.73M to 2.69M nodes, as illustrated in Figure 5b. From each base model, we generate design variants by independently sampling four types of modifications: (1) smooth mesh morphing along five axes (front and rear overhang, wheelbase, width, and cabin height), which preserves the mesh topology; (2) scaling of shell thickness in six part groups along the frontal load path; (3) scaling of the yield curves of material groups; and (4), for a subset of vehicles, variation of spot-weld and adhesive strength and random removal of a fraction of the connectors, mimicking designs with fewer welds. Each modification changes the crash response in a different way: morphing changes the available crush length and the mass distribution, thickness and yield strength change how much force the load path carries before it deforms, and connector variations change how load passes between parts. Thicker sheets in the front rails, for instance, add mass and stiffen the front structure, which can reduce intrusion but raise the deceleration of the cabin. These variations are illustrated in Figure 6, and Section C.2 gives additional details about each modification.

![](images/e1e4b01631bd2ab32386f4e66ff70f0dacda116c05b2d19301d6979b5bc41fc8.webp)

Figure 5a: Total number of nodes.

![](images/bb3756bd49fbc76fbc75f9273ba389461fed4ca5ccbc5bdb255f4b29736f54eb.webp)

Figure 5b: The ten public base vehicles.

Figure 5: (a) Total number of nodes of our dataset and of the public crash datasets, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mo>∑</mo><mtext mathvariant="normal">sims</mtext></msub><msub><mi>N</mi><mtext mathvariant="normal">nodes</mtext></msub><mo>×</mo><msub><mi>N</mi><mtext mathvariant="normal">frames</mtext></msub></mrow><annotation encoding="application/x-tex">\sum_{\text{sims}} N_\text{nodes} \times N_\text{frames}</annotation></semantics></math>, on a logarithmic scale: the number of mesh nodes summed over all output frames of all simulations, i.e. the trainable degrees of freedom divided by three (one displacement vector per node and frame). We count our frames and CarCrashNet’s at a 5 ms stride; CarCrashNet does not report the duration of its full-vehicle simulations, which we take equal to that of our runs of the same vehicle. SHIFT-Crash is counted at its native 10 ms output. (b) The ten public base vehicles, colored by vehicle category (<span style="color: suv">SUV</span> / <span style="color: pickup">Pickup</span> / <span style="color: large">Large vehicle</span> / <span style="color: small">Small vehicle</span>), with the number of nodes (shells, solids and beams) of the stock model.

#### Load case, solver, and validation.

All simulations are frontal impacts into a rigid wall at 56.3 km/h (35 mph) lasting 120–200 ms depending on the vehicle. We run them with the open-source explicit solver OpenRadioss \[63\] (release `latest-20260728`), after converting the LS-DYNA base models; the conversion does not guarantee results identical to LS-DYNA. For two base models also simulated in LS-DYNA, the <span style="color: suv">SUV 1</span> and the <span style="color: pickup">Pickup 1</span>, we show in Sec. C.5 close agreement on key global metrics, with ISO/TS 18571 ratings of 0.97–0.98 for the energy histories. The wall moves with the morphed vehicle front, so each design keeps the baseline gap between bumper and wall, and we store one output frame every 5 ms. We discard any simulation whose added mass, energy-balance error, positive-mechanical-energy error, or hourglass-energy share exceeds 10% at any time. The base models were validated against physical crash tests by their developers, and we assume that this validation carries over to their design variants.

![](images/79c5b66b3558dd1352d6772ed6e27a6894332eee491dd248bd6e0ca045584fa9.webp)

Figure 6a: The five geometry axes.

![](images/552ea97fbd67285e34b859e4b44c54df7c93848785b50efa8f6fee64c295ed36.webp)

Figure 6b: Wheelbase at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>θ</mi><mo>=</mo><mi>+</mi><mn>0.05</mn></mrow><annotation encoding="application/x-tex">\theta=+0.05</annotation></semantics></math>.

![](images/5a38e83c90b7b80feb299652a8a0e4c2e99fdb42dabe7f960ccb5ca9a82e7d44.webp)

Figure 6c: The six thickness zones.

Figure 6: Geometry and thickness variations on <span style="color: large">Large 2</span> vehicle geometry. (a) The arrows show the dimension that each axis changes. (b) The morphed mesh is colored by the nodal displacement, and the dashed line is the outline of the baseline mesh. (c) Part groups with thickness variations for the <span style="color: large">Large 2</span> vehicle geometry. Five part groups follow the frontal load path. The sixth groups the remaining structural parts, shown translucent. All parts of a group share the same thickness scaling factor.

r0.42 ![](images/8bd770d0d7f2eeb1323de927e14f8b842a38a08f16af9c8be9d062d41de993ff.webp)

#### Why vehicles crash differently.

The vehicles respond differently to the same load case because their front structures differ in layout, not only in dimensions: the pickups are body-on-frame, most of the other vehicles are unibodies, and mass, crush length and load-path stiffness differ between them. In Figure 7, the median occupant load criterion (OLC) ranges from 25 g to 41 g across vehicles, while the design variations of a single vehicle spread it by up to 20 g. Generalizing to a new vehicle therefore requires transferring the physics to a different structure, not interpolating between nearby designs.

#### Fine-mesh data.

For the <span style="color: large">Large 2</span> car, we additionally refine the mesh from $\sim$0.92M to $\sim$11.6M nodes and simulate 303 design variants, used only for fine-tuning. Some designs are simulated on both meshes, which allows a direct comparison, see Sec. C.4. Refinement resolves features such as the folds in crushing members more finely, but adds no geometric detail.

#### Scale and cost.

Our dataset contains 55,049 full-vehicle simulations of ten vehicles, eight of which are used for pretraining as shown in Figure 8. Generating them took about $1.2\times10^{7}$ CPU core-hours, 219 per simulation on average as shown in Table 3. The two existing public crash datasets, also built on public vehicle models and OpenRadioss, are SHIFT-Crash \[54\], with about 5,200 simulations of a single vehicle, and CarCrashNet \[22\], with 825 full-vehicle simulations of three vehicles. Measured in total nodes (mesh nodes times frames at a 5 ms stride), our dataset is 100 times larger than SHIFT-Crash and 160 times larger than CarCrashNet,[^3] and it required about 130 times the compute of CarCrashNet’s vehicle simulations.

#### Limitations.

Scale alone does not make the data representative of industrial practice. The base models are public, mostly more than ten years old, and coarser and simpler than production models, with simplified materials and connections and no electric vehicles. All simulations share a single load case, and design variants are not validated individually. Finally, for data generation we use an open-source solver, instead of the commercial solvers usually used in the industry. Section C.5 compares it with LS-DYNA on two base models and Sec. C.6 discusses these and further gaps in detail.

# 5 Crashtral: A Path Toward Industry-Relevant Foundation Models

We introduce Crashtral, a foundation model for full-vehicle frontal crash simulation designed to scale to industrial mesh resolutions. Crashtral is pretrained on about 40k simulations spanning eight base vehicle geometries and their design variants, as illustrated in Figure 8.

#### Data-efficiency multiplier.

Generating simulations of high-fidelity vehicle models is expensive, so the value of a pretrained model lies in how much it reduces the data needed for new tasks. We quantify this with the *data-efficiency multiplier*: the factor by which fine-tuning reduces the number of simulations needed to reach a given accuracy, compared with training from scratch.

We evaluate Crashtral’s industry-readiness on three questions that determine how successfully Crashtral can be adapted to industrial applications and use the answers to chart the path toward closing the remaining gaps.

1.  **Does Crashtral’s Armadillo architecture move the Pareto frontier of accuracy vs. compute?** The Armadillo architecture is both more accurate than existing state-of-the-art baselines and requires less training compute across model sizes, see Section 5.1.

2.  **Does Crashtral adapt and scale to high-fidelity mesh resolutions?** Crashtral can be adapted to higher-fidelity data with 12M-node meshes, see Section 5.3.1. Compared to training from scratch, Crashtral achieves a data-efficiency multiplier of **18**. Furthermore, the Crashtral model architecture can be scaled to industry-scale mesh sizes that span more than 20M nodes with linear memory scaling on recent GPU architectures.

3.  **Does Crashtral generalize to unseen vehicle geometries?** Since no pretraining corpus can cover every new design, we fine-tune on vehicles held out from pretraining in Section 5.3.2. Crashtral achieves a **6.8**–**27** data-efficiency multiplier compared to training from scratch, depending on the vehicle.

Together, these answers suggest a path toward industrial use. Most industrially relevant simulations are proprietary, and training a model on a manufacturer’s own data alone would require prohibitively many new simulations. Starting from Crashtral, manufacturers can instead fine-tune on their own vehicles and meshes, which makes such a model feasible at a fraction of the data-generation cost.

![](images/a69c74508344df9f4e84cbe9f305f9c2e2bd10328a99e1800974799422f703d4.webp)

Figure 8: **Crashtral is pretrained once and fine-tuned to finer meshes and new vehicles with few simulations.** (a) Pretraining on 40K frontal crash simulations of eight vehicles from four classes. (b) Resolution transfer to <span style="color: large">Large 2</span> with a 12M-node mesh (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>∼</mo><annotation encoding="application/x-tex">\sim</annotation></semantics></math>1M in pretraining): Crashtral reaches 3% relative displacement error with 10 simulations, the smallest budget tested, versus about 180 from scratch (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>18</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">18\times</annotation></semantics></math>). (c) Geometry transfer to two unseen vehicles: to reach 4%, Crashtral needs 44 (<span style="color: pickup">Pickup 3</span>) and 21 (<span style="color: small">Small 2</span>) simulations, versus about 1,200 and 140 from scratch (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≈</mo><mn>27</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">\approx 27\times</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6.8</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">6.8\times</annotation></semantics></math>). Bars: training simulations needed to reach the target, read off fitted learning curves; hatched segments are extrapolated.

## 5.1 Performance and Scaling of the Armadillo Architecture

We first compare the Crashtral architecture with state-of-the-art neural surrogates for mesh-based simulation, both in accuracy and in how far it scales in mesh size. For this comparison we train all models on a single base geometry, <span style="color: pickup">Pickup 1</span> with $\sim$1M elements, without pretraining. The baselines are Transolver \[71\], Transolver++ \[72\], Transolver-3 \[73\], GeoTransolver \[34\], CrashSolver \[22\], SMART \[70\] and MGN-T \[57\]. Each model is trained at three different sizes (S, M and L) based on the original implementations and matching optimizer updates for a fair comparison. We tune each baseline individually with learning rate screening runs, and predict only displacement. Common settings and hyperparameters can be found in Section H. Beyond displacement, Armadillo also predicts element-level quantities such as plastic strain and von Mises stress[^4], but only nodal displacement error metrics are shown in this analysis.

Figure 9 reports the displacement $L_2$ error averaged over the full test trajectories, and the bending error, defined as the mean error in the fold angle between adjacent shell elements. The displacement error is dominated by the large-scale motion of the vehicle and its parts, so a prediction can place each part correctly yet misrepresent how it folds. Folds are where thin-walled members absorb energy, and they determine the deformed shape from which intrusions and contacts are measured; the bending error quantifies this directly and, being purely geometric, applies to any model and dataset. See Section I.3 for more details.

#### The Armadillo architecture is the most accurate.

Its displacement error is 7.80, 7.33 and 7.11 mm at sizes S, M and L, 15–17% lower than that of the strongest baseline, SMART (9.22, 8.81 and 8.48 mm); the other baselines range from 9.4 to 10.3 mm. It is also the most compute-efficient as shown in Figure 9a: at size S it uses about as much training compute as the smallest SMART model, yet it is more accurate than SMART at size L, which uses about $7\times$ more. Our model also reproduces the shape of the deformed structure more accurately. Its bending error is 0.71°, against 0.92° for the best baseline (CrashSolver) and 2.83° for SMART, see Figure 30. The difference is visible where the front rail folds as visualized in Figure 9b. A similar analysis for the SHIFT-Crash benchmark dataset can be found in Section I.1.

![](images/91c8257a0f3e9377a7cf211348ba04aa93a90729c4516ba7aa58d10ef15024ce.webp)

Figure 9: **Armadillo achieves the lowest displacement and bending errors at the lowest training compute.** (a) Displacement <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error against training FLOPs for every model at sizes S, M and L (marker size), with the bending error of each model’s largest size relative to Armadillo beside its name. MGN-T is shown at size S only, since sizes M and L run out of GPU memory. (b) Right front rail of one <span style="color: pickup">Pickup 1</span> test crash at 200 ms, colored by the fold-angle (bending) error with respect to the FE simulation; close-ups of the most folded region below.

## 5.2 Pretraining of Crashtral

We pretrain Crashtral jointly on eight base vehicle geometries and their design variations. We train three model sizes, S (29M parameters), M (358M) and L (1.5B), for 12 epochs, where one epoch is one pass over every pair of training simulation and query time, which amounts to about 1.3M samples and 20.5k updates at batch size 64. Matrix-valued parameters are optimized with Muon with weight decay 0.05. Embeddings, output heads, biases and other one-dimensional parameters use AdamW with learning rate $3\times10^{-4}$ and weight decay 0.05. The Muon learning rate is tuned per size at batch size 64: $2.25\times10^{-3}$ (S), $7.5\times10^{-4}$ (M) and $5\times10^{-4}$ (L). We use a warmup-stable-decay schedule with 30-step linear warmup, a constant learning rate, and a cosine decay to 10% of the peak over the second half of training. Each training sample is drawn from one vehicle geometry, chosen with probability proportional to its number of training samples, i.e. pairs of a simulation and a query time, so that every geometry is seen for the same number of epochs. Within a geometry, we sample a design variant and a query time on a 5 ms grid, covering the first 120–200 ms of the crash depending on the geometry. We apply random mirroring about the vehicle’s symmetry plane with probability 0.5 and yaw rotations of up to $\pm2^\circ$. Displacements are normalized per time step with statistics pooled over all geometries. Von Mises stress and plastic strain are supervised alongside the displacement with loss weights 0.036 and 0.054. Architecture configurations for each size and all training hyperparameters are listed in Section D.

![](images/d8c0c8bf22fbcee06241d1ecfb1f0ea4985b86eda464482b78fa5fa33ca7a3c5.webp)

Figure 10: **Fine-tuned on 250 simulations, Crashtral reproduces the finer crush folds of the high-resolution mesh.** Front 600 mm of the left longitudinal rail (dark blue in a, d) of an unseen <span style="color: large">Large 2</span> design at 30 ms. Top: 0.9M-node mesh, pretrained model. Bottom: 11.6M-node mesh, model fine-tuned on 250 simulations. (b, e) Simulation. (c, f) Crashtral, colored by displacement error. The error concentrates in the folded front 250 mm.

## 5.3 Adaptation and generalization capabilities

At the current scale of Crashtral’s pretraining corpus, zero-shot predictions on new vehicle geometries are challenging. Depending on accuracy targets, additional simulation data is required for fine-tuning and adapting the model. We evaluate how well Crashtral adapts to two tasks of direct practical relevance: meshes an order of magnitude finer than those seen in pretraining, and vehicles that are not part of the pretraining corpus. In all experiments we fine-tune the M model and compare it with the same architecture trained from random initialization on the same data. The fine-tuning recipe is the same for every target: LoRA \[40\] adapters (rank 64) on every transformer block, fully trained output heads and condition embedding, and half of each batch replayed from the eight pretraining vehicles, so that accuracy on them is retained. Section J gives the full setup, ablates each of these choices and describes additional fine-tuning results. We measure the success of adaptation with the data-efficiency multiplier, evaluated at a relative displacement error of 3% for the finer mesh and 4% for unseen vehicles.[^5]

### 5.3.1 Adaptation to industry-scale mesh sizes

The largest mesh in our pretraining corpus has $\sim$2.3M nodes, whereas industrial full-vehicle models often exceed this by an order of magnitude. Since no open vehicle model exists at that resolution, we construct one by refining the mesh of <span style="color: large">Large 2</span> from $\sim$0.92M to $\sim$12M nodes, as described in Section C.4. We simulate 250 design variants for training and 46 for testing. Refinement does not add the geometric detail of a natively high-resolution model, but it tests adaptation to a mesh more than ten times finer than the one seen in pretraining, while keeping the vehicle itself unchanged.

Figure 11 (e, f) shows the test displacement and occupant load criterion (OLC) errors against the number of training simulations. Fine-tuned Crashtral reaches the 3% displacement threshold with only 10 simulations, the smallest budget we test, whereas training from scratch is still above 4% with 100 simulations and needs about 180 to reach the threshold, a data-efficiency multiplier of at least $18\times$.[^6] The OLC shows the same picture: Crashtral stays within the 1 g tolerance from 10 simulations onward, while training from scratch only reaches it between 100 and 250 simulations. Figure 10 compares Crashtral’s predictions on the coarse and refined versions of the <span style="color: large">Large 2</span> vehicle.

![](images/1fe898d87e5a6edfa727add41069969dd4afeb470c00f69212758e5514715294.webp)

Figure 11: **Fine-tuning Crashtral versus training from scratch on new vehicles and on a fine mesh.** (a, d) Data-efficiency multiplier: training simulations each model needs to reach a relative displacement <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error of 4 % on the new vehicles (a) and 3 % on the fine mesh (d), read off the fitted trends in (b) and (e), and how many times more training from scratch needs; hatched where a trend is extended past the model’s last run. New vehicles <span style="color: pickup">Pickup 3</span> and <span style="color: small">Small 2</span> (b, c) and fine mesh <span style="color: large">Large 2</span> with 12M nodes (e, f): relative <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error of the displacement and OLC error against the number of training simulations. Curves: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>y</mi><mo>=</mo><mi>E</mi><mo>+</mo><mi>A</mi><msup><mi>N</mi><mrow><mi>−</mi><mi>α</mi></mrow></msup></mrow><annotation encoding="application/x-tex">y = E + A N^{-\alpha}</annotation></semantics></math> fitted to each model’s runs.

#### Pretraining reduces the simulation cost of high-resolution models.

One high-resolution simulation costs about as much CPU time as 35 simulations at pretraining resolution. The roughly 170 simulations saved on the refined <span style="color: large">Large 2</span> therefore correspond to about 6k pretraining simulations, around 15% of our 40k-simulation pretraining corpus. Since the corpus is generated once but the saving recurs for every new high-resolution vehicle, pretraining would pay for itself after about six to seven such vehicles. Other uses of the pretrained model, such as transfer to new vehicles, as shown in Section 5.3.2, shorten it even further.[^7]

![](images/106ab39c3a325a646f84888eac498d7232df673b5a1d4e14e0995a692daaaf0e.webp)

Figure 12: **Crashtral’s training memory grows linearly with mesh size, and both memory and inference time split across GPUs.** (a) Peak memory per GPU when training the M model, against the number of mesh nodes, for 1 to 16 GPUs with context parallelism. Horizontal lines mark the memory of H200, B200, and GB300 GPUs. A single H200 fits a 30M-node mesh, and four B200s fit 100M nodes. (b) Time for one model pass (one predicted frame) of the M model on 1, 2, and 4 H200 GPUs. Four GPUs predict a frame of a 100M-node mesh in 43 s. In both panels, solid lines with markers are measured and colored dashed lines are projections: linear for memory, a power law for time.

#### Scaling to industry-size meshes.

Industrial crash models have more than 20M nodes, an order of magnitude more than the meshes most neural surrogates are trained on. Figure 12 shows that Crashtral’s training memory grows linearly with the number of mesh nodes, and context parallelism divides the node-dependent part across GPUs, so the largest trainable mesh grows almost proportionally with the number of GPUs. In our measurements, a single H200 already trains on a 30M-node mesh, which covers most industrial vehicle models, and four H200s handle 60M nodes. Extrapolating the measured trends, four B200s fit meshes of 100M nodes. Inference splits across GPUs in the same way, as shown in Figure 12b. On one H200, a forward pass that predicts one frame of a 20M-node mesh takes 9 s. Four GPUs cut one frame of a 40M-node mesh from 28 s to 8 s. A full 200 ms crash, which is 40 frames, therefore takes about 6 min on 20M nodes and 5 min on 40M nodes using 4 GPUs, compared with hours to days for the FE solver on meshes of this size.

### 5.3.2 Generalization to new vehicles

The diversity of our dataset is limited mainly by the number of base vehicle geometries. Design variations of a given vehicle, such as changes in materials, part thicknesses or shape morphing, can be generated automatically, but new base geometries cannot. Most are the intellectual property of vehicle manufacturers, and only a handful are openly available. With eight base geometries, the pretrained model cannot be expected to predict unseen vehicles accurately zero-shot. In practice it must be adapted with simulations of the new vehicle and its design variants. Generating these simulations dominates the cost of adaptation, even for a manufacturer that already owns the geometry. We therefore treat Crashtral as an initialization and ask how many fewer simulations fine-tuning requires than training from scratch to reach a given accuracy. Similarly to the previous fine-tuning case, since this cost recurs with every new vehicle program, so does the saving, while the cost of pretraining is incurred only once.

#### Fine-tuning needs 6.8 to 27$\times$ fewer simulations for new vehicles.

We fine-tune Crashtral on two vehicles absent from pretraining, <span style="color: pickup">Pickup 3</span> and <span style="color: small">Small 2</span>, see Figure 11. To reach a relative displacement error of 4%, it needs 44 and 21 simulations, whereas training from scratch would need about 1,200 and 140.[^8] The gap is largest with little data: with 10 simulations, fine-tuning halves the displacement error on <span style="color: pickup">Pickup 3</span> (5.3% vs 11.4%), a level training from scratch only reaches after about 240 simulations. On the same vehicle, fine-tuning reaches the 1 g OLC tolerance within 50 simulations, while training from scratch is still at 1.3 g after 250 simulations.

# 6 Emergent Foundation Model Behavior and Scaling Properties

Beyond the impact it can have on engineering workflows, at its core, Crashtral represents a scientific breakthrough, showing the emergent foundation model behavior in crash simulation. Large language models became broadly useful because their accuracy improves predictably with more data and larger models, and this scaling is what makes pretraining valuable downstream. Whether physics models behave the same way is an open question, especially in crash simulation: a crash model must learn the physics that governs a structure, and it is not clear that a single pretrained model can generalize across vehicles and within-vehicle variations. In this section, we study the emergence of such scaling behavior in crash simulation along three questions.

1.  **How does a single-vehicle model scale?** Data-constrained scaling laws show that displacement accuracy is driven by unique simulations, while stress and plastic strain also benefit from larger models and repeated training. All vehicles follow the same law up to a vehicle-specific error floor and difficulty, suggesting that, with the right representation, vehicles share behavior that a single model could learn. See Section 6.1.

2.  **What changes when training on many vehicles?** Foundation-model behavior emerges, and, as with LLMs, only at scale: the generalist trained on all eight vehicles trails the specialists at size S, catches up at M, and overtakes them on their own vehicles at L. Larger models have the capacity to better take advantage of our heterogeneous data corpus, which helps most on the vehicles with the fewest simulations; a model does not have to learn all the physics of motion from just a few examples, and can focus on the details specific to those data. See Section 6.2.

3.  **Does the advantage carry over to fine-tuning?** The broader the pretraining corpus, the more efficiently Crashtral adapts, both to unseen vehicles and to finer meshes. These are payoffs we attribute to the variety of examples in our training data. See Section 6.3.

Together, these results show that Crashtral behaves like a foundation model, and they point to three ways to improve it: (1) more unique simulations, the main lever for displacement accuracy; (2) pretraining on more vehicle geometries, which strengthens cross-vehicle transfer and makes adaptation more efficient; and (3) larger models, to exploit the growing diversity of the data.

## 6.1 Data-constrained scaling of single-vehicle models

In crash simulation, data rather than compute is the binding constraint. A full-vehicle simulation in our corpus costs 219 CPU core-hours on average, so each vehicle has only between 1,000 and 10,000 simulations, and training for more epochs means revisiting the same ones. The practical question is therefore how to spend additional compute when the data is fixed: on a larger model, or on more passes over the same simulations? Both are ways of getting more out of the data we have instead of generating new simulations.

Scaling laws offer a principled answer. For language models, the test error follows a power law in model size and data \[46, 38\], and \[3\] extend this to the case where data is repeated rather than each training sample being unique: $$\begin{equation}
      L(N, U, D) \;=\; E \;+\; \frac{A}{N^{\alpha}} \;+\; \frac{B}{D'^{\,\beta}} .
\end{equation}$$ Here, $E$ is the irreducible error, the second term is the error due to finite model size $N$, and the third is the error due to finite data.[^9] The key quantity is the *effective* data $D'$, which counts repeated simulations as worth less than new ones. If $U$ unique simulations are processed in $1 + R$ passes, the $R$ repeated passes are discounted as $$\begin{equation}
      D' \;=\; U \left[\, 1 + R^{*}\left(1 - e^{-R/R^{*}}\right) \right].
\end{equation}$$ The repetition constant $R^{*}$ measures how long repetition stays useful. For $R \ll R^{*}$, a repeated pass is worth almost as much as new data; for $R \gg R^{*}$, further passes add nothing, and $U$ simulations are worth at most $U(1 + R^{*})$ new ones. A small $R^{*}$ therefore means that a quantity needs new simulations, while a large one means it can also learn from repetition.

![](images/cc82fc37e14c5b903102ddc7ae8d134d74509be99d8107a85407ea5810b32995.webp)

Figure 13: **Fresh simulations drive displacement; plastic strain and stress also gain from more passes and larger models.** (a) Reducible displacement error of every run collapses onto one data-constrained law, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>=</mo><mn>0.96</mn></mrow><annotation encoding="application/x-tex">\beta = 0.96</annotation></semantics></math>, for all vehicle classes. (b) Effective over unique simulations against passes over the data: repetition stops paying off for displacement almost immediately (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mo>*</mo></msup><mo>=</mo><mn>1.4</mn></mrow><annotation encoding="application/x-tex">R^* = 1.4</annotation></semantics></math>), but not for plastic strain (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mo>*</mo></msup><mo>=</mo><mn>11</mn></mrow><annotation encoding="application/x-tex">R^* = 11</annotation></semantics></math>) or stress (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mo>*</mo></msup><mo>=</mo><mn>15</mn></mrow><annotation encoding="application/x-tex">R^* = 15</annotation></semantics></math>). (c) Error relative to the smallest model at full data: larger models reduce plastic-strain and stress errors by about 12 %, displacement by about 3 %.

We train separately on five vehicles: <span style="color: pickup">Pickup 1</span>, <span style="color: small">Small 1</span>, <span style="color: large">Large 2</span>, and two SUVs, <span style="color: suv">SUV 1</span> and <span style="color: suv">SUV 3</span>. We vary the model size (29M to 1.5B parameters), the number of unique simulations (250 to the full dataset) and the number of passes (up to 16); Section F gives the full setup. The rates $\alpha$ and $\beta$ and the repetition constant $R^{*}$ are shared across vehicles, while the floor $E_d$ and the scales $A_d$ and $B_d$ are fitted per vehicle. Runs that overfit are represented by the best error that early stopping or a smaller model would have reached, as described in Section F.

#### All vehicles follow the same law.

A single law with shared rates describes all vehicles, with fit errors of 4.4 %, 2.4 % and 1.6 % for displacement, plastic strain and von Mises stress. Figure 13a shows this for displacement, and Figure 25 in the appendix for all three quantities. Fitting the rates separately for each vehicle helps only modestly, lowering the fit errors to 3.4 %, 2.2 % and 1.1 %, and leaving out any one vehicle changes the displacement $\beta$ by at most 0.05. Vehicles differ in difficulty, but they improve at the same rate, which suggests behavior shared across vehicles that a single model could learn.

#### Displacement needs new data; stress and strain also profit from compute.

Displacement is driven by unique simulations: with $\beta = 0.96$, each doubling of the effective data removes about half of the remaining reducible error. As Figure 13b and c show, repetition adds little for displacement, since $R^{*} = 1.4$ means a dataset is worth at most 2.4 times its unique simulations, and growing the model from 29M to 1.5B parameters reduces its error by only about 3 %. Plastic strain and von Mises stress, in contrast, keep learning from repetition, with $R^{*} = 11$ and 15, and from larger models, which reduce their errors by about 12 %. For displacement, extra compute is therefore best spent on new simulations; for stress and strain, more passes and larger models also pay off.

## 6.2 The first crash simulation foundation model

The shared scaling law of Section 6.1 hints that different vehicles have common behavior. We now test whether a single model can exploit it by training Crashtral on all eight pretraining vehicles at three sizes, S (29M), M (358M), and L (1.5B parameters), and comparing it with specialists of the same size (i.e., one for each vehicle). Each model is trained for 1 to 12 epochs; unless stated otherwise, we report results at 12 epochs, where generalist and specialists have seen each vehicle’s data equally often.

![](images/43e5e79cdb294fd81c6e4f079e07f549c0328337e76a161f50508826288ac0da.webp)

Figure 14: **Crashtral’s advantage over specialists at equal training compute grows with model size.** (a–c) Relative <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error against training compute for Crashtral trained on all eight vehicles (solid) and for eight per-vehicle specialists with the same total compute (dashed), at sizes S, M, and L; points mark 1–12 epochs. Errors are normalized per vehicle by the M specialist after one epoch (horizontal line) and averaged geometrically over vehicles. (d–f) Improvement of Crashtral over the specialists after 12 epochs; positive values favor Crashtral. Error bars: 95% bootstrap intervals over vehicles and test crashes.

#### Training across vehicles makes model scale pay off.

The generalist’s advantage over the specialists grows steadily with model size as shown in Figure 14d–f. It rises from $-8.0\%$ at S to $+2.7\%$ at L on displacements, and from $-15.2\%$ to $+4.8\%$ on plastic strain, with von Mises stress reaching parity at L. As with LLMs, this benefit emerges with scale: a small model must split its capacity among eight vehicles, while a large one learns a representation that transfers across them. We see no sign of saturation over the three sizes we trained, which suggests that larger models trained on more vehicles could widen the gap further.

#### Displacement benefits first.

The order in which the quantities catch up follows their repetition constant $R^*$, see Figure 13b. At size M, the generalist already matches the specialists on displacement ($+0.3\%$) but still lags on plastic strain ($-3.4\%$) and von Mises stress ($-4.6\%$). Displacement ($R^* = 1.4$) is limited mainly by the number of unique simulations, which is exactly what the generalist gains by pooling vehicles. Plastic strain and stress ($R^* = 11$ and 15) keep improving with repeated passes, which suggests that they are also limited by how well the model fits each vehicle, so sharing capacity across vehicles costs more until that capacity is large enough.

#### Training across vehicles helps most where data is scarce.

The gain is not uniform across vehicles, see Figure 15. On displacement, it is largest for the vehicles with the fewest training simulations, about 11% on one of the <span style="color: large">Large</span> cars with $\sim$1.2k simulations, and shrinks roughly with the logarithm of the dataset size, to parity on the vehicles with $\sim$8–9k. Von Mises stress follows the same trend, and plastic strain improves on every vehicle, by 2–11%, with a weaker dependence on dataset size. The generalist thus compensates for limited per-vehicle data with simulations of other vehicles, which is the most relevant setting in practice, since data for a new vehicle starts small.

![](images/b8e7bcd518700064655853efb71c8ed4171168b7cf9ae94e3e7bbee56a01501a.webp)

Figure 15: **Gains from cross-vehicle training are larger for vehicles with fewer training simulations.** Error reduction in displacement, plastic strain and von Mises stress versus per-vehicle training-set size. Each point compares Crashtral L with an L specialist, both trained for eight epochs. Positive values indicate lower <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error for the generalist. Error bars show 95% paired bootstrap intervals over test crashes; lines are least-squares fits against the logarithm of the number of training simulations.

## 6.3 Transfer improves with more pretraining geometries

Building a broader pretraining corpus is a large one-off investment, so before committing to it we need evidence that more base geometries make Crashtral a better starting point for new tasks. We therefore compare models pretrained on increasingly many geometries: single-vehicle specialists (one per pretraining vehicle, so that results do not depend on the choice), Crashtral (3), pretrained on three vehicles (<span style="color: pickup">Pickup 1</span>, <span style="color: suv">SUV 1</span> and <span style="color: small">Small 1</span>), and Crashtral from Section 6.2, pretrained on all eight. Each model is fine-tuned on every vehicle absent from its pretraining set (for Crashtral, <span style="color: pickup">Pickup 3</span> and <span style="color: small">Small 2</span>) and, separately, on the refined mesh of <span style="color: large">Large 2</span>. As a reference, we train a model from scratch on the same data, and all models use the same number of updates.

Because each model is tested on a different set of unseen vehicles, their raw errors are not directly comparable. We therefore rank them with an Elo rating, as used for chess players: after fine-tuning on 100 simulations, every pair of models fine-tuned on the same vehicle plays a game on each test crash, won by the model with the lower error (a draw if the errors are within 1%), and all games are summarized in one rating per model, with training from scratch at 1000.[^10] Transfer improves consistently with the number of pretraining geometries, see Figure 16a: every specialist beats training from scratch (mean 1311), Crashtral (3) beats every specialist (1459), and Crashtral ranks highest (1504). Head to head, Crashtral is expected to beat training from scratch on 95% of crashes, the average specialist on 75%, and Crashtral (3) on 56%.

The same ordering in terms of data efficiency can also be observed in Figure 16b–d. On the unseen vehicles, Crashtral reaches the 4% target with the fewest simulations. On the fine mesh, it stays ahead of the best specialist at every budget, while Crashtral (3), which has not seen the <span style="color: large">Large 2</span> vehicle in pretraining, needs several times more simulations to reach 3%. Each additional base geometry thus makes Crashtral a stronger starting point for both kinds of adaptation.

![](images/28812058a9bf8193360748cf9ba210eb0c24dbed3983488967798b1497e2a17a.webp)

Figure 16: **More pretraining geometries make transfer more efficient.** (a) Elo ranking on relative displacement <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> after fine-tuning on 100 simulations of vehicles absent from pretraining; each model plays only on its held-out vehicles, games are per-crash comparisons on the full test sets (lower error wins), and training from scratch is fixed at 1000. The dotted line marks the average specialist. (b–d) Relative <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error against the number of training simulations on <span style="color: pickup">Pickup 3</span> (b), <span style="color: small">Small 2</span> (c), and the refined-mesh version of <span style="color: large">Large 2</span> (d); lines are power-law fits, and shading marks the target error (4% and 3%).

# 7 Crashworthiness: A case study

Besides the full displacement, stress and strain fields, engineers condense a crash simulation into a handful of quantities on which regulatory and consumer tests rate occupant safety. To see whether Crashtral fits into this workflow, we apply the same post-processing to its predictions and to the finite-element (FE) reference on held-out simulations of all eight pretraining vehicles. We follow the standards for frontal impacts into a full-width rigid barrier, the load case of our simulations at 56 km/h: FMVSS 208 \[32\] and FMVSS 204 \[31\] in the US, UN Regulation No. 137 \[74\] in Europe, and the structural measurements reported in the US New Car Assessment Program \[60\]. These tests use speeds between 48 and 56 km/h. Our simulations contain no dummy models, so we use measurements on the vehicle structure in place of the dummy-based injury criteria. We compare against FE simulations, whose base models were tuned to match physical tests, rather than against the tests themselves.

![](images/c3da549b9f3a5ddb83372fe651113429d6c695f9597a5e790e87041786c4041b.webp)

Figure 17: **Crash pulse: Crashtral reproduces the deceleration of the occupant compartment.** (a–c) Deceleration over time for three <span style="color: pickup">Pickup 1</span> test simulations with low, median and high occupant load criterion (OLC). Black: FE reference, from the motion of the occupant compartment, averaged over 5 ms; orange dashed: Crashtral; gray: the FE model’s virtual accelerometers at the rear seats, filtered with CFC 60 according to SAE J211. The ISO/TS 18571 ratings compare Crashtral with the FE reference and with the accelerometer signal. (d–f) Predicted against FE values of the OLC, the peak 5 ms-averaged deceleration and the velocity change <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">Δ</mi><mi>V</mi></mrow><annotation encoding="application/x-tex">\Delta V</annotation></semantics></math> for 128 held-out test simulations, 16 for each of the eight vehicles.

#### Crash pulse.

How strongly the occupant compartment decelerates determines how hard the seat belt and airbag have to hold the occupant. Physical tests measure this with accelerometers on the vehicle structure near the rear seats, filtered according to SAE J211 \[67\], and summarize it by three numbers. The first is the occupant load criterion (OLC) \[51\], which models the occupant as a point mass that is initially unrestrained. At the start of the crash it keeps moving at the impact speed while the compartment decelerates, until it has moved 65 mm relative to the compartment; this phase represents the slack of the restraint system. It is then decelerated at a constant rate until it has moved a total of 300 mm relative to the compartment, at which point its speed has dropped to that of the compartment. The OLC is this constant deceleration, expressed in multiples of $g$. Because it depends on the whole velocity history rather than on a single peak, it is a robust measure of how severe a crash pulse is for the occupant. The other two numbers are the peak deceleration, averaged over 5 ms, and the total velocity change $\Delta V$. We compute all three from the motion of the occupant compartment, predicted by Crashtral and in the FE reference. To compare entire time histories, we use the ISO/TS 18571 rating \[42\], a score between 0 and 1 that is the standard for comparing virtual crash simulations with physical tests.

Crashtral reproduces the crash pulse on held-out simulations of all eight vehicles. Figure 17a–c shows the deceleration of three <span style="color: pickup">Pickup 1</span> test simulations, ranging from a mild to a severe crash. The prediction follows the FE time history closely in all three, with ISO/TS 18571 ratings of 0.93 to 0.95, in the “good” to “excellent” range. The figure also shows the signal of the FE model’s own virtual accelerometers at the rear seats, filtered as in physical tests. This signal contains faster oscillations than the 5 ms averaged motion; rated against it, Crashtral still scores 0.85 to 0.87, a “good” rating. Over 128 test simulations, 16 per vehicle, Crashtral predicts the OLC with a mean absolute error (MAE) of 0.56 g ($R^2 = 0.96$), the peak deceleration with an MAE of 2.1 g ($R^2 = 0.97$) and $\Delta V$ with an MAE of 0.35 km/h ($R^2 = 0.93$), as shown in Figure 17d–f.

#### Cabin intrusion.

Leg, knee and chest injuries in frontal crashes come from structure that is pushed into the occupant’s survival space. We track three standard measurements: the rearward displacement of the steering column, which FMVSS 204 limits \[31\], the intrusion of the firewall into the driver’s footwell, and the shortening of the toe pan below the pedals. All three are measured relative to the occupant compartment, so that the motion of the vehicle as a whole does not count as intrusion.

How the cabin deforms differs from vehicle to vehicle, and Crashtral follows these differences. Figure 18b shows the firewall of four vehicles. In the body-on-frame <span style="color: suv">SUV 3</span>, it intrudes early and stays deformed. In the crossover <span style="color: suv">SUV 1</span>, it intrudes later, peaks higher and partly springs back. In <span style="color: pickup">Pickup 1</span>, it first moves away from the occupant and only then intrudes. The toe pan, shown in Figure 18c, shortens by very different amounts: by about 100 mm in <span style="color: small">Small 1</span>, about 70 mm in <span style="color: suv">SUV 1</span> and less in the other two. In all four vehicles most of the shortening remains. Crashtral reproduces each of these curves closely. Over the 128 test simulations, it predicts the peak intrusion with an MAE of 2.1 mm for the steering column ($R^2 = 0.94$), 5.2 mm for the firewall ($R^2 = 0.98$) and 4.0 mm for the toe pan ($R^2 = 0.98$), as shown in Figure 18d–f.

Taken together, a single model trained jointly on eight vehicles predicts the quantities on which frontal-impact assessments are based to within a few millimeters or a fraction of a g. Section I.2 reports a similar study for the baselines.

![](images/144fa4165399b12bef4ff062befb7d00f094557822bbea431d4b13f056cf9c36.webp)

Figure 18: **Cabin intrusion: Crashtral follows vehicle-specific deformation.** (a) Intrusion of the cabin structure of <span style="color: pickup">Pickup 1</span> at 200 ms in the FE reference, with the three measured points: steering column, driver-side firewall and toe pan. The points lie inside the body and are shown in projection. (b, c) Firewall intrusion and toe pan shortening over time for one test simulation each of <span style="color: pickup">Pickup 1</span>, <span style="color: suv">SUV 1</span>, <span style="color: suv">SUV 3</span> and <span style="color: small">Small 1</span>; FE (solid) and Crashtral (dashed). (d–f) Predicted against FE peak values of the steering-column rearward displacement, firewall intrusion and toe pan shortening for the 128 test simulations. All displacements are measured relative to the occupant compartment, so the motion of the vehicle as a whole is removed.

# 8 Outlook

Crashtral provides the first evidence that crash behavior transfers between vehicle geometries, and the first demonstration that a single model can scale across geometries, materials, and sheet thicknesses. However, its development has just started. We continue to improve the model and to close the remaining gaps to industrial adoption. We see two main directions: model capabilities and simulation data, and they depend on each other. Richer data makes new capabilities learnable, and new capabilities make new data usable. We therefore develop them together.

#### Model capabilities.

Crashtral currently predicts the crash response for a fixed set of impact conditions. The first step is a more general representation of boundary conditions, so that a single model covers the range of load cases used in development and certification. On the input side, we will also improve the representation of material properties and explicitly model joint failure, since spot welds, adhesives, and other connectors often decide how a structure collapses. On the output side, Crashtral should go beyond the deformation field to the quantities engineers rely on, such as barrier forces and high-frequency sensor data like accelerations at standard sensor locations.

#### Simulation data.

These capabilities require a larger and more targeted body of simulations. We will scale data generation along three axes: (1) more high-resolution base geometries, since only these resolve the effects engineers are interested in; (2) more load cases, including those used in regulatory tests; and (3) more designs that exhibit failure of joints and materials. The last is especially important: a dataset of vehicles that all behave safely does not teach a model the cases that matter most in practice, namely designs with a flaw that has to be found and fixed.

#### Crashtral in the development process.

Crashtral is not meant to replace the crash simulation solver, but to change where and how often crash performance enters vehicle development. Today, a single full-vehicle crash simulation takes several hours on a compute cluster. Crash assessments are therefore run on relatively few design states and late enough that changes become expensive. A model that predicts the crash response in minutes makes crash behavior available in early concept phases. Engineers, or agents working alongside them, can then explore variations in geometry, sheet thickness, material grade and joining before the design is frozen. In practice, we expect Crashtral to be used first for screening: running large design studies, identifying the variants that meet intrusion and deceleration targets at the lowest mass, and passing only those on to full simulation and, eventually, physical testing, which remain the basis for validation and sign-off. In the longer run, the predicted deformation, forces and failure locations can be used as feedback rather than just a ranking. They show which load path collapses too early or which joint fails first, and so point an agent or engineer to a concrete design change.

# 9 Conclusion

We presented Crashtral, an open-weight foundation model for frontal full-vehicle crash simulation, built on more than 55,000 full-vehicle crash simulations of ten vehicle designs, with variations in geometry, material properties, sheet thickness, and mesh resolution. Large language models showed that pretraining pays off once models and data are scaled up. Our results provide the first evidence that crash simulation can follow the same path.

1.  **Transfer across vehicles emerges with scale.** Crash behavior learned on one vehicle helps on others: given enough capacity, a single model trained on multiple vehicles outperforms per-vehicle specialists, with the largest gains on vehicles with the fewest simulations. This motivates a larger and broader pretraining corpus.

2.  **Pretraining pays off in fine-tuning.** Pretraining makes new tasks cheaper: Crashtral adapts to new vehicles and finer meshes with far fewer simulations than training from scratch, and pretraining on more vehicles lowers this cost further. This matters most for high-resolution meshes, where generating enough simulations to train from scratch is prohibitive.

3.  **The Armadillo architecture keeps scaling affordable.** Crashtral’s accuracy per unit of compute keeps training manageable as the data grows, and its linear memory scaling lets it handle industry-scale meshes on a single multi-GPU server. Both the corpus and the mesh resolution can therefore grow without training or memory cost becoming prohibitive.

Together, these results form a recipe for bridging the gap to industry: a larger pretraining corpus improves the model, fine-tuning turns this into data-efficient adaptation, and the architecture keeps both affordable at industrial scale. In the long run, a model that evaluates designs in seconds rather than hours could change how crash performance enters vehicle development: engineers, and the agents working alongside them, could assess far more designs much earlier, leaving validated solvers and physical tests for the most promising ones. We release the model weights so that others can test and build on these results.

## Core contributors

Benjamin Holzschuh$^*$, Cristiana Diaconu$^*$, Yann Dreze$^*$, Louis Serrano$^*$, Maria Marchenko$^*$, Bernhard Stadlbauer$^*$, Quercus Hernández$^*$, Nathan Simpson, Léo Cotteleer, Colin Bonatti, Neil Ashton, Dominik Nuss, Johannes Brandstetter

## Contributors

Aaron Abentheuer, Abdelaziz Bounhar, Abhijeet Somani, Aditi Kabra, Adrian Valente, Adrien Petralia, Adrien Sadé, Alan Jeffares, Albert Jiang, Alberto Bietti, Aleksandr Timashov, Alexandre Cahill, Alexandre Gavaudan, Alexandre Laval, Alexandre Sablayrolles, Alexandros Sanchez Vassopoulos, Amelie Heliou, Amos You, André Jonasson, Andreas Fürst, Andrew Bai, Andrew Zhao, Andy Ehrenberg, Andy Lo, Angele Lenglemetz, Anmol Agarwal, Antonia Calvi, Antonio Tirone, Anupriya Singh, Arata Suzuki, Arjun Majumdar, Arthur Fournier, Artjom Joosen, Ash Kumar, Augustin Lombard, Avi Sooriyarachchi, Aylin Guliz Akkus, Aysenur Karaduman Utkur, Bachir Djermani, Baptiste Bout, Baptiste Rozière, Barna Pásztor, Baudouin De Monicault, Benjamin Tibi, Benno Stein, Bhargavi Bhaskar, Binbing Hou, Błażej Osiński, Boris van Breugel, Brennan Sprinkle, Camille Le Scao, Chaoran Yu, Charlotte Cronjäger, Chen-Yo Sun, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Corentin Barreau, Corentin Sautier, Cyprien Courtot, Daniel Lopes, Daniel Marczak, Darius Dabert, David Pohl, Dennis Just, Diba Hashemi, Dylan Rubini, Dzmitry Soupel, Elizaveta Demyanenko, Elliot Chane-Sane, Emilien Fugier, Emma Bou Hanna, Emmanuel Gottlob, Erik Aas, Etienne Duchesne, Etienne Goffinet, Fabian Paischer, Fabian Schlager, Faruk Ahmed, Federico Baldassarre, Félix Chrétien, Félix Rosseeuw, Filip Szatkowski, Filippo Vicentini, Florian Wiesner, Gabriel Mitchell, Gabrielle Berrada, Gaëtan Ecrepont, Gaspard Blanchet, Gaspard Donada Vidal, Gaurav Mahajan, Gauthier Guinet, Genevieve Hayes, George Christoglou, Georgii Novikov, Giada Pistilli, Gonzague de Carpentier, Graeme Nail, Guillaume Breton, Guillaume Kunsch, Guillaume Lample, Guillaume Martin, Guillaume Raille, Guillaume Richard, Guillem Simeon Miquel, Gunjan Dhanuka, Gunshi Gupta, Hamza Senhaji Rhazi, Han Zhou, Hédi Hadiji, Himanshu Jaju, Hope McGovern, Hubert de Parseval, Hugo Cisneros, Hugo Germain, Hugo Puflett, Hugo Thimonier, Hugo Venturini, Iliass Lasri, Ilyas Oulkadda, Iván Cuevas Salazar, Jacques Sun, Jade Hardouin, Jan Den Uijl, Jan Ludziejewski, Jason Rute, Jean de Becdelièvre, Jean-Malo Delignon, Jean Quentin, Jessica Chudnovsky, Jianchao Li, Jie Zhang, Joachim Studnia, Joep Barmentlo, John Harvill, Jonas Amar, Jonas Schweizer, Jonathan Roberts, Joséphine Delas, Josselin Somerville Roberts, Jules Depersin, Julia Jankowska, Julien Denize, Julien Tauran, Julien Verlaguet, Kartik Khandelwal, Kathleen Butler, Kelvin Ou, Keming Yi, Khyathi Chandu, Kilian Tep, Konstantin Mishchenko, Kriz Chan, Kush Jain, Larissa Laich, Laura Calem, Laurence Aitchison, Laurent Callot, Laurent Direr, Laurent Fainsin, Léonard Blier, Loic Chadoutaud, Loïck Chambon, Lorenzo Proietti, Louis Faucon, Louis Martin, Lu Li, Luc Boudier, Lucas Fernandes Martins, Lucas Mebille, Lucile Saulnier, Ludovic Ho Fuh, Luis Montero, Łukasz Borchmann, Maarten Buyl, Malik Hassan Raza, Manon Chossegros, Marcin Możejko, Margaret Jennings, Maria Cuder Vera, Martin Alexandre, Mathieu Poirée, Mathieu Schmitt, Mathilde Guillaumin, Mathis Felardos Saint Jean, Matthieu André, Matthieu Dinot, Matthieu Futeral, Mauro Comi, Max Mynter, Maxim Hugo Berman, Maxime Darrin, Maxime Louis, Maximilian Augustin, Maximilian Müller, Mehdi Bouaziz, Melina Jingting binti Laimon, Mert Unsal, Mia Chiquier, Michael Pilcer, Michał Pietruszka, Michał Zając, Mickaël Seznec, Mikhail Biriuchinskii, Miks Mikelsons, Minh-Quang Pham, Minwoo Kang, Mircea Lica, Morgane Rivière, Namit Katariya, Nathan Bout, Nathan Grinsztajn, Neeraj Aggarwal, Neil Mallinar, Nick Bührer, Nicolas Moreau, Nicolas Schuhl, Nicolò Lucchesi, Nikolay Nikolov, Ola Mysiak, Oliver Leicht, Olivier Bousquet, Olivier Koch, Parag Jain, Patricia Wang, Patrick von Platen, Patryk Saffer, Paul Jacob, Paul Teiletche, Paul Wambergue, Paula Kurylowicz, Pavankumar Reddy Muddireddy, Philippe Formont, Philippe Pinel, Philomène Chagniot, Pierre-André Savalle, Pierre Stock, Piotr Miłoś, Poojan Shah, Prateek Gupta, Pravesh Agrawal, Quentin Desreumaux, Quentin Selle, Quentin Torroba, Quentin Wargnier, Ram Ramrakhya, Randall Isenhour, Ranjit Parva, Raphaël Balouka, Raphael Rialland, Raul Perez Pelaez, Rémi Delacourt, Rishi Shah, Rob Romijnders, Rohan Shah, Rohin Arora, Romain Sauvestre, Roman Soletskyi, Ronan Riochet, Rosalie Millner, Ruben Ohlsson, Rupert Menneer, Sagar Vaze, Samira Zahidi, Samuel Barry, Samuel Belkadi, Samuel Humeau, Samuele Papa, Sanchit Gandhi, Sandeep Subramanian, Sandeep Suresh Cranganore, Sarthak Mittal, Saskia Marie Adaime, Sean Cha, Sebastian Kaltenbach, Shashwat Verma, Sherif Waly, Shrimai Prabhumoye, Siddhant Ramesh Waghjale, Siddharth Gandhi, Simon Lepage, Siva Reddy Goli, Soham Ghosh, Sophia Escheu, Sophie Marbach, Srijan Mishra, Stanislas Lange, Steve Hong, Sumukh Aithal, Szymon Antoniak, Tarun Kumar Vangani, Teddy Turquet, Teven Le Scao, Théo Cachet, Thibaut Lavril, Thomas Chabal, Thomas Coste, Thomas Defard, Thomas Foubert, Thomas Loux, Thomas Robert, Thomas Wang, Tim Dockhorn, Tim Lawson, Tim Wallis, Tobias Kronlachner, Tom Bewley, Tom Edwards, Tomas Hodan, Triantafyllos Afouras, Tuhin Das, Tyler Wang, Udit Saxena, Ulrick Blé, Umar Jamil, Umberto Tomasini, Valentin Macé, Van Phung, Vedant Gurav, Vibha Masti, Victor Jouault, Victor Letzelter, Victor Paltz, Victor Poucheret, Vincent Maladière, Vincent Pfister, Virgile Richard, Vladislav Bataev, Wassim Bouaziz, Wen Ding Li, Will Flanagan, William Havard, William Marshall, Witold Jędrzejewski, Xing Han Lu, Xinghui Li, Xingran Guo, Xinyu Yang, Xuanyu Zhang, Yann Viegas, Yannic Neuhaus, Yassine El Ouahidi, Yassine Turki, Yassir Bendou, Yeajin Ahn, Yessin Moakher, Yi He, Yihan Wang, Yimu Pan, Yuying Zhu, Yves Martin, Zaccharie Ramzi, Zhenlin Xu, Zsófia Csákány

## Acknowledgements

The authors gratefully acknowledge Tata Consultancy Services (TCS Ltd.) for providing the LS-DYNA full-vehicle crash simulation data used in this study.

# A Additional Model Details

## A.1 Training objective

Displacements grow by orders of magnitude over a crash, so we express node quantities in per-frame normalized units: a displacement $u$ at time $\tau$ becomes $(u-\mu_\tau)/s_\tau$, where $\mu_\tau\in\mathbb{R}^3$ is the mean displacement over the training set at time $\tau$ and $s_\tau$ its scale. Below, $u$ denotes the normalized ground truth and $\hat u$ the prediction of Eq. (3). The loss has five terms, three on nodes and two on elements: $$\begin{equation}
  \mathcal{L} = \mathcal{L}_\mathrm{disp}
  + \lambda_\mathrm{res}\,\mathcal{L}_\mathrm{res}
  + \lambda_\mathrm{edge}\,\mathcal{L}_\mathrm{edge}
  + \lambda_\mathrm{VM}\,\mathcal{L}_\mathrm{VM}
  + \lambda_\mathrm{PS}\,\mathcal{L}_\mathrm{PS}.
\end{equation}$$

#### Displacement.

$\mathcal{L}_\mathrm{disp} = \mathrm{MSE}(\hat u, u)$, averaged over the nodes of the vehicle.

#### Residual loss.

In Eq. (3), the rigid and the non-rigid terms could trade motion freely, so $\mathcal{L}_\mathrm{disp}$ alone does not fix what each one represents. Let $r$ be the best rigid fit of the true displacement on every patch (a Kabsch fit \[45\]), blended onto the nodes in the same way as $u_\mathrm{rigid}$. The deformation terms are trained to reproduce the remainder: $$\begin{equation}
  \mathcal{L}_\mathrm{res} = \mathrm{MSE}\big(u_\mathrm{quad} + 0.1\,h,\; u - r\big).
\end{equation}$$ The part and patch rigid heads have no loss of their own; they learn through the terms on the full prediction $\hat u$.

#### Edge loss.

A per-node error is blind to roughness: two predictions with the same MSE can differ in how much their error varies between neighboring nodes. $\mathcal{L}_\mathrm{edge}$ penalizes the error in the relative displacement of every pair of nodes that share an element, $$\begin{equation}
  \mathcal{L}_\mathrm{edge} = \frac{1}{|\mathcal{E}|}\sum_{(i,j)\in\mathcal{E}}
  \big\lVert (\hat u_i - \hat u_j) - (u_i - u_j) \big\rVert^2 ,
\end{equation}$$ that is, the error in the local deformation of the mesh. It applies everywhere on the mesh, including across patch boundaries.

#### Element losses.

$\mathcal{L}_\mathrm{VM}$ and $\mathcal{L}_\mathrm{PS}$ are the MSEs of the predicted von Mises stress and plastic strain, averaged over the deformable shell elements still present at $\tau$. Von Mises stress is standardized. Plastic strain is zero on most elements and large on a few in the crush zone, so we compress its tail with $\operatorname{asinh}(\varepsilon^p/10^{-3})$ before standardizing.

#### Weights.

We use $\lambda_\mathrm{res}=1$, $\lambda_\mathrm{edge}=30$, $\lambda_\mathrm{VM}=0.036$ and $\lambda_\mathrm{PS}=0.054$. The element weights were chosen so that each element term contributes, on average, about as much to the loss as the displacement term.

## A.2 Geodesic patching

Each part is patched independently. We work on its element adjacency graph $G=(V,E)$: one vertex per element, and an edge between two elements that share a facet, an edge for shells and a face for solids. The edge length is the distance from the first element’s centroid to the midpoint of the shared facet plus the distance from there to the second element’s centroid, so shortest paths $d(\cdot,\cdot)$ approximate geodesic distances along the surface. The patch size is $K=128$ and we try $m=3$ pole pairs per cut. Ties are broken by element index, so the result is deterministic.

Algorithm 1 gives the pseudocode. In <span class="smallcaps">Split</span>, the first pole is the element farthest from an element with the fewest neighbors, typically on the region’s boundary; each further pole is the element farthest from all poles tried so far. Elements are ranked by $d(p,\cdot) - d(q,\cdot)$, and the first $n = \mathrm{round}\big(|R|\,\lfloor L/2\rfloor/L\big)$ form side $A$, with $L = \lceil |R|/K\rceil$, so that one side holds a whole number of patches. The shortest cut is the one crossing the fewest graph edges. Merging joins adjacent patches with the longest shared boundary first. Since every region in $\mathcal{S}$ is connected and merging only joins adjacent patches, every patch is contiguous on the surface.

Within each patch, elements are ordered by a nearest-neighbor walk: it starts at the element whose centroid comes first on a Hilbert curve and repeatedly moves to the closest element not yet visited, measured by shortest paths inside the patch. Consecutive elements are therefore close along the surface, although they do not need to share a face.

element graph $G$ of one part, patch size $K$, pole pairs $m$ $\mathcal{S} \gets$ connected components of $G$; $\mathcal{P} \gets \emptyset$ take a region $R$ from $\mathcal{S}$ add $R$ to $\mathcal{P}$ add to $\mathcal{S}$ merge adjacent patches in $\mathcal{P}$ while they hold at most $K$ elements $\mathcal{P}$ $n \gets$ size of one side, a whole number of patches $p \gets$ an element far from all poles tried so far $q \gets$ the element farthest from $p$ $A \gets$ the $n$ elements closest to $p$ relative to $q$; $B \gets R \setminus A$ $\mathcal{C}_j \gets$ connected components of $A$ and of $B$ $\mathcal{C}_j$ the $\mathcal{C}_j$ with the fewest pieces, then the shortest cut

# B Connectors

Connectors constrain the movement of nodes and elements relative to each other. There is a wide variety of different types, such as spot welds, seam welds, bolts, adhesive beads, joints, springs and rigid links. Together, they define how load travels across parts and which parts stay together and which separate. Each type of connector has its own parameterization and properties and defines a unique relationship between the nodes or elements it connects. Vehicle designs can contain a large number of connectors and the types of connectors used can vary across different vehicles. For example, only 3 out of the 10 vehicles we consider have adhesive beads. To process connectors in a machine learning model, we need to specify the type of relationship between nodes or elements and the properties of the connector. In the Armadillo architecture, connectors are represented by tokens.

## B.1 Types of connectors and their properties

We distinguish six kinds of connectors. An overview of the connectors in <span style="color: suv">SUV 1</span> is shown in Fig. 20. Every connector is described by the nodes it connects and by three basic properties: its *span*, the largest distance between any two of these nodes; the number of nodes; and the number of parts it connects. Depending on the kind, further physical properties are added.

- **Rigid links** force a group of nodes, possibly from several parts, to move together as one rigid body, e.g. at mounting points. A link can tie many nodes and needs no material description, so only the basic properties are used.

- **Weld elements** are spot welds modeled as a short beam element or a small solid element between the sheets, with their own material. Car bodies often join three or four overlapping sheets at one point, for example the outer panel, a reinforcement and the inner panel of a pillar. One weld then goes through all of them and consists of several beams (or solids) that share nodes. These are merged into a single connector, since physically they form one weld. Properties: the weld diameter, whether it is a beam or a solid, and its material: Young’s modulus, Poisson’s ratio, yield stress, the slope of the stress–strain curve after yield.

- **Bolts**, which are modeled as chains of deformable steel beams, become connectors of the same kind with the same properties, i.e. each bolt is described as a beam weld would be. Like all connector properties, the bolt’s yield stress is read from each simulation’s own solver input, so a bolt strength that varies across simulations is seen by the model.

- **Adhesive bonds** are beads of glue between two panels, modeled as a layer of solid elements. A bead can run for a meter or more, so we cut it into segments of at most 100 mm, each a separate connector, so that each describes a short stretch of seam. Properties: the glue’s material (as for weld elements), the thickness of the glue layer between the two panels, and the bonded area, i.e. the total glue surface attached to the panels.

- **Joints** connect components so that they can move relative to each other in some directions but not in others. Our vehicles contain four types: revolute (rotation about one axis, like a hinge), spherical (rotation in all directions, like a ball joint), cylindrical (rotation about one axis plus sliding along it) and translational (sliding along one axis). A joint is described by its number of free translations and free rotations: 0 and 1 for revolute, 0 and 3 for spherical, 1 and 1 for cylindrical, 1 and 0 for translational.

- **Springs and dampers** resist relative motion between two points, e.g. in the engine mounts. Properties: the stiffness (or, for a damper, the damping coefficient), the direction in which the element acts, whether it resists translation or rotation, and for elasto-plastic springs the rotational stiffness and the force at which the spring yields.

| \# | Property | Meaning | Used by |
|---:|:---|:---|:---|
| 0 | Span | largest distance between two of its nodes | all |
| 1 | Size | number of nodes it connects | all |
| 2 | Parts | number of parts it connects | all |
| 3–4 | Elasticity | Young’s modulus, Poisson’s ratio | welds, bonds |
| 5–6 | Plasticity | yield stress, slope after yield | welds, bonds |
| 7 | Peak stress | maximum of the stress–strain curve | bonds |
| 8–9 | Weld shape | diameter; beam or solid | welds |
| 10–11 | Glue layer | thickness, bonded area | bonds |
| 12–13 | Freedom | free translations, free rotations | joints |
| 14–17 | Spring law | stiffness, rotational stiffness, yield force; translation or rotation | springs |
| 18–21 | Action | direction (3), damping | springs, dampers |

Table 1: The 22 connector properties. Properties that do not apply to a connector, or are missing from its solver input, are marked as unset.

Joints and springs are usually not attached to the sheet metal directly. In crash models they typically connect rigid components, such as an engine or a rigid mounting bracket, or standalone nodes that only define a rigid connection or a lumped mass; these are tied to the deformable structure through further rigid connections. Our mesh contains only the deformable structure whose motion we predict, so the end points of a joint or spring often do not lie on it, and on their own they would not tell the model which parts the connector holds together. We therefore also count the nodes that move rigidly with its end points as part of the connector, all such nodes within 50 mm or the eight nearest if none are that close. These reach the actual structure the joint or spring connects.

#### Connectors and the mesh.

Connectors enter the solver input in two forms. Weld elements, bolts, adhesive bonds and springs are elements of the mesh, while rigid links, constraint spot welds and joints are constraints defined between existing nodes and have no elements. We represent all of them the same way, as connectors, and remove the connector elements from the mesh. This has two reasons. First, connectors describe how parts are joined rather than the structure itself: their elements are tiny or degenerate (beams a few millimeters long, single solids) and their behavior is set by a few parameters, which the properties above describe far better than the elements’ geometry. Second, keeping them would describe each connector twice, once through the mesh and once as a connector. Nodes that belong only to removed connector elements are no longer part of the predicted mesh and do not count in the loss; nodes shared with a sheet, such as the end of a weld beam merged into its sheet, stay. A vehicle has about 6,000 to 15,000 connectors, for example 10,192 on <span style="color: pickup">Pickup 1</span> and 6,336 on <span style="color: suv">SUV 2</span>.

### B.1.1 Connector token embeddings

Each connector is turned into one token in three steps (Figure 19a): we embed the points where it attaches to the structure, pool these into one vector, and combine it with the connector’s own properties.

#### Attachment points.

A connector attaches to the structure at a few points, its *members*. For a weld or an adhesive bond, these are the points where it meets each sheet it holds; for a joint, the points that define its axes; for the other kinds, the nodes it connects. Each member is described by the 20 features in Table 2: where it lies relative to the connector, what the sheet it sits on looks like (its orientation, thickness and material), and how it is attached. A small MLP maps these features to a 64-dimensional vector, to which we add a learned embedding of the member’s role: generic, one of the six points that define a joint, or the attachment point of a weld or bond.

#### Pooling.

A connector can have two members (a spot weld between two sheets) or many (a rigid link holding a bracket). To get a vector of fixed size, we take the mean and the maximum over the member vectors and concatenate them. Attachment points that are not attached to any sheet in the mesh are left out.

#### Combining with the connector’s properties.

The pooled vector is concatenated with the connector’s 22 properties (Table 1) and their presence flags, and an MLP maps the result to a 256-dimensional token. We add a learned embedding of the connector’s kind and the simulation’s conditioning, which also enters the rest of the model.

The token stores no absolute position. Where a connector is enters only through the members’ offsets from its center and, during attention, through relative position encodings between the connector and the patches.

| \# | Feature | Meaning |
|---:|:---|:---|
| 0–2 | Offset | position relative to the connector’s center |
| 3 | Barrier distance | distance to the barrier |
| 4–7 | Host normal | orientation of the host sheet (3), and whether it is known |
| 8–15 | Host material | thickness, Young’s modulus, yield stress and density of the host part, each with a flag whether it is known |
| 16 | Gap | distance between the member and its host sheet, relative to the sheet’s thickness |
| 17 | Attached | whether the member is attached to a sheet in the mesh |
| 18 | Middle sheet | whether the host is the middle sheet of a three-sheet weld stack |
| 19 | Solver tie | whether the attachment comes from a tie constraint in the solver input |

Table 2: The 20 features of each attachment point (member) of a connector. The *host* is the sheet the member sits on.

### B.1.2 Cross-attention with connector tokens

Connector tokens are kept out of the patch self-attention sequence, so adding them does not lengthen the sequence the trunk attends over. Instead, connectors and patches exchange information through cross-attention at two points in the trunk: once before the first patch self-attention block, and once partway through, after 10 of the 18 blocks of the L model. Each exchange has two stages (Figure 19b):

- *Local.* Each connector first attends to the patches that contain the nodes it connects, so that it sees the state of the structure it holds together. Each of these patches then attends to its connectors, so that it learns how it is attached to the rest of the vehicle.

- *Vehicle-wide.* Each connector then attends to all patch and connector tokens of the vehicle at once, which lets distant connectors and parts that are loaded together inform each other. Positions enter through rotary position encodings with wavelengths from about 25 mm to 10 m. Finally, every patch attends to all updated connectors.

Connector tokens are 256-dimensional with 4 attention heads; for the exchange, patch tokens are projected to this width and their update is projected back. Each update to a patch token is scaled by a learned scalar, initialized at 0.1. The output layers of the vehicle-wide stage are initialized to zero, so at the start of training it leaves the tokens unchanged.

#### Element readout.

A patch summarizes over a hundred elements, too coarse to resolve the stress concentration around a single weld. In the decoder, each element therefore also reads directly from nearby connectors (Figure 19c). An element is linked to at most the two connectors nearest to its centroid that have a node within 30 mm of it in the undeformed mesh, and reads them with cross-attention, again scaled by a learned scalar. The read uses the connector tokens after the second exchange and happens before the element head, so it informs the predicted stress and plastic strain; since element features are also passed on to the nodes, it informs the predicted node displacement as well. The rigid and polynomial motion of parts and patches is decoded from the patch tokens alone.

![](images/673cbc77606ca3a9513f193b7197dc6d16a0b17dfc54a8aa35e70beb57e5a665.webp)

Figure 19: **Connectors are encoded as tokens that exchange information with the patches and are read by nearby elements.** (a) A spring with one node in patch A and one in patch B. Its token pools embeddings of its attachment points and combines them with the spring’s kind and physical properties. (b) In each exchange, a connector first attends only to the patches containing the nodes it connects, and these patches attend back to it (local). Then each connector attends to all patch and connector tokens, and each patch attends to all updated connectors (vehicle-wide). The exchange runs before the first patch self-attention block and again partway through the trunk. (c) Each element reads from at most two connectors within 30 mm of its centroid in the undeformed mesh.

![](images/2ba72666ce336ad3405dc6d7b029bbfdc554236b5c35c15651837a5520064557.webp)

Figure 20: The six connector kinds on <span style="color: suv">SUV 1</span>, with one example of each shown close up. (1) *Rigid links* make a group of nodes move as one rigid body, for example at mounts and lumped masses. (2) *Constraint spot welds* tie overlapping sheets together at a point, without elements of their own. (3) *Weld elements* are spot and seam welds modeled with beam or solid elements, so they can deform and fail. (4) *Joints* let components rotate or slide relative to each other in some directions only, e.g. revolute and spherical joints. (5) *Springs and dampers* resist relative motion, e.g. in suspension springs, shock absorbers and elastic mounts. (6) *Adhesive bonds* are beads of structural glue along seams between panels.

# C Additional Dataset Specifications

## C.1 Dataset Statistics

| Vehicle | Simulations | Nodes | Core-h/sim | Core-h |
|:---|---:|---:|---:|---:|
| <span style="color: pickup">Pickup 1</span> | 11,871 | 965,431 | 112 | $1.3\times10^6$ |
| <span style="color: pickup">Pickup 2</span> | 3,517 | 736,265 | 95 | $3.3\times10^5$ |
| <span style="color: pickup">Pickup 3</span> | 3,213 | 2,691,542 | 377 | $1.2\times10^6$ |
| <span style="color: suv">SUV 1</span> | 10,776 | 1,993,391 | 205 | $2.2\times10^6$ |
| <span style="color: suv">SUV 2</span> | 7,787 | 1,147,236 | 174 | $1.4\times10^6$ |
| <span style="color: suv">SUV 3</span> | 2,780 | 727,024 | 86 | $2.4\times10^5$ |
| <span style="color: large">Large 1</span> | 2,527 | 2,265,126 | 647 | $1.6\times10^6$ |
| <span style="color: large">Large 2</span> | 1,487 | 924,035 | 213 | $3.2\times10^5$ |
| <span style="color: large">Large 2</span>, fine mesh | 303 | 11,558,022 | 7,600 | $2.3\times10^6$ |
| <span style="color: small">Small 1</span> | 9,079 | 1,471,210 | 70 | $6.4\times10^5$ |
| <span style="color: small">Small 2</span> | 1,709 | 1,116,067 | 272 | $4.6\times10^5$ |
| Total | 55,049 | $7.3\times10^5$–$1.2\times10^7$ | 219 | $1.2\times10^7$ |

Table 3: Dataset by base vehicle: accepted simulations, nodes of the base model, and measured cost (CPU core-hours, from the solver logs of sampled accepted runs).

## C.2 Geometry Design Variations

- **Geometry.** Five smooth morphing axes change the front overhang, the wheelbase, the width, the cabin height and the rear overhang, see Fig. 6 and Fig. 6. Each axis $i$ has a fixed displacement field $\boldsymbol{\phi}_i$, and a design $\boldsymbol{\theta}$ moves every node $\mathbf{x}$ by $\mathbf{u}(\mathbf{x}) = \sum_i \theta_i\, \boldsymbol{\phi}_i(\mathbf{x})$. The fields stretch, translate or offset regions of the vehicle and blend to zero with a $C^2$ smoothstep, so the morphed mesh has no kinks. The weights depend only on the position, so coincident nodes of a joint always move together. Wheel rotation centers and accelerometer nodes move with the same field. A mesh-quality gate rejects designs whose morph degrades the mesh, see Section C.3 for details.

- **Thickness.** We define six zones of interest, placed on parts of the front-crash load path and shown in Fig. 6. For each zone, we scale the section thickness by a factor; in the <span style="color: large">Large 2</span> dataset, the bounds range from $0.5$–$1.875$ for the front rails to $0.8125$–$1.375$ for the rest of the body.

- **Material.** We define groups of structural materials within each car, typically representing various steel grades. For each group, we apply a scaling factor between $0.625$ and $1.5$ to the material’s yield curve. Failure and strain-rate parameters are not varied.

## C.3 Mesh-Quality Gate

A quality gate checks every morphed mesh before it is solved. It compares every morphed element with its baseline element, see Table 4: edge length, aspect ratio, warp and corner angles for shells, edge length and scaled Jacobian for solids. An element fails only if it breaks an absolute limit *and* is clearly worse than its baseline, so that poor elements of the stock mesh do not reject a design.

| Elements | Criterion | Absolute limit | Relative to baseline |
|:---|:---|:---|:--:|
| Shells | Minimum edge length | $<3$ mm | $<0.85\times$ baseline |
|  | Aspect ratio | $>8$ | $>1.25\times$ baseline |
|  | Warp | $>35^\circ$ | $>$ baseline $+\,12^\circ$ |
|  | Corner angle | outside $[28^\circ, 152^\circ]$ | beyond baseline by $10^\circ$ |
| Solids | Minimum edge length | $<2$ mm | $<0.8\times$ baseline |
|  | Scaled Jacobian | $<0.2$ (or $<0$) | $<$ baseline $-\,0.2$ |

Table 4: Mesh-quality gate of the <span style="color: large">Large 2</span> dataset. An element fails when it breaks the absolute limit *and* the limit relative to its baseline element. A design is rejected when a part has at least five failing elements and more than $0.5\,\%$ of its elements fail, or when a solid that was valid in the baseline becomes inverted. The refined <span style="color: large">Large 2</span> meshes scale the absolute length limits by the ratio of the median shell edges.

## C.4 Mesh Refinement

The mesh resolution is a fidelity axis of its own: a model trained on coarse meshes should transfer to the finer meshes used in industry, and a pair of meshes for the same design shows how much of the response depends on the discretization. We do not remesh the vehicles from their CAD geometry, which is not public. Instead, we refine the existing model, so that the fine mesh keeps the parts, connections and design edits of the coarse one: the dataset’s morph, thickness and material edits apply unchanged, and each refined sample has a twin with the same design values on the coarse mesh. We take the <span style="color: large">Large 2</span> as an example: we build the refined model from the base model of the standard <span style="color: large">Large 2</span> dataset ($9.2\times10^5$ nodes), following earlier 10-million-element full-vehicle models \[50\]. The transformation has four steps.

1.  **Shell split.** Two passes split every shell into four, so each shell becomes 16 and the median edge drops from about 11 mm to about 3 mm. New nodes lie on curved edges that follow the surface, and no source node moves. The model grows to $1.16\times10^7$ nodes.

2.  **Coarse set.** The soft plastic parts of the front end and of the HVAC unit (radiator, fan housings, fascia, …), and every shell region connected to them or to a solid, keep the source mesh. In a first refined model without this coarse set, the baseline and 7 of 8 pilots stopped at 29–50 ms with very fast nodes in these parts. Solids are not split either.

3.  **Spot welds.** A weld of the source model ties one node of each sheet. After the split, each weld end is a rigid patch of the weld node and its new neighbors, which covers about $80\,\%$ of the area that the source node represented.

4.  **Windshield and controls.** The windshield becomes one laminated glass–PVB composite part, where a failed ply switches off and the element is deleted only when all plies fail. The time step is reduced from $6.3\times10^{-7}$ to $1.8\times10^{-7}$ s for the smaller elements, and the mesh-quality gate scales its absolute length limits by the ratio of the median shell edges.

The twins on the base mesh still differ in more than the mesh: the windshield, and a 150 ms end time instead of 200 ms.

#### Comparison of the two meshes.

Figure 21 compares the two meshes for the design closest to the nominal Large 2. The global response hardly changes: the kinetic and internal energy histories of the two meshes almost coincide. Over the 33 designs solved on both meshes, the internal energy at 100 ms correlates with $r=0.87$ and differs by $-0.3\,\%$ in the median, and the time to lose $95\,\%$ of the kinetic energy correlates with $r=0.98$ and is $5.4\,\%$ later on the refined mesh. The local response changes: the standard elements span a fold of the front rail with two or three elements and smear its strain, while the refined mesh resolves the fold radius. The peak plastic strain in the rail rises from 0.8–1.3 to 2.2–2.6. On the mid-surface the strain levels of the two meshes are similar, so the refinement mainly resolves the bending strain at the shell surfaces.

![](images/adf01468c77af8a5ca65e99d52a17c55f4886d646ac7b94d7f844dd8c34ce0ca.webp)

Figure 21: Standard (0.92M nodes) and refined (11.6M nodes) <span style="color: large">Large 2</span> meshes for the same design, the one closest to the nominal <span style="color: large">Large 2</span>. (a) Kinetic (solid) and internal (dashed) energy. (b) One fold of the left inner front rail at 150 ms, in a 220 mm window centered on the same material point, colored by the effective plastic strain (maximum over the integration points); the element sizes are those in the fold.

## C.5 Comparison with LS-DYNA

The base models were developed for LS-DYNA and converted to OpenRadioss (Sec. 4), and the conversion does not guarantee identical results. To measure what it changes, an external engineering partner simulated two of the base models, the <span style="color: suv">SUV 1</span> and the <span style="color: pickup">Pickup 1</span>, in LS-DYNA under the same load case, a full frontal impact into a rigid wall at 35 mph. We compare the global energies and the rigid-wall force–displacement characteristic of the two base designs (Fig. 22 and Fig. 23). We rate the agreement with ISO/TS 18571.

#### Global energies.

The kinetic and internal energy histories agree closely, with ISO/TS 18571 ratings of 0.97–0.98 (“excellent”) for both vehicles. The largest difference in the energy split is contact friction, 19.4 vs 14.2 kJ on the <span style="color: suv">SUV 1</span>.

#### Force–displacement.

Peak force and stroke agree within 1 % on the <span style="color: suv">SUV 1</span> (1141 vs 1133 kN, 819 vs 814 mm), and the stroke of the <span style="color: pickup">Pickup 1</span> within 1 % (702 vs 707 mm). The full curves agree less closely, with ISO/TS 18571 ratings of 0.88 (“good”) on the <span style="color: suv">SUV 1</span> and 0.78 (“fair”) on the <span style="color: pickup">Pickup 1</span>.

![](images/cdf3f15001c7c611570161d9070f9dc7542559c87e8c193be06d311d4374d642.webp)

Figure 22: Global energy of the base (a) <span style="color: suv">SUV 1</span> and (b) <span style="color: pickup">Pickup 1</span> in OpenRadioss (orange) and LS-DYNA (gray): kinetic (solid), internal (dashed), contact (dotted) and total (dash-dotted) energy.

![](images/1eeba0fb88bd8dc6398f505ee0373a7861cdda6cf2c406cdeb0c8f0cd6c01dab.webp)

Figure 23: Rigid-wall force against vehicle displacement for the base (a) <span style="color: suv">SUV 1</span> and (b) <span style="color: pickup">Pickup 1</span> in OpenRadioss (orange) and LS-DYNA (gray).

## C.6 Data Limitations

#### Limitations of the data.

Scale alone does not make the data representative of industrial practice. The main gaps are:

- **Older and simpler vehicles.** The base models are public models of vehicles from model years 1996 to 2020, most of them more than ten years old. They are coarser than production models, some lack an interior, none includes occupant models, and their connections are simplified.

- **Simplified materials.** Most sheet-metal parts are modeled as rate-independent and without stress-state-dependent fracture criteria. All parts start stress-free: residual stresses, local thinning and work hardening from stamping and other forming steps are not modeled.

- **No electric vehicles.** The bodies are mostly steel structures of combustion-engine vehicles. No model contains a battery pack, so loads on a battery case are not covered.

- **Variants are not validated individually.** The base models were validated for specific crash conditions; we morph and rescale them, apply numerical repairs, and assume that the validation carries over. Some repairs, such as added failure thresholds or removed foams, change the physical response.

- **A single load case.** All simulations are frontal impacts into a rigid wall at 35 mph. Offset, oblique, side, rear, pole and vehicle-to-vehicle impacts, which rating programs also test, are not covered.

- **Narrow variations.** Geometry varies only through bounded morphs of the same mesh, thickness and yield strength only through a few group-wise factors, and joints only for some vehicles; failure and strain-rate parameters are never varied.

- **Open-source solver.** The LS-DYNA models are converted to OpenRadioss. We compare the two solvers for only two base models, see Sec. C.5, and not for the design variants.

# D Architecture and training details

|                                       |     S |    M |     L |
|:--------------------------------------|------:|-----:|------:|
| Parameters (total)                    |   29M | 358M | 1.48B |
| of which trunk                        | 10.9M | 143M |  921M |
| *Trunk*                               |       |      |       |
| Width                                 |   256 | 1024 |  2048 |
| Blocks                                |    12 |   11 |    18 |
| Attention heads (dimension 64)        |     4 |   16 |    32 |
| Second connector exchange after block |     6 |    6 |    10 |
| Activation checkpointing              |    no |   no |   yes |
| *Other components*                    |       |      |       |
| Part-stream blocks (trunk width)      |     5 |    5 |     5 |
| Element embedding width               |   128 |  256 |   256 |
| Separate shell / solid embeddings     |    no |  yes |   yes |
| Elements per patch (max.)             |   128 |  128 |   128 |

Table 5: Model sizes. All three models use the same architecture and differ only in the settings below. One connector exchange always runs before the trunk; the second runs after the trunk block listed. Parameter counts include all weights of the exported model.

#### Training.

All models are trained jointly on the eight vehicles for 12 epochs, where one epoch is one pass over all pairs of training simulation and query time (Table 6). Training runs on 64 GPUs with one sample per GPU, giving a global batch of 64. Each GPU draws the vehicle of its sample independently, with probability proportional to that vehicle’s number of training samples, so a batch usually mixes vehicles and every vehicle is visited for the same number of epochs in expectation. Query times lie on a 5 ms grid.

Displacements are normalized per time step: we subtract a mean trajectory and divide by a per-step scale, both pooled over all training simulations. Von Mises stress is standardized with pooled statistics; plastic strain is first transformed with $\operatorname{asinh}(\varepsilon_p / 10^{-3})$ and then standardized. All loss terms are mean squared errors in normalized units. The loss sums five terms:

- the displacement loss (weight 1);

- the residual loss (weight 1), on the displacement left after subtracting a per-patch rigid fit of the target;

- the edge loss (weight 30), on the relative displacement of every pair of nodes that share an element;

- the von Mises stress and plastic strain losses (weights 0.036 and 0.054).

We augment the data by mirroring each vehicle about its longitudinal plane with probability 0.5 and by a random yaw rotation of up to $\pm2^\circ$. Each 12-epoch model continues from a 6-epoch checkpoint of a constant-learning-rate run and then performs the decay phase. Model weights, optimizer and scheduler state, and data-loader state are all restored, so this is identical to a single warmup–stable–decay run.

|  |  |
|:---|:---|
| *Data* |  |
| Training simulations | 39,824 (8 vehicles) |
| Query times | 24–40 per simulation on a 5 ms grid (120–200 ms) |
| Samples per epoch | 1,309,068 (simulation $\times$ query time) |
| Augmentation | mirroring ($p = 0.5$), yaw rotation $\pm2^\circ$ |
| *Optimization* |  |
| Epochs / updates | 12 / 245,460 |
| Batch size | 64 (global; 1 sample on each of 64 GPUs) |
| Matrix parameters | Muon with Nesterov momentum 0.95, 5 Newton–Schulz steps and weight decay 0.05; learning rate scaled to match the AdamW update RMS |
| Muon learning rate | S: $2.25\times10^{-3}$, M: $7.5\times10^{-4}$, L: $5\times10^{-4}$ |
| Other parameters | AdamW, learning rate $3\times10^{-4}$, $\beta = (0.9, 0.999)$; weight decay 0.05 on embedding and output-head matrices, 0 on biases and normalization parameters |
| Learning-rate schedule | warmup–stable–decay: linear warmup from 1% over 30 steps, constant phase, cosine decay to 10% over the last 50% of updates |
| Gradient clipping | global norm 1.0 |
| Precision and parallelism | bf16 mixed precision, fully sharded data parallel |
| *Loss weights (MSE, normalized units)* |  |
| Displacement | 1 |
| Residual | 1 |
| Edge | 30 |
| Von Mises stress | 0.036 |
| Plastic strain | 0.054 |

Table 6: Training hyperparameters, shared by all model sizes unless stated otherwise.

# E Ablations

In this appendix, we ablate the components of Crashtral one at a time, retraining the M model on the <span style="color: pickup">Pickup 1</span> car for four epochs. We report the reduction in test error achieved by the full model over each ablation, so positive values favor the full model. Two patterns emerge: geodesic patching, the edge loss and the rigid-body bias mainly improve the kinematics, especially local deformation, whereas the element losses are what make stress and strain predictable. The LIIF decoder improves all quantities, most of all the fine-scale fields. Replacing our encoder and decoder with AB-UPT’s trades a small loss in displacement for markedly better stress and strain.

#### Patching.

Geodesic patches are contiguous on the surface by construction, whereas only 46% of SFC patches cut along a Hilbert curve within each part are. At the same token count and cost, geodesic patching lowers the displacement and deformation errors by 4.8% and 5.0%, and leaves stress and strain unaffected.

#### Encoder and decoder.

We replace our patch encoder and LIIF decoder with an AB-UPT-style encoder \[1\] and decoder that use single elements as tokens, at matched training FLOPs in an otherwise identical model. At inference, AB-UPT decodes each of the 0.9 million elements as its own token, so each frame costs 56 times our FLOPs and takes 6.7 times longer on one H200 GPU. It is also less accurate in displacement, where our error is 5.0% lower; local deformation is nearly unchanged (1.4%). Element tokens help only on stress and strain, whose fine-scale structure, plastic hot spots in particular, they resolve directly: our plastic-strain and von Mises errors are 29% and 8% higher. Our LIIF decoder recovers much of this detail at a small fraction of AB-UPT’s inference cost: it closes about half of the stress and strain gap between a linear decoder and AB-UPT.

#### LIIF decoder.

LIIF lets each element read the tokens of neighboring patches, not only its own; without it, elements are decoded by the linear patch-to-element map alone. LIIF comes at a cost, since removing it shortens the training step by 33%, but it improves every quantity, with the largest gains on the fine-scale fields: it lowers the plastic-strain error by 19%, deformation by 17%, von Mises stress by 8% and displacement by 2.4%.

#### Element losses.

Supervising stress and strain comes at almost no cost to the kinematics. Without the von Mises and plastic-strain losses, the model cannot predict these fields (errors $4\times$ higher), while the displacement error changes by only 1.3%, within seed-to-seed variation, and the deformation error is even 2% lower.

#### Edge loss.

The edge loss lowers the deformation error by 34%; its effect on displacement (0.9%) is within seed-to-seed variation, and stress and strain change by less than 3%.

#### Rigid-body motion.

Removing the rigid-body inductive bias (part and patch rigid motions, the quadratic patch field and the residual loss), so that the node head predicts displacements directly, leaves the displacement error within seed-to-seed variation (0.7%). Its benefit lies in the local fields: with it, the deformation and plastic-strain errors are 50% and 3% lower.

![](images/8e8579f769debbf9918eb04a7a26c7e6484df42818b0b02eb21a0c83fe89d21a.webp)

Figure 24: Ablations of Crashtral on <span style="color: pickup">Pickup 1</span>. Each bar compares the full model with a model in which one component is removed or replaced; all are of size M and trained for four epochs with one seed. The bar shows <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>100</mn><mspace width="0.167em"></mspace><mo stretchy="false" form="prefix">(</mo><mn>1</mn><mo>−</mo><msub><mi>e</mi><mrow><mi mathvariant="normal">f</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow></msub><mi>/</mi><msub><mi>e</mi><mrow><mi mathvariant="normal">a</mi><mi mathvariant="normal">b</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi></mrow></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">100\,(1 - e_\mathrm{full}/e_\mathrm{ablation})</annotation></semantics></math>, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>e</mi><annotation encoding="application/x-tex">e</annotation></semantics></math> is the test error over 1,845 crashes; positive values indicate lower error for the full model. Displacement, plastic strain and von Mises stress use the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error; deformation is the RMS of the local error, a node’s displacement error minus the mean error of its mesh neighbors. AB-UPT replaces our tokenizer and decoder with those of AB-UPT at matched training FLOPs. Error bars show 95% paired bootstrap intervals over test crashes.

# F Data-constrained scaling: experimental setup and fit

#### Vehicles and evaluation.

We train single-vehicle models on five vehicles from four classes: a pickup, <span style="color: pickup">Pickup 1</span>; a small car, <span style="color: small">Small 1</span>; a large car, <span style="color: large">Large 2</span>; and two SUVs, <span style="color: suv">SUV 1</span> and <span style="color: suv">SUV 3</span>. Each model is trained and tested on a single vehicle and is evaluated on that vehicle’s held-out test crashes, whose numbers are listed in Table 7. Every test crash is predicted in full from the undeformed vehicle: for each frame on the 5 ms grid, the model predicts the state directly from the rest geometry and the query time, without access to any simulated state and without feeding back its own predictions. The predictions cover the full simulated duration of each vehicle’s crashes: 200 ms for <span style="color: pickup">Pickup 1</span>, <span style="color: small">Small 1</span> and <span style="color: large">Large 2</span>, 150 ms for <span style="color: suv">SUV 3</span>, and 120 ms for <span style="color: suv">SUV 1</span>. We measure three errors. The displacement error is the root-mean-square error in millimeters, computed over all nodes, frames and test crashes together. For plastic strain and von Mises stress, whose magnitudes vary strongly between crashes, we instead compute the relative $L_2$ error of each test crash and average it over the test crashes.

#### Run grid.

Each training run is defined by three quantities: the model size $N$, the number of unique simulations $U$ the model is trained on, and the total number of simulations $D$ processed during training, counting repeats. We use five model sizes: 29M (S), 85M, 358M (M), 805M and 1.48B (L) parameters. A run with $U$ unique simulations trains on a random subset of that size drawn from the vehicle’s full training set. To separate the value of new simulations from the value of repeating them, we vary repetition in two ways:

- *Equal-epoch* runs make $k \in \{2,4,8,16\}$ passes over their $U$ simulations, so they process $D = kU$ simulations. Small subsets are thus also trained for less time.

- *Equal-sample* runs process as many simulations as $k$ epochs on the full training set would, $D = k\,U_{\text{full}}$, regardless of $U$. A small subset is then repeated many more times, $D/U$ passes in total, while the training time stays the same.

The number of repeated passes is $R = D/U - 1$. Runs with the same $U$ but different $R$ show how much a repeated pass is worth compared with a new simulation, which is what determines the repetition constant $R^{*}$. We keep runs with at least 250 unique simulations and at most 16 passes ($D/U \le 16.5$); this leaves 109 runs, broken down per vehicle in Table 7. Most runs use size M. Every vehicle also has runs at all other sizes, trained on the full data for at least one $U$, so that the effect of model size can be separated from that of data.

| Vehicle | $U_{\text{full}}$ | Test crashes | $U$ | Passes | Runs |
|:---|---:|---:|:---|---:|---:|
| <span style="color: pickup">Pickup 1</span> | 9,428 | 1,845 | 500, 1,000, 2,000, 4,000, full | 2–16 | 34 |
| <span style="color: small">Small 1</span> | 7,221 | 1,377 | 500, 1,000, 2,000, 4,000, full | 2–16 | 22 |
| <span style="color: suv">SUV 1</span> | 8,603 | 1,650 | 500, 1,000, 2,000, 4,000, full | 2–16 | 12 |
| <span style="color: suv">SUV 3</span> | 2,237 | 416 | 250, 500, 1,000, full | 2–16 | 20 |
| <span style="color: large">Large 2</span> | 1,180 | 238 | 250, 500, full | 2–16 | 21 |
| Total |  |  |  |  | 109 |

Table 7: Runs used in the data-constrained fits. $U_{\text{full}}$: training simulations available for the vehicle; $U$: subset sizes trained on; passes: $D/U$.

#### Monotone envelope.

The law in Equation 5 assumes that the error never increases with a larger model or more training. Raw test errors do not always behave this way: with too many passes over a small subset, or a model too large for it, the model overfits and its test error rises again. Such a run tells us nothing about what the data could support, only that training went on for too long. We therefore fit, for each run, the error that early stopping or a smaller model would have achieved: each run’s error is replaced by the lowest error among the runs on the same vehicle and the same subset size $U$ that use at most its model size $N$ and at most its number of processed simulations $D$. This replacement lowers 43 of the 109 displacement errors, 13 of the 97 plastic-strain errors and 6 of the 109 stress errors; displacement overfits most often, consistent with its low repetition constant.

#### Fit.

For each of the three quantities we fit $$L_d(N, U, D) = E_d + A_d N^{-\alpha} + B_d D'^{-\beta},$$ where $d$ indexes the vehicle, $D'$ is the effective data from Eq. 6, $N$ is measured in units of $10^{8}$ parameters and $D'$ in thousands of simulations. The rates $\alpha$ and $\beta$ and the repetition constant $R^{*}$ are shared by all vehicles, while the error floor $E_d$ and the scales $A_d$ and $B_d$ are fitted separately for each vehicle, since vehicles differ in how hard they are to predict. We minimize the squared differences between the logarithms of the predicted and measured errors, which weights all runs by their relative rather than absolute error, using bounded least squares with $\alpha,\beta \in [0.01, 3]$, $R^{*} \in [0.02, 500]$ and $0 \le E_d < \min L_d$. To avoid local minima, the fit is started from 8 different initial values and the best result is kept. Plastic strain on <span style="color: suv">SUV 1</span> is excluded, because no run learns it. We report the fit error as the root mean square of the log residuals, expressed in percent. Confidence intervals come from 50 bootstrap resamples of the test crashes, using the same resampled crashes for all runs of a vehicle. They reflect only which crashes happen to be in the test set, not the variation between training runs with different random seeds, and are therefore optimistic.

![](images/9aaf931dd14d7a572d962c8e32133f891f8211bde4203d6a95784fe65b6b68a0.webp)

Figure 25: **One data-constrained law per quantity describes all vehicles.** Each point is one training run. Its error is shown after removing the vehicle’s error floor <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>E</mi><mi>d</mi></msub><annotation encoding="application/x-tex">E_d</annotation></semantics></math> and model-size term <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>A</mi><mi>d</mi></msub><msup><mi>N</mi><mrow><mi>−</mi><mi>α</mi></mrow></msup></mrow><annotation encoding="application/x-tex">A_d N^{-\alpha}</annotation></semantics></math> and dividing by the vehicle’s data scale <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>B</mi><mi>d</mi></msub><annotation encoding="application/x-tex">B_d</annotation></semantics></math>, and is plotted against the effective number of training simulations <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>D</mi><mo>′</mo></msup><annotation encoding="application/x-tex">D&#39;</annotation></semantics></math>. The line is the shared law <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>D</mi><mo>′</mo></msup><msup><mi></mi><mrow><mi>−</mi><mi>β</mi></mrow></msup></mrow><annotation encoding="application/x-tex">D&#39;^{-\beta}</annotation></semantics></math>. (a) Displacement: repetition adds little (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mo>*</mo></msup><mo>=</mo><mn>1.4</mn></mrow><annotation encoding="application/x-tex">R^{*}=1.4</annotation></semantics></math>), and model size is not identified. (b) Plastic strain and (c) von Mises stress improve more slowly with data (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>β</mi><mo>≈</mo><mn>0.6</mn></mrow><annotation encoding="application/x-tex">\beta \approx 0.6</annotation></semantics></math>) but keep gaining from repeated passes (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>R</mi><mo>*</mo></msup><mo>=</mo><mn>11</mn></mrow><annotation encoding="application/x-tex">R^{*}=11</annotation></semantics></math> and 15) and from larger models. Plastic strain excludes <span style="color: suv">SUV 1</span>, on which no run learns it.

#### Results and robustness.

The fitted constants are listed in Table 8, and Figure 25 shows how well the shared law describes the runs. For each quantity, we take every run’s error, remove its vehicle’s error floor and model-size term, and divide by its data scale. Plotted against the effective number of training simulations, the runs of all five vehicles then fall onto a single line.

Using the same rates for all vehicles costs little accuracy. Fitting $\alpha$, $\beta$ and $R^{*}$ separately for each vehicle adds 12–15 parameters but lowers the fit error only slightly: from 4.4 to 3.4 % for displacement, from 2.4 to 2.2 % for plastic strain, and from 1.6 to 1.1 % for stress. The shared rates also do not depend on any single vehicle: refitting without any one of them changes the displacement $\beta$ by at most 0.05 and $R^{*}$ by at most 0.33.

Model size matters little for displacement but clearly for plastic strain and stress, as panel (c) of Figure 13 also shows. Without the model-size term ($A_d =
  0$), the displacement fit is almost unchanged (4.47 % instead of 4.37 %), while the fits for plastic strain (3.64 % instead of 2.44 %) and stress (3.06 % instead of 1.56 %) get clearly worse. For the same reason, our runs cannot pin down the displacement rate $\alpha$: the fit pushes it to the upper limit of the allowed range, and its bootstrap interval covers almost the whole range.

|  | Displacement | Plastic strain | von Mises stress |
|:---|:--:|:--:|:--:|
| $\alpha$ | – (at bound) | 0.17 \[0.16, 0.18\] | 0.14 \[0.14, 0.15\] |
| $\beta$ | 0.96 \[0.93, 1.00\] | 0.59 \[0.58, 0.59\] | 0.57 \[0.57, 0.58\] |
| $R^{*}$ | 1.4 \[1.36, 1.52\] | 11.3 \[11.1, 11.5\] | 15.2 \[14.9, 15.6\] |
| Fit error, shared rates | 4.4 % | 2.4 % | 1.6 % |
| Fit error, per-vehicle rates | 3.4 % | 2.2 % | 1.1 % |
| Fit error, no size term | 4.5 % | 3.6 % | 3.1 % |
| $\beta$, leave one vehicle out | 0.93–1.01 | 0.57–0.60 | 0.50–0.60 |
| $R^{*}$, leave one vehicle out | 1.1–1.6 | 9.4–13.3 | 13.8–17.5 |
| Runs (vehicles) | 109 (5) | 97 (4) | 109 (5) |

Table 8: Shared constants of the data-constrained law with 95 % bootstrap intervals over test crashes, fit errors, and the range of $\beta$ and $R^{*}$ when one vehicle is left out.

# G Elo rating of the fine-tuned models

Each model is fine-tuned and tested only on vehicles it did not see in pretraining, so the models are evaluated on different sets of vehicles: Crashtral on <span style="color: pickup">Pickup 3</span> and <span style="color: small">Small 2</span>; Crashtral (3) on these two and on the five pretraining vehicles it did not see (<span style="color: pickup">Pickup 2</span>, <span style="color: suv">SUV 2</span>, <span style="color: suv">SUV 3</span>, <span style="color: large">Large 1</span> and <span style="color: large">Large 2</span>); each specialist on the nine vehicles other than its own; and training from scratch on all ten. Vehicles differ in difficulty, so averaging raw errors would reward a model for being tested on easy vehicles. We instead compare models only against each other, on the same crashes, which removes vehicle difficulty from the comparison. The refined mesh of <span style="color: large">Large 2</span> is not part of the rating.

#### Definition of the games between models.

For every vehicle, all models that did not see it in pretraining are fine-tuned on the same 100 simulations with the same number of optimizer updates, and then predict every crash of the vehicle’s test set (139 to 1,845 crashes). On each test crash, every pair of these models plays one game, decided by the relative $L_2$ error of the displacement: the model with the lower error wins, and the game is a draw when the two errors differ by less than 1% of their mean. Across the ten vehicles this gives 269,179 games.

#### Bradley–Terry model.

Each model $i$ has a strength $\theta_i$, and the probability that it beats model $j$ in a game is $$\begin{equation}
  P(i \succ j) \;=\; \frac{1}{1 + e^{-(\theta_i - \theta_j)}} \;=\; \frac{e^{\theta_i}}{e^{\theta_i} + e^{\theta_j}} .
\end{equation}$$ Let $w_{ij}$ be the number of games $i$ won against $j$, with a draw counting as half a win for each side. The log-likelihood of all games is $$\begin{equation}
  \ell(\theta) \;=\; \sum_{i \neq j} w_{ij} \, \log P(i \succ j) .
\end{equation}$$ Only differences between strengths enter, so we fix training from scratch at $\theta_{\text{scratch}} = 0$ and maximize $\ell$ over the other strengths with Newton’s method. The log-likelihood is concave, so its maximum is unique as long as every model is linked to every other through a chain of games. This holds here because training from scratch plays on every vehicle.

#### Elo scale.

We report the strengths on the Elo scale used in chess, $$\begin{equation}
  E_i \;=\; 1000 + \frac{400}{\ln 10}\, \theta_i ,
\end{equation}$$ so training from scratch sits at 1000 and the expected score of $i$ against $j$ is $$\begin{equation}
  P(i \succ j) \;=\; \frac{1}{1 + 10^{-(E_i - E_j)/400}} :
\end{equation}$$ a difference of 400 points corresponds to odds of 10 to 1. Crashtral’s lead of 504 points over training from scratch, for example, means it is expected to win 95% of their games. The fit agrees with the games themselves: on the crashes they share, Crashtral has the lower error than training from scratch on 95.1% of crashes, than the specialists on 74.9%, and than Crashtral (3) on 57.0% (draws counted as half), against 94.8%, 75.2% and 56.4% expected.

#### Independence of the order of games.

Chess Elo updates the ratings after every game, so the final ratings depend on the order in which the games are played, which suits players whose strength changes over time. Our models are fixed once fine-tuned, so we fit all games jointly instead, and the ratings do not depend on any ordering.

#### Comparing models that never meet.

Two models need not play each other to be compared. Crashtral meets the specialists only on <span style="color: pickup">Pickup 3</span> and <span style="color: small">Small 2</span>, and the specialists of different vehicles meet only on the vehicles none of them was pretrained on. Because all models play common opponents, among them training from scratch, the fit places every rating on one scale. This assumes that a single strength per model describes its games on all vehicles.

#### Uncertainty.

We estimate 95% intervals by bootstrap: we resample the test crashes of each vehicle with replacement, 1,000 times, recount the games and refit. Crashtral is rated 1504 \[1485, 1523\] and Crashtral (3) 1459 \[1447, 1471\]; the eight specialists range from 1234 to 1357, with a mean of 1311.

# H Baselines

This section describes the baseline models, how they were adapted to time-conditioned crash prediction, and the hyperparameters used on each experiment: SHIFT-Crash and <span style="color: pickup">Pickup 1</span>.

## H.1 Common setup

#### Task.

Every model is time-conditioned: given the undeformed mesh (node rest positions and a four-channel material encoding) and a query time $\tau$, it predicts the displacement of every node at $\tau$. One training sample is one (simulation, query frame) pair. Only displacement is supervised: no stress, strain, connector or barrier inputs are used.

#### Time conditioning.

The query time is embedded with Fourier features (6 frequencies, 5 for SMART, plus the raw time) followed by an MLP. Transolver, Transolver++, Transolver-3 and GeoTransolver condition every block through adaptive layer normalization (AdaLN, rank 64). SMART conditions through FiLM, as in its time-conditioned variant. CrashSolver and MeshGraphNet-Transformer have no time conditioning on their original implementations. Based on screening experiments, CrashSolver performs best with AdaLN conditioning in every block, whereas in MGN-T the embedding is broadcast to every node and concatenated to the node features before the encoder.

#### Data and budget.

Both experiments use an 80/5/15 split and a fixed training budget in optimizer updates, the same for every model:

- SHIFT-Crash: 4,156 training simulations, 12 query frames at 10 ms; 45,638 updates at batch size 8 (365,104 samples, 7.3 epochs).

- <span style="color: pickup">Pickup 1</span>: 9,428 training simulations, 40 query frames at 5 ms; 41,000 updates at batch size 64 (2.62M samples, 6.9 epochs).

#### Optimization.

Unless stated otherwise: AdamW ($\beta = (0.9, 0.999)$, weight decay 0.05, none on biases and 1-D parameters), gradient-norm clipping at 1.0, a 5% linear warm-up from $10^{-3}\times$ the peak learning rate followed by cosine decay to 0, and a Huber loss ($\delta = 0.1$) on per-frame normalized displacements. Training uses `bfloat16` mixed precision with node positions kept in `float32`.

#### Learning rate and seeds.

On SHIFT-Crash, the learning rate of each model and size (S, M and L) was swept and selected on the validation set: the final configuration was then trained with 3 seeds. On <span style="color: pickup">Pickup 1</span>, each model was screened at its SHIFT-Crash M learning rate and two more sizes, for half an epoch, and the better one was trained with 2 seeds at full budget.

#### Sizes.

To compare architectures at equal capacity, all baselines were scaled to the parameter counts of Transolver at sizes S, M and L (approximately 5M, 17M and 65M), which also keeps the training cost tractable. At size S, Transolver and GeoTransolver coincide with their published configurations, while the published SMART and Transolver-3 models fall between our S and M sizes. Transolver++ keeps the depth of Transolver (8 layers rather than the 4 used in its original paper). MGN-T and CrashSolver, whose published models have fewer than 1M parameters, were scaled up in width, and additionally in depth for CrashSolver. Although our model has more parameters (Sec. D), its training cost is comparable: at each size, it requires about as many training FLOPs as SMART, the least expensive baseline, and 3–15 times fewer than the others[^11].

## H.2 Transolver

Transolver \[71\] projects the mesh nodes onto a small set of learned slices, applies attention among the slice tokens and maps the result back to the nodes, so its cost is linear in the number of nodes and it uses no mesh connectivity. We follow the authors’ configuration (8 layers, 8 heads, 32 slices, MLP ratio 2, truncated-normal initialization) and scale the width across sizes. The slice softmax temperature is clamped at 0.01.

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Width | 256 | 512 | 1024 | 256 | 512 | 1024 |
| \# Layers | 8 |  |  |  |  |  |
| \# Heads | 8 |  |  |  |  |  |
| \# Slices | 32 |  |  |  |  |  |
| MLP ratio | 2 |  |  |  |  |  |
| Learning rate | 1.2e-3 | 3e-4 | 3e-4 | 2.4e-3 | 1.2e-3 | 6e-4 |
| Parameters | 4.93M | 17.24M | 64.81M | 4.93M | 17.24M | 64.81M |

Table 9: Hyperparameters of Transolver.

## H.3 Transolver++

Transolver++ \[72\] replaces Transolver’s slice assignment with eidetic attention: a learned per-point temperature (clamped at 0.01) and Gumbel-softmax slice weights, with slice tokens computed from the input features. We follow the reference implementation, including Gumbel noise at evaluation (from a fixed seed, so that scores are reproducible). The architecture is otherwise identical to Transolver.

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Width | 256 | 512 | 1024 | 256 | 512 | 1024 |
| \# Layers | 8 |  |  |  |  |  |
| \# Heads | 8 |  |  |  |  |  |
| \# Slices | 32 |  |  |  |  |  |
| MLP ratio | 2 |  |  |  |  |  |
| Learning rate | 1.2e-3 | 6e-4 | 3e-4 | 1.2e-3 | 1.2e-3 | 6e-4 |
| Parameters | 4.41M | 15.16M | 56.45M | 4.41M | 15.16M | 56.45M |

Table 10: Hyperparameters of Transolver++.

## H.4 Transolver-3

Transolver-3 \[73\] scales physics attention to industrial meshes by reordering the slice and de-slice projections into the slice domain and by tiling the geometry, so that the per-node work never materializes the full node-by-slice tensor. As its code is not released under a license, we implemented it from the paper. We use the paper’s configuration (24 layers, 8 heads, 64 slices, MLP ratio 2), geometry tiles of 100,000 nodes with gradient checkpointing, and the tiled forward pass without gradients at inference (decoupled inference). Widths are chosen to match Transolver’s parameter counts.

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Width | 128 | 288 | 576 | 128 | 288 | 576 |
| \# Layers | 24 |  |  |  |  |  |
| \# Heads | 8 |  |  |  |  |  |
| \# Slices | 64 |  |  |  |  |  |
| MLP ratio | 2 |  |  |  |  |  |
| Tile size (nodes) | 100,000 |  |  |  |  |  |
| Learning rate | 1.2e-3 | 6e-4 | 3e-4 | 2.4e-3 | 1.2e-3 | 6e-4 |
| Parameters | 4.60M | 17.56M | 62.96M | 4.60M | 17.56M | 62.96M |

Table 11: Hyperparameters of Transolver-3.

## H.5 GeoTransolver

GeoTransolver \[34\] augments Transolver with a geometry-aware context: multi-scale ball queries around every node (radii 0.05 and 0.25 in normalized coordinates, with up to 8 and 32 neighbors) build local features that condition a gated physics attention. We use the authors’ crash configuration (128 slices, MLP ratio 4, 32 hidden local features) and the neighbor selection of their Warp kernel (the first $k$ points inside the ball).

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Width | 256 | 512 | 1024 | 256 | 512 | 1024 |
| \# Layers | 5 | 8 | 8 | 5 | 8 | 8 |
| \# Heads | 8 |  |  |  |  |  |
| \# Slices | 128 |  |  |  |  |  |
| MLP ratio | 4 |  |  |  |  |  |
| Ball-query radii | 0.05, 0.25 |  |  |  |  |  |
| Neighbors per radius | 8, 32 |  |  |  |  |  |
| Learning rate | 1.2e-3 | 3e-4 | 1.5e-4 | 2.4e-3 | 6e-4 | 3e-4 |
| Parameters | 6.45M | 31.47M | 110.03M | 6.45M | 31.47M | 110.03M |

Table 12: Hyperparameters of GeoTransolver.

## H.6 CrashSolver

CrashSolver is the hierarchical neural solver of CarCrashNet \[22\]. A component encoder (physics attention with 16 slices, with learned part embeddings and an embedding of 14 vehicle components) feeds a mixer that exchanges information through 8 contact tokens, followed by a per-node decoder. No reference code is available, so we reimplemented it from the paper. The paper’s configuration (width 128, 2 encoder and 2 mixer layers) is smaller than our S size; our sizes scale it to 6 encoder and 6 mixer layers with a decoder of twice the width.

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Width | 256 | 512 | 1024 | 256 | 512 | 1024 |
| \# Encoder / mixer layers | 6 / 6 |  |  |  |  |  |
| Encoder slices / heads | 16 / 4 |  |  |  |  |  |
| Mixer heads | 4 |  |  |  |  |  |
| \# Contact tokens | 8 |  |  |  |  |  |
| \# Components | 14 |  |  |  |  |  |
| Decoder width | 2 $\times$ width |  |  |  |  |  |
| Learning rate | 3e-4 | 1.5e-4 | 7.5e-5 | 6e-4 | 3e-4 | 1.5e-4 |
| Parameters | 6.74M | 26.36M | 104.60M | 6.74M | 26.36M | 104.60M |

Table 13: Hyperparameters of CrashSolver.

## H.7 SMART

SMART \[70\] encodes a subsample of the geometry into a fixed set of latent tokens and decodes arbitrary query points by cross-attention to them, with tied encoder and decoder blocks. We follow the uPDE implementation of its time-conditioned variant: 16,384 geometry points are subsampled and pooled into 4,096 latent tokens, and queries are decoded in chunks of 16,384. During training, the loss is computed on 65,536 randomly sampled mesh nodes per sample, as in the original paper; at evaluation, all nodes are decoded. S, M and L change the latent width and the number of encoder–decoder blocks.

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Latent width | 128 | 256 | 512 | 128 | 256 | 512 |
| \# Encoder–decoder blocks | 10 | 12 | 13 | 10 | 12 | 13 |
| \# Heads | 4 | 8 | 16 | 4 | 8 | 16 |
| Geometry points / latent tokens | 16,384 / 4,096 |  |  |  |  |  |
| Training query nodes (sampled) | 65,536 |  |  |  |  |  |
| Learning rate | 1.2e-3 | 6e-4 | 3e-4 | 2.4e-3 | 1.2e-3 | 6e-4 |
| Parameters | 4.22M | 16.68M | 64.80M | 4.22M | 16.68M | 64.80M |

Table 14: Hyperparameters of SMART.

## H.8 MeshGraphNet-Transformer

MeshGraphNet-Transformer (MGN-T) \[57\] interleaves message passing on the mesh graph with Transolver++ attention over the nodes: 2 message-passing blocks, 2 attention blocks (4 heads, 128 slices, at half the model width, with a sinusoidal encoding of the rest position over 8 octaves), and 2 further message-passing blocks. The paper’s widths give 0.3–3.3M parameters, so we use widths matched to Transolver’s parameter counts to compare at equal size.

|  | SHIFT-Crash | <span style="color: pickup">Pickup 1</span> |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4(lr)5-7 Parameter | S | M | L | S | M | L |
| Width | 320 | 576 | 1152 | 320 | 576 | 1152 |
| \# Message-passing blocks | 2 + 2 |  |  |  |  |  |
| \# Attention blocks | 2 |  |  |  |  |  |
| Attention heads / slices | 4 / 128 |  |  |  |  |  |
| Learning rate | 1e-3 | 1e-3 | 2.5e-4 | 2e-3 | OOM | OOM |
| Parameters | 5.06M | 16.16M | 64.20M | 5.06M | 16.16M | 64.20M |

Table 15: Hyperparameters of MeshGraphNet-Transformer.

# I Comparison with baselines

## I.1 SHIFT-Crash benchmark

SHIFT-Crash \[54\] is a public dataset of frontal crashes of a 2010 Toyota Yaris whose geometry is varied along four parameters and the front-rail material along two; each simulation is recorded over 120 ms at 10 ms intervals. We train using the dataset split and hyperparameters presented in Sec. H.

On this dataset the baselines differ little: at size L, all seven lie within 0.3 mm of each other. Our model reaches 7.00 mm, comparable to the two most accurate baselines, MGN-T (7.02 mm) and Transolver-3 (7.03 mm); the differences are smaller than the variation between seeds. It does so with 7–16 times fewer training FLOPs and 4–6 times fewer GPU-hours than the baselines of similar accuracy, see Fig. 26a. The shape of the deformed structure separates the models more clearly than the displacement error: the bending error of the baselines (Sec. I.3) is 1.5–2.0 times that of our model, and 3.4 times for SMART as shown in Fig. 26b.

![](images/c16a38c51b0e38d7b6c39a57df59c53b8e1a6b078a35fe58972565bcc3a4be33.webp)

Figure 26: SHIFT-Crash test set results. (a) Displacement <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>2</mn></msub><annotation encoding="application/x-tex">L_2</annotation></semantics></math> error against training FLOPs for every model at sizes S, M and L; beside each name, the model’s bending error relative to ours. (b) Right front rail of one crash at 120 ms, colored by bending error; numbers: bending error over all test crashes, relative to ours.

![](images/15eb4cce324e55886a2d96b203296042e5282a249350ddbafb4fe40a70fb6a2c.webp)

Figure 27: Predicted deformation of one SHIFT-Crash validation crash: our model and the baselines.

## I.2 Crashworthiness metrics on the pickup

We compare our model with the seven baselines of Sec. H on the quantities used to assess crashworthiness. On <span style="color: pickup">Pickup 1</span>, every size of our model has a lower displacement error than every baseline: the smallest (7.8 mm) is below the best baseline, SMART L (8.5 mm), with about seven times fewer training FLOPs, and size M reaches 7.4 mm, 13% below SMART L. The same holds for the derived quantities (Fig. 28): our model has the lowest mean error on all four crash-pulse metrics and all eight cabin-intrusion measures. Relative to the best baseline for each quantity, its error is 14–23% lower on the crash pulse (6% for the OLC of the most severe third) and 18–29% lower on intrusion. The 95% bootstrap intervals over crashes separate our model from the best baseline on all quantities except the high-severity OLC and the steering-column displacement. The best baseline is not the same across quantities: SMART on all crash-pulse metrics, and CrashSolver, SMART or Transolver-3 on intrusion (four, three and one of the eight measures).

![](images/9ddf0c0e9c5e3ddfcc4584e19e11cdf9ada5cc2f2569002cf9e2b7ebcb0d3d64.webp)

Figure 28: Crashworthiness metrics on <span style="color: pickup">Pickup 1</span>. (a) Crash pulse at the rear-seat sill: mean relative error of the occupant load criterion (OLC) over all crashes and over the most severe third (simulated OLC above 30.9 g), of the peak 5 ms-averaged deceleration and of the velocity change <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">Δ</mi><mi>V</mi></mrow><annotation encoding="application/x-tex">\Delta V</annotation></semantics></math>. (b) Cabin intrusion: mean absolute error of eight structural measures, from the rearward displacement of the steering column to the closure of the door openings.

![](images/db959edd530f8952717645e593cb98802d5d7ec79dad65f69f7f1c0ccde5eacb.webp)

Figure 29: Predicted deformation of a <span style="color: pickup">Pickup 1</span> validation crash at the last frame. First panel: the simulation, colored by displacement magnitude; other panels: each model’s prediction, colored by its displacement error (logarithmic scale).

## I.3 Bending error

The displacement $L_2$ error measures how far each predicted node lies from its simulated position. In a crash, most of this displacement is the large-scale motion of the vehicle and its parts, so a prediction can have a small displacement error and still misrepresent the shape of the structure: folds that are too shallow, too sharp or misplaced, or wrinkles absent from the simulation. Thin-walled members absorb energy by folding, so these errors affect quantities computed from the deformed geometry, such as strains, intrusions and contacts.

We quantify them with the bending error, constructed using the errors in the fold angles between adjacent shell elements (see e.g. \[35\]). Each quadrilateral shell element is split into two triangles, and every edge shared by exactly two triangles of the same part is a hinge $h$ with dihedral angle $\theta_h$ (zero for coplanar triangles). The bending error of a frame is $$\begin{equation}
E_{\text{bend}} = \frac{\sum_h A_h \,\bigl\lvert \theta_h^{\text{pred}} - \theta_h^{\text{FE}} \bigr\rvert}{\sum_h A_h},
\end{equation}$$ where $A_h$ is the rest area of the two triangles adjacent to $h$, so that each region contributes in proportion to its area, independently of its mesh density. It is averaged over the predicted frames (40 on <span style="color: pickup">Pickup 1</span>, 12 on SHIFT-Crash) and over the test crashes. The measure depends only on geometry: it needs no material, thickness or constitutive model, applies identically to both datasets, and is invariant to rigid motions. Since hinges run in all directions, it also captures saddle-shaped errors, to which measures based on mean curvature are insensitive. We also evaluate it over the crushed zone, defined as the hinges whose simulated fold angle departs from the rest geometry by more than 5° (about 4% of the shell area on <span style="color: pickup">Pickup 1</span> and 5% on SHIFT-Crash).

Figure 30 reports the bending error of every model at its largest size (one seed). Our model has the lowest error on both datasets: 0.84° on SHIFT-Crash against 1.28°–2.83° for the baselines, and 0.71° on <span style="color: pickup">Pickup 1</span> against 0.92°–2.83°. SMART, the baseline with the lowest displacement error on the pickup, has the highest bending error on both datasets (2.83°, 3.4 and 4.0 times that of our model), followed on the pickup by MGN-T (2.48°). In the crushed zone, our model’s error is about half that of every baseline: 5.6° against 10.3°–12.7° on SHIFT-Crash, and 4.6° against 8.6°–11.3° on <span style="color: pickup">Pickup 1</span>. A low displacement error therefore does not imply an accurate deformed shape, as SMART on <span style="color: pickup">Pickup 1</span> shows; our model has the lowest error on both measures. Figure 31 and Figure 32 show the most deformed parts of one crash on each dataset.

![](images/081a2ce84d2dceedda64565439d2d4a0ffbfff1c668c3893ab53c50b8d099c85.webp)

Figure 30: Bending error (mean fold-angle error over all shell edges) on (a) the SHIFT-Crash test set and (b) the <span style="color: pickup">Pickup 1</span> test set, each model at its largest size. Lower is better.

![](images/3be61d0fe6f3b44adb49b9f3405a8d314d86d990ee0bea69422f3dc9098f321b.webp)

Figure 31: Headlight housing and right front-rail cap of the <span style="color: pickup">Pickup 1</span> crash of Fig. 29 at the last frame: the simulation (gray) and each model’s prediction, colored by bending error. The circles enlarge where the simulation folds most; the numbers give each model’s bending error over the part.

![](images/76cb19fa27140818e4c98d81ca2525a153188321b38a2aa82bdaa4c66d8eebc1.webp)

Figure 32: Intake manifold and left front fender of the SHIFT-Crash crash of Fig. 27 at the last frame: the simulation (gray) and each model’s prediction, colored by bending error. The circles enlarge where the simulation folds most; the numbers give each model’s bending error over the part.

# J Fine-tuning Details

This appendix gives the setup of the fine-tuning experiments and adds four analyses: zero-shot accuracy before fine-tuning, detailed results on each target, retention on the pretraining vehicles after fine-tuning, and ablations of the fine-tuning strategy and of the model size. Table 16 describes the fine-tuning strategy. All three targets use the same recipe: LoRA adapters on every transformer block, fully trained output heads and condition embedding, and half of each batch replayed from the pretraining vehicles. <span style="color: pickup">Pickup 3</span> and <span style="color: small">Small 2</span> are vehicles the model has not seen; <span style="color: large">Large 2</span> (12M) is a 12M-node refined mesh of a vehicle seen in pretraining at a coarser resolution.

|  | **<span style="color: pickup">Pickup 3</span>** | **<span style="color: small">Small 2</span>** | **<span style="color: large">Large 2</span> (12M)** |
|:---|:--:|:--:|:--:|
| <span class="smallcaps">Data</span> |  |  |  |
| Nodes / elements | 2.69M / 2.68M | 1.12M / 1.14M | 11.56M / 12.14M |
| Train / val / test sims | 100 / 32 / 522 | 100 / 32 / 139 | 100 / 7 / 46 |
| Horizon / output step | 200 / 5 ms | 150 / 5 ms | 150 / 5 ms |
| <span class="smallcaps">Optimization</span> |  |  |  |
| Learning rate | $1{\times}10^{-3}$ | $1{\times}10^{-3}$ | $1{\times}10^{-3}$ |
| Updates | 2,500 | 4,000 | 750 |
| Batch size | 32 |  |  |
| Optimizer | Muon; AdamW ($3{\times}10^{-4}$) for non-matrix parameters |  |  |
| Weight decay | 0.05 |  |  |
| Schedule | Warmup–stable–decay (10% / 80% / 10%) |  |  |
| <span class="smallcaps">Strategy</span> |  |  |  |
| Adaptation | LoRA ($r{=}64$, $\alpha{=}128$) on all transformer blocks |  |  |
| Fully trained | Output heads, condition embedding |  |  |
| Trainable parameters | 25.9M of 358M (7.2%) |  |  |
| Replay | 50% of each batch, 8 pretraining vehicles |  |  |
| Normalization | pretraining statistics |  |  |

Table 16: Fine-tuning setup (100-sim runs). All runs start from the 358M-parameter model pretrained on 8 vehicles for 8 epochs; training from scratch uses the same data and number of updates with learning rate $2{\times}10^{-3}$ and no replay.

## J.1 Zero-shot Comparison

| Target | Test sims | Zero-shot | Fine-tuned | Scratch |
|:---|---:|:--:|:--:|:--:|
| <span style="color: pickup">Pickup 3</span> | 522 | 106.2 | **16.9** | 45.1 |
| <span style="color: small">Small 2</span> | 139 | 70.2 | **10.5** | 22.7 |
| <span style="color: large">Large 2</span> (12M) | 46 | 67.5 | **10.7** | 29.1 |

Table 17: Trajectory L2 (mm) on the full test sets: the pretrained model without fine-tuning (zero-shot), after fine-tuning on 100 simulations, and the same architecture trained from scratch on the same data.

## J.2 Fine-tuning Samples

This section shows predictions of the models fine-tuned on 100 simulations. Figure 33 follows the median test simulation of <span style="color: pickup">Pickup 3</span> through the crush of the front rail and summarizes the error, crash pulse and occupant load criterion over its full test set. Figure 34 shows the median test simulation of each target, both the full vehicle and a close-up of the same rail section, and Fig. 35 the von Mises stress and plastic strain on these sections.

![](images/30dbe7842f3d15a83654aa2fa546daeaa4ea2406767d75e00fbcfe58def3a5b9.webp)

Figure 33: Predictions of the model fine-tuned on 100 <span style="color: pickup">Pickup 3</span> simulations. (a) Front of the vehicle on the median test simulation; dark blue: front 0.6 m of the front-left rail. (b–d) This section in the simulation and as predicted, colored by displacement error. (e) Displacement error over time; (f) occupant-cell deceleration of the median test simulation; (g) predicted against simulated OLC; (h) per-simulation trajectory error, all over the 522 test simulations.

![](images/82a81424292b9a2bdd0fcda60f429a40a5723e5055772a265d765b7a39d03f49.webp)

Figure 34: Samples from the models fine-tuned on 100 simulations. First two columns: the full vehicle in the simulation (left) and as predicted, colored by displacement error (right). Last three columns: the front of the vehicle with the rail section highlighted, and close-ups of this section in the simulation and as predicted.

![](images/576355c42425e1164dbdfa19a4eaf644d3a674aa1bfb5492aa2e5173f48bc934.webp)

Figure 35: Von Mises stress and plastic strain (through-thickness maximum) on the section of Fig. 34, simulated and predicted.

## J.3 Retention on Pretraining Dataset

With our recipe (50% replay), fine-tuning leaves the accuracy on the pretraining vehicles almost unchanged: the mean error rises from 8.51 to at most 8.62 mm (+1.3%), and no single vehicle degrades by more than 0.2 mm. Replay is what makes this possible. Halving it to 25% already raises the mean error by 3%, and without replay the model forgets the pretraining vehicles, with an error 4.8 times higher (41.2 mm). Full fine-tuning also degrades retention (+31%) despite 50% replay, one of the reasons for using LoRA.

| Model | <span style="color: pickup">Pickup 1</span> | <span style="color: small">Small 1</span> | <span style="color: suv">SUV 1</span> | <span style="color: suv">SUV 2</span> | <span style="color: pickup">Pickup 2</span> | <span style="color: suv">SUV 3</span> | <span style="color: large">Large 1</span> | <span style="color: large">Large 2</span> | Mean |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Pretrained (before fine-tuning) | 7.3 | 7.4 | 9.0 | 11.4 | 9.1 | 7.2 | 5.2 | 11.5 | **8.51** |
| Fine-tuned on <span style="color: pickup">Pickup 3</span> | 7.5 | 7.5 | 9.1 | 11.4 | 9.1 | 7.3 | 5.3 | 11.6 | 8.60 |
| Fine-tuned on <span style="color: small">Small 2</span> | 7.4 | 7.6 | 9.2 | 11.4 | 9.2 | 7.3 | 5.3 | 11.5 | 8.62 |
| Fine-tuned on <span style="color: large">Large 2</span>, fine mesh | 7.5 | 7.5 | 9.0 | 11.4 | 9.0 | 7.3 | 5.3 | 11.7 | 8.58 |
| <span style="color: pickup">Pickup 3</span>, 25% replay | 7.8 | 7.8 | 9.2 | 11.4 | 9.4 | 7.5 | 5.4 | 11.7 | 8.77 |
| <span style="color: pickup">Pickup 3</span>, no replay | 47.0 | 45.4 | 25.9 | 44.3 | 38.2 | 52.0 | 31.3 | 45.7 | 41.24 |
| <span style="color: pickup">Pickup 3</span>, full fine-tuning | 10.3 | 11.0 | 9.6 | 13.5 | 13.0 | 10.9 | 6.3 | 14.4 | 11.12 |

Table 18: Retention: trajectory L2 (mm) on 32 held-out test simulations of each pretraining vehicle after fine-tuning. Our recipe uses 50% replay; the last three rows vary it on <span style="color: pickup">Pickup 3</span>.

## J.4 Model Size

After fine-tuning all three model sizes are within 6% of each other on <span style="color: pickup">Pickup 3</span> at every training-set size (Fig. 36; 14.0, 14.3 and 14.8 mm for L, M and S at 500 simulations) and within 1.5% on <span style="color: small">Small 2</span>, while M is best on <span style="color: large">Large 2</span> (12M). All sizes stay well ahead of training from scratch, and each retains its pretrained accuracy within 0.1 mm. Zero-shot errors on the refined mesh do not follow model size (52.6, 67.5 and 41.4 mm for S, M and L).

|  | S (29M) | M (358M) | L (1.5B) |
|:---|:--:|:--:|:--:|
| <span style="color: pickup">Pickup 3</span>, zero-shot | 106.22 | 106.17 | 106.21 |
| <span style="color: pickup">Pickup 3</span>, fine-tuned | 17.40 | 16.93 | 16.82 |
| <span style="color: small">Small 2</span>, fine-tuned | 10.53 | 10.45 | 10.37 |
| <span style="color: large">Large 2</span> (12M), zero-shot | 52.57 | 67.52 | 41.40 |
| <span style="color: large">Large 2</span> (12M), fine-tuned | 11.73 | 10.74 | 11.09 |
| Retention after <span style="color: pickup">Pickup 3</span> | 9.42 (9.34) | 8.60 (8.51) | 8.08 (8.01) |
| Retention after <span style="color: small">Small 2</span> | 9.41 | 8.62 | 8.04 |
| Retention after <span style="color: large">Large 2</span> (12M) | 9.39 | 8.58 | 8.04 |

Table 19: Fine-tuning across model sizes (100 training simulations). Trajectory L2 (mm) on the full test sets; L uses learning rate $5{\times}10^{-4}$ on <span style="color: small">Small 2</span> and <span style="color: large">Large 2</span> (12M). Retention: mean trajectory L2 on the pretraining vehicles after fine-tuning (before fine-tuning in parentheses).

![](images/c79126a1af8039efa43d41fd0b830726e327ee74ed76b7afac795c569a785955.webp)

Figure 36: <span style="color: pickup">Pickup 3</span>: (a) test trajectory L2 against the number of training simulations for the fine-tuned S, M and L models and for M trained from scratch; (b) the boxed region, fine-tuned models only.

## J.5 Strategy Ablations

Accuracy on the target is insensitive to most choices: replay fraction, LoRA rank, adapting only the attention layers and freezing the rigid-motion heads all stay within 0.07 mm of our recipe (16.95 mm), comparable to the seed-to-seed spread. The differences appear elsewhere. Smaller adapters cost 4–6% on the crush phase and 4–7% on stress and strain, and replay costs nothing on the target but is needed for retention. Full fine-tuning is the one variant that hurts the trajectory (+23%), although it predicts stress and strain slightly better. Normalizing the targets with their own statistics improves the trajectory by 0.2 mm, but it requires statistics of the new vehicle, so we keep the pretraining statistics. Training longer does not help, and training from scratch with twice the updates gets worse (47.9 mm), which suggests it overfits on the 100 simulations.

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
|  | Traj. L2 | Crush L2 | VM | Plastic |
| Variant | \(mm\) | \(mm\) | rel. L2 | rel. L2 |
| **Ours** | $\mathbf{16.95 \pm 0.02}$ | $\mathbf{5.47 \pm 0.02}$ | **0.317** | **0.546** |
| *Replay* |  |  |  |  |
| 25% replay | 16.98 | 5.43 | 0.313 | 0.543 |
| No replay | 17.00 | 5.45 | 0.313 | 0.536 |
| *What is adapted* |  |  |  |  |
| LoRA rank 16 | 16.96 | 5.68 | 0.330 | 0.559 |
| LoRA rank 8 | 16.98 | 5.79 | 0.339 | 0.574 |
| LoRA on attention only | 17.02 | 5.68 | 0.333 | 0.562 |
| Frozen heads & cond. emb. | 16.98 | 5.48 | 0.317 | 0.547 |
| Full fine-tuning | 20.91 | 6.52 | 0.302 | 0.535 |
| *Target normalization statistics* |  |  |  |  |
| Target, fine-tuning set | 16.73 | 5.35 | 0.319 | 0.547 |
| Target, full training set | 16.77 | 5.34 | 0.319 | 0.545 |
| Fine-tuning mixture | 16.85 | 5.45 | 0.317 | 0.546 |
| *Training length* |  |  |  |  |
| 3,750 updates ($\times$1.5) | 16.95 | 5.45 | 0.315 | 0.546 |
| 5,000 updates ($\times$2) | 16.98 | 5.45 | 0.313 | 0.549 |
| *From scratch (same data)* |  |  |  |  |
| 2,500 updates | 45.09 | 15.54 | 0.349 | 0.560 |
| 5,000 updates ($\times$2) | 47.94 | 16.42 | 0.351 | 0.593 |

Table 20: Fine-tuning strategy ablation on <span style="color: pickup">**Pickup 3**</span> (100 training simulations, 2,500 updates). Trajectory and crush-phase L2 on the 522 test simulations; von Mises (VM) stress and plastic strain relative L2 on 32 validation simulations. Ours: mean $\pm$ std over 3 seeds.

## References

[1] Benedikt Alkin, Maurits Bleeker, Richard Kurle, Tobias Kronlachner, Reinhard Sonnleitner, Matthias Dorfer, and Johannes Brandstetter. : Scaling neural CFD surrogates for high-fidelity automotive aerodynamics simulations via anchored-branched universal physics transformers. , 2025.

[2] Yinbo Chen, Sifei Liu, and Xiaolong Wang. Learning continuous image representation with local implicit image function. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 8624–8634, 2021.

[3] Niklas Muennighoff, Alexander M. Rush, Boaz Barak, Teven Le Scao, Nouamane Tazi, Aleksandra Piktus, Sampo Pyysalo, Thomas Wolf, and Colin Raffel. Scaling data-constrained language models. In Alice Oh, Tristan Naumann, Amir Globerson, Kate Saenko, Moritz Hardt, and Sergey Levine, editors, *Advances in Neural Information Processing Systems*, volume 36, pages 50358–50376, 2023.

[4] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 4172–4182, 2023.

[5] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[6] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. . In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017.

[7] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations*, 2021.

[8] Xiaoyang Wu, Li Jiang, Peng-Shuai Wang, Zhijian Liu, Xihui Liu, Yu Qiao, Wanli Ouyang, Tong He, and Hengshuang Zhao. Point transformer V3: Simpler, faster, stronger. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 4840–4851, 2024.

[9] Josh Abramson, Jonas Adler, Jack Dunger, Richard Evans, Tim Green, Alexander Pritzel, Olaf Ronneberger, Lindsay Willmore, Andrew J. Ballard, Joshua Bambrick, Sebastian W. Bodenstein, David A. Evans, Chia-Chun Hung, Michael O’Neill, David Reiman, Kathryn Tunyasuvunakool, Zachary Wu, Akvilė Žemgulytė, Eirini Arvaniti, Charles Beattie, Ottavia Bertolli, Alex Bridgland, Alexey Cherepanov, Miles Congreve, Alexander I. Cowen-Rivers, Andrew Cowie, Michael Figurnov, Fabian B. Fuchs, Hannah Gladman, Rishub Jain, Yousuf A. Khan, Caroline M. R. Low, Kuba Perlin, Anna Potapenko, Pascal Savy, Sukhdeep Singh, Adrian Stecula, Ashok Thillaisundaram, Catherine Tong, Sergei Yakneen, Ellen D. Zhong, Michal Zielinski, Augustin Žídek, Victor Bapst, Pushmeet Kohli, Max Jaderberg, Demis Hassabis, and John M. Jumper. Accurate structure prediction of biomolecular interactions with AlphaFold 3. , 630(8016):493–500, 2024.

[10] OpenAI, Josh Achiam, Steven Adler, Sandhini Agarwal, et al. technical report. , 2023.

[11] Benedikt Alkin, Andreas Fürst, Simon Schmid, Lukas Gruber, Markus Holzleitner, and Johannes Brandstetter. Universal physics transformers: A framework for efficiently scaling neural operators. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, *Advances in Neural Information Processing Systems*, volume 37, pages 25152–25194. Curran Associates, Inc., 2024.

[12] F. X. C. Andrade, M. Feucht, A. Haufe, and F. Neukamm. An incremental stress state dependent damage model for ductile failure prediction. , 200(1–2):127–150, 2016.

[13] Victor André, Miguel Costas, Magnus Langseth, and David Morin. Neural network modelling of mechanical joints for the application in large-scale crash analyses. , 177:104490, 2023.

[14] Neil Ashton, Johannes Brandstetter, and Siddhartha Mishra. Fluid intelligence: A forward look on AI foundation models in computational fluid dynamics. , 2025.

[15] Sigurd Aune, David Morin, Magnus Langseth, Odd Sture Hopperstad, and Arild Holm Clausen. Modelling of welded aluminium connections in large-scale analyses. , 201:112034, 2024.

[16] Klaus-Jürgen Bathe. . K.J. Bathe, Watertown, MA, second edition, 2014.

[17] Ted Belytschko, Jerry I. Lin, and Chen-Shyh Tsay. Explicit algorithms for the nonlinear dynamics of shells. , 42(2):225–251, 1984.

[18] Ted Belytschko and Mark O. Neal. Contact-impact by the pinball algorithm with penalty and Lagrangian methods. , 31(3):547–572, 1991.

[19] Ted Belytschko, Wing Kam Liu, Brian Moran, and Khalil I. Elkhodary. . Wiley, second edition, 2014.

[20] David J. Benson. Computational methods in Lagrangian and Eulerian hydrocodes. , 99(2–3):235–394, 1992.

[21] Cristian Bodnar, Wessel P. Bruinsma, Ana Lucic, Megan Stanley, Anna Allen, Johannes Brandstetter, Patrick Garvan, Maik Riechert, Jonathan A. Weyn, Haiyu Dong, Jayesh K. Gupta, Kit Thambiratnam, Alexander T. Archibald, Chun-Chieh Wu, Elizabeth Heider, Max Welling, Richard E. Turner, and Paris Perdikaris. A foundation model for the Earth system. , 641(8065):1180–1187, 2025.

[22] Mohamed Elrefaie, Dule Shu, Matthew Klenk, and Faez Ahmed. : A large-scale dataset and hierarchical neural solver for data-driven structural crash simulation. , 2026.

[23] Center for Collision Safety and Analysis (CCSA), George Mason University. Finite element models, 2026. Archived 15 November 2026: <https://web.archive.org/web/20261115002021/https://www.ccsa.gmu.edu/models/>.

[24] Paul Du Bois, Clifford C. Chou, Bahig B. Fileta, Tawfik B. Khalil, Albert I. King, Hikmat F. Mahmood, Harold J. Mertz, and Jac Wismans. . American Iron and Steel Institute, Southfield, MI, 2004. Sponsored by the Automotive Applications Committee.

[25] J. Effelsberg, A. Haufe, M. Feucht, F. Neukamm, and P. Du Bois. On parameter identification for the GISSMO damage model. In *12th International LS-DYNA Users Conference*, 2012.

[26] Euro NCAP. Crash protection virtual testing protocol. Protocol Version 1.0.2, European New Car Assessment Programme, December 2025. Implementation January 2026.

[27] European New Car Assessment Programme (Euro NCAP). Euro NCAP car – overall assessment protocol. Protocol Version 10.1, Euro NCAP, Leuven, Belgium, July 2026. Accessed 2026-12-02.

[28] Euro NCAP. Data acquisition and injury calculation, crash protection technical bulletin CP 005. European New Car Assessment Programme, November 2026. Version 1.5, November 2026, implementation 1 January 2026.

[29] Euro NCAP. Crash protection – frontal impact protocol. European New Car Assessment Programme, July 2026. Version 1.2, July 2026, implementation January 2026.

[30] Jianguang Fang, Guangyong Sun, Na Qiu, Nam H. Kim, and Qing Li. On design optimization for structural crashworthiness and its state of the art. , 55(3):1091–1119, 2017.

[31] National Highway Traffic Safety Administration. Federal motor vehicle safety standard No. 204: Steering control rearward displacement. CFR § 571.204, Electronic Code of Federal Regulations, 2026. eCFR, up to date as of 30 November 2026 (section last amended 6 July 2026).

[32] National Highway Traffic Safety Administration. Federal motor vehicle safety standard No. 208: Occupant crash protection. CFR § 571.208, Electronic Code of Federal Regulations, 2026. eCFR, up to date as of 30 November 2026 (section last amended 10 April 2026).

[33] Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-Baptiste Alayrac, et al. Gemini: A family of highly capable multimodal models. , 2023.

[34] Corey Adams, Rishikesh Ranade, Sheel Nidhan, Mohammad Amin Nabian, Deepak Akhare, Ram Cherukuri, and Sanjay Choudhry. : Learning physics on irregular domains using multi-scale geometry aware physics attention transformer. , 2025.

[35] Eitan Grinspun, Anil N Hirani, Mathieu Desbrun, and Peter Schröder. Discrete shells. In *Proceedings of the 2003 ACM SIGGRAPH/Eurographics symposium on Computer animation*, pages 62–67, 2003.

[36] Lianshui Guo, Andrés Tovar, Charles L. Penninger, and John E. Renaud. Strain-based topology optimisation for crashworthiness using hybrid cellular automata. , 16(3):239–252, 2011.

[37] Maximilian Herde, Bogdan Raonić, Tobias Rohner, Roger Käppeli, Roberto Molinaro, Emmanuel De Bezenac, and Siddhartha Mishra. Poseidon: Efficient foundation models for pdes. , 37:72525–72624, 2024.

[38] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Oriol Vinyals, Jack W. Rae, and Laurent Sifre. Training compute-optimal large language models. In *Advances in Neural Information Processing Systems*, volume 35, pages 30016–30030, 2022.

[39] Benjamin Holzschuh, Georg Kohl, Florian Redinger, and Nils Thuerey. : Highly scalable 3D neural surrogates for physics simulations with global context. In *The Fourteenth International Conference on Learning Representations*, 2026.

[40] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. : Low-rank adaptation of large language models. In *The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022*. OpenReview.net, 2022.

[41] Insurance Institute for Highway Safety. Whiplash prevention evaluation test protocol (version II). Test protocol, Insurance Institute for Highway Safety, Ruckersville, VA, August 2026. Supersedes Version I (December 2025). Protocols index: <https://www.iihs.org/ratings/about-our-tests/test-protocols-and-technical-information>.

[42] International Organization for Standardization. Road vehicles – objective rating metric for non-ambiguous signals. Technical Specification ISO/TS 18571:2024, ISO, Geneva, May 2024. Second edition; cancels and replaces ISO/TS 18571:2014.

[43] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. . , 2023.

[44] John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, Augustin Žídek, Anna Potapenko, Alex Bridgland, Clemens Meyer, Simon A. A. Kohl, Andrew J. Ballard, Andrew Cowie, Bernardino Romera-Paredes, Stanislav Nikolov, Rishub Jain, Jonas Adler, Trevor Back, Stig Petersen, David Reiman, Ellen Clancy, Michal Zielinski, Martin Steinegger, Michalina Pacholska, Tamas Berghammer, Sebastian Bodenstein, David Silver, Oriol Vinyals, Andrew W. Senior, Koray Kavukcuoglu, Pushmeet Kohli, and Demis Hassabis. Highly accurate protein structure prediction with AlphaFold. , 596(7873):583–589, 2021.

[45] Wolfgang Kabsch. A solution for the best rotation to relate two sets of vectors. , 32(5):922–923, 1976.

[46] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. , abs/2001.08361, 2020.

[47] Honglae Kim, Seokmoo Hong, and Naksoo Kim. Design and computational efficiency of a GPU-resident integrated execution pipeline for explicit large-deformation finite element analysis. , 10(6):197, 2026.

[48] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, and Ross Girshick. Segment anything. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 3992–4003, 2023.

[49] Corina Klug, Martin Schachner, Andre Eggers, Jakub Galazka, Simon Gargallo, Cristian Jimenez, Jessica Kirch, Ines Levallois, Uwe Lobenwein, Norman Meissner, Victor Pardede, Bengt Pipkorn, James Ellway, and Michiel van Ratingen. virtual testing – crashworthiness. In *Proceedings of the 27th International Technical Conference on the Enhanced Safety of Vehicles (ESV)*, 2023. Paper No. 23-0284.

[50] Kenshiro Kondo and Mitsuhiro Makino. Crash simulation of large-number-of-elements car model by LS-DYNA on highly parallel computers. , 44(4):467–474, October 2008.

[51] Lars Kübler, Simon Gargallo, and Konrad Elsäßer. Frontal crash pulse assessment with application to occupant safety. , 111(6):12–17, 2009.

[52] Remi Lam, Alvaro Sanchez-Gonzalez, Matthew Willson, Peter Wirnsberger, Meire Fortunato, Ferran Alet, Suman Ravuri, Timo Ewalds, Zach Eaton-Rosen, Weihua Hu, et al. Learning skillful medium-range global weather forecasting. , 382(6677):1416–1421, 2023.

[53] Simon Lang, Mihai Alexe, Matthew Chantry, Jesper Dramsch, Florian Pinault, Baudouin Raoult, Mariana CA Clare, Christian Lessig, Michael Maier-Gerber, Linus Magnusson, et al. Aifs–ecmwf’s data-driven forecasting system. , 2024.

[54] Riddhiman Raut. : Bringing physics AI to full-vehicle crashworthiness prediction. Luminary (Luminary Cloud, Inc.) blog, April 2026. Published 14 April 2026.

[55] Michael McCabe, Payel Mukhopadhyay, Tanya Marwah, Bruno Regaldo-Saint Blancard, Francois Rozet, Cristiana Diaconu, Lucas Meyer, Kaze WK Wong, Hadi Sotoudeh, Alberto Bietti, et al. Walrus: A cross-domain foundation model for continuum dynamics. , 2025.

[56] Amil Merchant, Simon Batzner, Samuel S. Schoenholz, Muratahan Aykol, Gowoon Cheon, and Ekin Dogus Cubuk. Scaling deep learning for materials discovery. , 624(7990):80–85, 2023.

[57] Mikel M. Iparraguirre, Iciar Alfaro, David Gonzalez, and Elias Cueto. : Scalable mesh-based learned simulation for solid mechanics. , 2026.

[58] Mohammad Amin Nabian, Sudeep Chavare, Deepak Akhare, Rishikesh Ranade, Ram Cherukuri, and Srinivas Tadepalli. Automotive crash dynamics modeling accelerated with machine learning. In *SAE Technical Paper Series*, number 2026-01-0568. SAE International, 2026. SAE Technical Paper 2026-01-0568; preprint arXiv:2510.15201.

[59] National Highway Traffic Safety Administration (NHTSA). Crash simulation vehicle models, 2026.

[60] National Highway Traffic Safety Administration. Laboratory test procedure for New Car Assessment Program full frontal rigid barrier impact testing. Technical report, U.S. Department of Transportation, Office of Crashworthiness Standards, Washington, DC, May 2018. Docket NHTSA-2015-0046-0014.

[61] Larsgunnar Nilsson, Karl Schweizerhof, Brian Wainscott, and John O. Hallquist. Crashworthiness and metal forming: Simulations on massively parallel computers using the explicit finite element program LS-DYNA3D. , 9(2), December 1995. Proceedings of the 18th SPEEDUP Workshop, Zurich, 21–22 September 1995.

[62] Lars Olovsson, Kjell Simonsson, and Mattias Unosson. Selective mass scaling for explicit finite element analyses. , 63(10):1436–1445, 2005.

[63] Altair Engineering. : Open-source explicit finite element solver, 2022. GNU AGPL v3. Original repository (github.com/OpenRadioss/OpenRadioss) removed when the project was discontinued on 1 October 2026; community continuation: OpenCourant, <https://github.com/OpenCourant/OpenCourant>.

[64] Kedar S. Pandya, Vincent Grolleau, Christian C. Roth, and Dirk Mohr. Fracture response of resistance spot welded dual phase steel sheets: Experiments and modeling. , 187:105869, 2020.

[65] Baskar Ponnusamy. High-fidelity numerical framework for crashworthiness evaluation of passenger car body structures under full-frontal impact. , 16(1):10563, 2026.

[66] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 10674–10685, 2022.

[67] SAE International. Instrumentation for impact test – part 1 – electronic instrumentation. Recommended Practice J211/1_202208, SAE International, Warrendale, PA, August 2022. Revised August 2022; first issued October 1970.

[68] F. Seeger, M. Feucht, Th. Frank, B. Keding, and A. Haufe. An investigation on spot weld modelling for crash simulation with LS-DYNA. In *4. LS-DYNA Anwenderforum*, pages B–I–1–B–I–12, Bamberg, Germany, 2005. DYNAmore GmbH.

[69] Barbara G. Simpson, Minjie Zhu, Akiri Seki, and Michael Scott. Challenges in GPU-accelerated nonlinear dynamic analysis for structural systems. , 149(3):04022253, 2023.

[70] Jan Hagnberger and Mathias Niepert. : Scalable mesh-free aerodynamic simulations from raw geometries using a transformer-based surrogate model. In Tong Zhang, Miroslav Dudik, Martin Jaggi, Alekh Agarwal, Sharon Li, Dale Schuurmans, Jerry Zhu, Felix Berkenkamp, Hanze Dong, and Alberto Bietti, editors, *Proceedings of the 43rd International Conference on Machine Learning*, volume 306 of *Proceedings of Machine Learning Research*, pages 39376–39420. PMLR, 06–11 Jul 2026.

[71] Haixu Wu, Huakun Luo, Haowen Wang, Jianmin Wang, and Mingsheng Long. Transolver: A fast transformer solver for PDEs on general geometries. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp, editors, *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 53681–53705. PMLR, 21–27 Jul 2024.

[72] Huakun Luo, Haixu Wu, Hang Zhou, Lanxiang Xing, Yichen Di, Jianmin Wang, and Mingsheng Long. Transolver++: An accurate neural solver for PDEs on million-scale geometries. In Aarti Singh, Maryam Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix Berkenkamp, Tegan Maharaj, Kiri Wagstaff, and Jerry Zhu, editors, *Proceedings of the 42nd International Conference on Machine Learning*, volume 267 of *Proceedings of Machine Learning Research*, pages 41432–41449. PMLR, 13–19 Jul 2025.

[73] Hang Zhou, Haixu Wu, Haonan Shangguan, Yuezhou Ma, Huikun Weng, Jianmin Wang, and Mingsheng Long. Transolver-3: Scaling up transformer solvers to industrial-scale geometries. In Tong Zhang, Miroslav Dudik, Martin Jaggi, Alekh Agarwal, Sharon Li, Dale Schuurmans, Jerry Zhu, Felix Berkenkamp, Hanze Dong, and Alberto Bietti, editors, *Proceedings of the 43rd International Conference on Machine Learning*, volume 306 of *Proceedings of Machine Learning Research*, pages 166009–166030. PMLR, 06–11 Jul 2026.

[74] United Nations Economic Commission for Europe. Regulation No. 137 – uniform provisions concerning the approval of passenger cars in the event of a frontal collision with focus on the restraint system. E/ECE/324/Rev.2/Add.136/Rev.2 – E/ECE/TRANS/505/Rev.2/Add.136/Rev.2, as amended by Amend.1–5, 2024. Revision 2 (12 September 2023); 03 series of amendments in force since 15 June 2024 (Rev.2/Amend.5, 29 July 2024). 04 series of amendments (ECE/TRANS/WP.29/2024/119) adopted November 2024, in force 12 June 2025; Supplement 1 to the 04 series (ECE/TRANS/WP.29/2026/68) adopted June 2026.

[75] United Nations Economic Commission for Europe. Regulation No. 94 – uniform provisions concerning the approval of vehicles with regard to the protection of the occupants in the event of a frontal collision. E/ECE/324/Rev.1/Add.93/Rev.4 – E/ECE/TRANS/505/Rev.1/Add.93/Rev.4, as amended by Amend.1–3, 2024. Revision 4 (29 December 2022); 05 series of amendments in force since 15 June 2024 (Rev.4/Amend.3, 25 September 2024; authentic text ECE/TRANS/WP.29/2023/107). Supplements 1 and 2 to the 05 series adopted November 2024 and June 2026 (ECE/TRANS/WP.29/2024/132, ECE/TRANS/WP.29/2026/65).

[76] Anoop Upendran, Joseph Knuth, Giri Krishnappa, and Arunsankar Punnaiappan. A procedure for validation of a full e-vehicle CAE model with physical tests for passive safety applications. In *Symposium on International Automotive Technology (SIAT 2026)*, number 2026-26-0411 in SAE Technical Paper Series. SAE International, 2026.

[77] Yannis Voet, Espen Sande, and Annalisa Buffa. A theoretical analysis of mass scaling techniques. , 76(2):469–492, 2025.

[78] Shen R. Wu and Lei Gu. . Wiley, Hoboken, NJ, 2012.

[79] Ying Yang, Guangyao Zhao, and Jianwei Di. Analysis of vehicle’s frontal crash based on structures’ section forces. In *2006 7th International Conference on Computer-Aided Industrial Design and Conceptual Design (CAIDCD)*, pages 1–4, Hangzhou, China, 2006. IEEE.

[80] Han Yang, Chenxi Hu, Yichi Zhou, Xixian Liu, Yu Shi, Jielan Li, Guanzhi Li, Zekun Chen, Shuizhou Chen, Claudio Zeni, Matthew Horton, Robert Pinsler, Andrew Fowler, Daniel Zügner, Tian Xie, Jake Smith, Lixin Sun, Qian Wang, Lingyu Kong, Chang Liu, Hongxia Hao, and Ziheng Lu. : A deep learning atomistic model across elements, temperatures and pressures, 2024.

[81] Claudio Zeni, Robert Pinsler, Daniel Zügner, Andrew Fowler, Matthew Horton, Xiang Fu, Zilong Wang, Aliaksandra Shysheya, Jonathan Crabbé, Shoko Ueda, Roberto Sordillo, Lixin Sun, Jake Smith, Bichlien Nguyen, Hannes Schulz, Sarah Lewis, Chin-Wei Huang, Ziheng Lu, Yichi Zhou, Han Yang, Hongxia Hao, Jielan Li, Chunlei Yang, Wenjie Li, Ryota Tomioka, and Tian Xie. A generative model for inorganic materials design. , 639(8055):624–632, 2025.

[82] Zhi-Hua Zhong. . Oxford Science Publications. Oxford University Press, Oxford, 1993.

[83] Juner Zhu, Tomasz Wierzbicki, and Wei Li. A review of safety-focused mechanical modeling of commercial lithium-ion batteries. , 378:153–168, 2018.

[84] Thomas Zink, Frank Burbulla, and Thomas Böhlke. Numerical calibration of stress-state-dependent regularization for ductile failure in shell elements. , 339:114124, 2026.

[^1]: \[23\]

[^2]: \[59\]

[^3]: CarCrashNet does not report its vehicle output rate; we assume the same 5 ms stride.

[^4]: Armadillo also takes connector information, e.g. spot welds, as additional input. For the chosen geometry the connectors are identical across all design variants, so they carry no information about the design changes the models must learn. The accuracy differences in Figure 9a therefore cannot be explained by the variation in connector inputs.

[^5]: The finer-mesh threshold is stricter because a coarse version of the same vehicle is part of the pretraining corpus, which makes this task easier than adapting to an entirely new vehicle.

[^6]: Since Crashtral already meets the threshold at the smallest budget tested, the multiplier is a lower bound.

[^7]: GPU costs are excluded; they are small compared with the CPU cost of the simulations.

[^8]: On <span style="color: pickup">Pickup 3</span>, training from scratch is still at 5.2% after 250 simulations, so its value extends the fitted learning curve.

[^9]: Unlike \[3\], we do not discount excess parameters, for simplicity.

[^10]: We fit a Bradley–Terry model to all games jointly and convert the fitted strengths to the Elo scale. Unlike sequential Elo updates, this does not depend on the order in which games are played. Details in Section G.

[^11]: Moreover, scaling the baselines to our model’s parameter count is not feasible when training on the full mesh: at size L and M, every baseline exceeds the memory of a single GPU
