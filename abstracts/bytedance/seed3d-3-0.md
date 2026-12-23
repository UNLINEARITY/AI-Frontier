# Introducing Seed3D 3.0: Finer Detail, More Control

[Official source](https://seed.bytedance.com/en/blog/introducing-seed3d-3-0-finer-detail-more-control)

## Introducing Seed3D 3.0: Finer Detail, More Control

3D generation is increasingly used in real-world production, including physical simulation and industrial design. Creators need more precise geometry and textures, as well as greater control over generation and editing, so they can quickly preview designs and refine specific parts of a model as they work.

That is why we are officially launching Seed3D 3.0, our new 3D generation foundation model. Compared with Seed3D 2.0, it delivers finer geometry and more detailed textures and materials, with up to 4K geometry resolution and texture resolution up to 8K. With multi-view reference inputs and part-level refinement, Seed3D 3.0 gives creators more control over generation in real workflows.

This release focuses on three areas: Finer geometry and more complete structural reconstruction: Seed3D 3.0 supports up to 4K geometry resolution and offers five geometry thinking effort settings that balance fast previews with fine-detail work. The model also accepts one to six reference images, with side and back views providing the information it needs to reconstruct an object’s structure more completely and accurately. Clearer textures, more realistic materials: Seed3D 3.0 further improves texture clarity and material quality, offering 4K and 8K PBR texture options to balance detail with generation cost. The model can also use multi-view reference images to accurately reproduce the color scheme, patterns, and text on every side of a 3D asset. More precise part decomposition, with refinement for selected parts: Seed3D 3.0 improves semantic splitting of complex objects, more accurately identifying which parts should be separate components. It also improves completion in occluded areas and can refine selected components independently, so creators can make repeated local adjustments in real design work.

The API of Seed3D 3.0 is scheduled to launch on BytePlus. We welcome you to try it out and share your feedback.

This character was generated at Ultra geometric precision and then 3D printed. The "Seed3D v3.0" lettering on its chest armor is clearly legible, and the relief of the surrounding ornament is easy to see. The braids and the engravings on the hammer face retain their intricate shapes and layers.

![remote-media-1797230105443.png](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ff/ff18e552f4dd133903b56e54716f1fcbd61f00016c9bebcd95334531cc76c10f.png)

To evaluate geometry generation, we built an internal test set covering characters, hard-surface objects, and complex machinery. We invited 120 professional evaluators with 3D modeling experience to compare Seed3D 3.0 with five leading 3D generation models, in pairwise comparisons, with every model running at its own highest precision setting. Seed3D 3.0 had a higher preference rate than the other models, meaning evaluators more often judged its outputs to be better. It was particularly effective at reconstructing complex surface details, capturing the layers of relief patterns and subtle variations in curved surfaces.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/47/47dfd37632ad433bfe7e56d0f7cc9579b96105efd8794571e1cbc53f323f8e91.png)

Share of professional evaluators who preferred Seed3D 3.0 over each comparison model in geometry generation

Seed3D 3.0 also outperformed the baselines in texture and material generation. Using the same reference images, 120 professional evaluators compared each baseline’s outputs at its default texture resolution with Seed3D 3.0’s outputs at the matching resolution. They assessed three criteria: how completely and accurately they reproduced colors, patterns, and text on every side; how consistent the textures were across views; and how detailed and realistic the materials looked. Seed3D 3.0 removed baked-in lighting more cleanly, reproduced details from different reference views more accurately, and generated more realistic materials.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/55/5570499c03bf1f9e76bb103bafe8288e614db33f01b7b413fd46098776f79e91.png)

Share of professional evaluators who preferred Seed3D 3.0 over each comparison model in texture generation

In the part decomposition and completion evaluation, reviewers assessed whether the splits made sense, whether occluded surfaces were completed naturally and in full, and how usable the results were in a production pipeline. Seed3D 3.0 outperformed the other models overall, particularly in producing clean edges and splitting objects into appropriate components, reducing the cost of manual rework.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/fe/fe206925ba33258b80d08b92596f0613b36d24043b0084c50ebbd51aee528446.png)

Share of professional evaluators who preferred Seed3D 3.0 over each comparison model in part decomposition
