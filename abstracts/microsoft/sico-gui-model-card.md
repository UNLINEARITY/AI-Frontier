# Sico-GUI model card (0.8B / 2B / 4B / 9B)

[Official source](https://huggingface.co/microsoft/Sico-GUI-9B)

## Sico-GUI-9B

An agent's interaction experience can become training data for a model you own and keep improving.

In the Sico project, we explore Data–Model Co-Evolution—a closed-loop approach in which the model's interactions shape the next round of data, and the updated data refines the model for the next round. Repeating this loop lets data and model evolve together. We validate the approach in the GUI domain (paper) and release the Sico-GUI family at four sizes: 0.8B, 2B, 4B and 9B.

Sico-GUI-9B is a multimodal GUI agent for Android. It observes the phone through screenshots and acts on the user's behalf by emitting structured actions—tap, type, scroll, navigate, answer—to complete tasks end-to-end. It is fine-tuned from Qwen3.5-9B over seven rounds of data–model co-evolution.

![Sico Data–Model Co-Evolution](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/17/171917c94bf688eab1b3905715f01804d558a698090f9a3a30c4637dbfaa8520.png)

Each training round couples two processes: a stronger model explores further and produces more trajectories, which enrich each app's State Machine Graph (SMG) and yield more tasks and training data for the next round.

Task success rate (%) on AndroidWorld (116 tasks). Sico-GUI scores are the mean of three evaluation runs of the final checkpoint; Base scores are the mean of three runs.

![Sico-GUI-9B AndroidWorld success rate by training round](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/04/04def6942da20a4ba29b68085718599e511d13ca409a27970c62d25a94d95c7f.png)

Success rate of Sico-GUI-9B on AndroidWorld across the seven training rounds (selected checkpoint of each round):
