---
id: google:imagen-video-high-definition-video-generation-with-diffusion-models
title: Imagen Video: High Definition Video Generation with Diffusion Models
source_url: https://arxiv.org/abs/2210.02303
source_sha256: e88386e3c0fc1df8d49ae7259ea2a4d09153b6a0fe08b72cd5de5723e7a8a450
ocr_sha256: 71e08a98ab77e8099d8163dd8ddb44d82e8b5d1a8423c7775be59024ac890c4b
---

# IMAGEN VIDEO: HIGH DEFINITION VIDEO GENERATION WITH DIFFUSION MODELS

Jonathan Ho, $^{*}$ William Chan, $^{*}$ Chitwan Saharia, $^{*}$ Jay Whang, $^{*}$ Ruiqi Gao, Alexey Gritsenko, Diederik P. Kingma, Ben Poole, Mohammad Norouzi, David J. Fleet, Tim Salimans $^{*}$ Google Research, Brain Team

{jonathanho, williamchan, sahariac, jwhang, ruiqig, agritsenko, durk, pooleb, mnorouzi, davidfleet, salimans}@google.com

## ABSTRACT

We present Imagen Video, a text-conditional video generation system based on a cascade of video diffusion models. Given a text prompt, Imagen Video generates high definition videos using a base video generation model and a sequence of interleaved spatial and temporal video super-resolution models. We describe how we scale up the system as a high definition text-to-video model including design decisions such as the choice of fully-convolutional temporal and spatial super-resolution models at certain resolutions, and the choice of the v-parameterization of diffusion models. In addition, we confirm and transfer findings from previous work on diffusion-based image generation to the video generation setting. Finally, we apply progressive distillation to our video models with classifier-free guidance for fast, high quality sampling. We find Imagen Video not only capable of generating videos of high fidelity, but also having a high degree of controllability and world knowledge, including the ability to generate diverse videos and text animations in various artistic styles and with 3D object understanding. See imagen.research.google/video for samples.

![](images/1c7d0e2bcc242f8e14eb65c6fcd19ae8e1331c7c41f5dc580df276a68e11ab7b.webp)

![](images/4a9168441b65dbdcb17848ae69196cade835e29b3096c60c9b50f624a5cea45f.webp)

![](images/d0ecabf84e65905ebbd8dc384a5ac0f695233b9000f88a72f460a37424d327bf.webp)

![](images/894034bf1bbe8263d050288d72db6fc1daacd83d6bfde1b801f9836855a4b378.webp)

![](images/68486f3f231434cc41cfbc5d0e4069bb498ea0a6a2ff378ed7ebd2e8b0cba9c6.webp)

![](images/60a29b0358fd66d3e791f8b56bded6532f1244927dc4836f4a5263acdc4241e1.webp)

![](images/fae2d69d79196c4de527ecc4e1616d6abefe7a54e63cfa61c2b47032cae5dee5.webp)

![](images/2453a68fc2d1ddf4fb0c3b39ae6c5fa751210cefa3bd28177dac2665d327aa85.webp)  
Figure 1: Imagen Video sample for the prompt: “A bunch of autumn leaves falling on a calm lake to form the text ‘Imagen Video’. Smooth.” The generated video is at $1280 \times 768$ resolution, 5.3 second duration and 24 frames per second.

## 1 INTRODUCTION

Generative modeling has made tremendous progress with recent text-to-image systems like DALL-E 2 (Ramesh et al., 2022), Imagen (Saharia et al., 2022b), Parti (Yu et al., 2022), CogView (Ding et al., 2021) and Latent Diffusion (Rombach et al., 2022). Diffusion models (Sohl-Dickstein et al., 2015; Ho et al., 2020) in particular have found considerable success in multiple generative modeling tasks (Nichol & Dhariwal, 2021; Ho et al., 2022a; Dhariwal & Nichol, 2022) including density estimation (Kingma et al., 2021), text-to-speech (Chen et al., 2021a; Kong et al., 2021; Chen et al., 2021b), image-to-image (Saharia et al., 2022c;a; Whang et al., 2022), and text-to-image (Rombach et al., 2022; Nichol et al., 2021; Ramesh et al., 2022; Saharia et al., 2022b).

Imagen Video

![](images/fb67127035207d8805a8e6105cb926f2cbf70a9c013a487529f207c53c739568.webp)  
Imagen Video

![](images/d83b5ccee67053dcee3adc0806846d41e9a3ec13e4b024b0fe906add3c9031d5.webp)  
Imagen Video  
Imagen Video  
Imagen Video  
A colorful professional animated logo for 'Imagen Video' written using paint brush in cursive. Smooth animation.

![](images/006e7ca847768eaf9eef86e2b3f9618a0664d715be0b4717fb91d292e4ceaf06.webp)

![](images/ef08cd522cf9bc6c2a4809d7883d33c9ccf43de9ee1c271c2d5911d8eba315e6.webp)

![](images/a4cf26d860a710005bd86f64f4565a26216a4d2dc13567730265723770545f39.webp)

![](images/a69b9de70014c541e3570e8b26392adb0de22dc8ef167f8872a543204956e9a7.webp)

![](images/be6af706c1479acb443990692ddbc3f253769c2e378db388e0c67c2b08a755b3.webp)  
Blue flame transforming into the text “Imagen”. Smooth animation

![](images/eb68472ec3f273060d7f8fcbac9e5db0151e84440231799a827862a42fe5ee9e.webp)

![](images/5522d67b383639d590c67963713bdf5839a2aeef0e1937ab2c143296965c423d.webp)

![](images/593655dfeb9a2218c1326ad9a9e246e229e10c11993faad6c0cb8aadbaea58b3.webp)

![](images/a2e07175f3763221f5fec942c2e270ee70bd18c01f8841c59ef728ca84217740.webp)

![](images/c7b86cf08c46acdcf02916a37951e6b4e6f228b3efac9d07cf0024ccbd1c5be9.webp)  
Wooden figurine surfing on a surfboard in space.

![](images/522b8bb7b8a19a7e5aa73ac9ff806a5ed3d140b04c6c391d04264a6a3dce927f.webp)

![](images/0072d3aacbb5556b47ef5e541186c5e80e87d6880c53c8bb55a8dc2a123360b7.webp)

![](images/982c88131018a09752746e50477c2cd7f230de9d09c745daf3c646da52885c9f.webp)

![](images/94d8dceac6c5f23b5f6e2d1715e4eafd48b137b6b2ce5b1f1d4adf098e7e1a21.webp)  
Balloon full of water exploding in extreme slow motion.

![](images/cef2385077994881382611fc215c1d36feee418cb4e435cd82fcd0ecf1ab296e.webp)

![](images/917034674146613927165f660856264f149e4f2cde20d533cdb80871e97ee7e3.webp)

![](images/53ed4f1e67bcbda960109b2b582eb864766b2463b4e991d8009056dfb86fc337.webp)

![](images/c82a7edb92b1bedd99c239d02c5a4dfa57cbc93e10d0f182ac9da86cf9738751.webp)  
Melting pistachio ice cream dripping down the cone.

![](images/f20232b462176be49c12be3a89093c6cdfda03bcf7ac2245b75392034703f0cb.webp)

![](images/a41fdb7c0bab1445f1869a25a8559b75a6d625570effe0038ebc63a15ac264af.webp)

![](images/eb03c153eb98270035c244e1ab3e9a6194c2a916a26b9dc63af82d07f083007e.webp)  
Imagen Video

![](images/5b8c6d79f03901bc514be80409926dcaee3d5089b2fd9104843ad36bc2229863.webp)

![](images/3c4cb10256c9257c2af9ae20307f6cbc61999969c4213c00c2bce8dd4e409551.webp)  
A british shorthair jumping over a couch.

![](images/b6f03cf67c935264325245a7f978eed78444297cfe35a99263b098135d745e5b.webp)

![](images/f8e0de971ed75819c05e5d7a078143cc396830bd0ca2dd0c3a502cb7e4f64316.webp)

![](images/11e6956c7759001f1bc28d9fab3c4be379de645fdca2aa33e1342e1870a4a97e.webp)

![](images/f1a93436cc300b20b6f63d9fead9d1273277ffbd742ae774f5a3b3082aaa6a8b.webp)

![](images/c6436c8e0b493e7ac5afe70af8f397e94ca639dc95320db7d2c1433cb62c9ecf.webp)  
Coffee pouring into a cup.

![](images/4b56a8e8d467b9e4a16db270ef7799a9fb2babfb04871e5ecb2bdac00ed154f8.webp)

![](images/bc168e4eda45a38b69e2420d17fa58238d0aba204395b3fc41152089840b9a8c.webp)  
Figure 2: Videos generated from various text prompts. Imagen Video produces diverse and temporally-coherent videos that are well-aligned with the given prompt.

![](images/4ac43f04d6628e87e5814e0e41f93f75808fe097dd14f0b22d31139a708aceb0.webp)

![](images/d103c38e471020ca99804e2cc26427e78631e10ad633196229753ec3ea6e1aed.webp)

![](images/9f8d1f30777e62aaa85e911873de687332bfb13bdf275fabde05f56d766c4ce4.webp)  
A small hand-crafted wooden boat taking off to space.

![](images/fbc89b4ac1b369d158bef62e4fae7abdf0bcfd82e7b70ff5e69106fbd9751941.webp)

![](images/376a56ee37efcf755cb3836b2ef91883b32a0a6c27b21140e59e363b7ce2f183.webp)

![](images/c3ceb75c926ae54d08bf8db5cdecd7b6178e2d5aa48deec2cd5d40b7d403d1b4.webp)

![](images/0ab2850fa1f23f8f685aaf3836a0cb873d690ef993d65c4d7869b2598d77eac5.webp)

![](images/91b0d05e9c97816f26a8b299af1e04164e739c7bc8f06db40c8d9309511206d3.webp)

![](images/b247336c69b3c6e9de42ce53ad190446e1a7e067f9c70bf6b45928c1409ee8f0.webp)

![](images/0051d8c88c6eff330fe971446d672d002fac43cf57f4d6d8d701062964541977.webp)  
A person riding a bike in the sunset.

![](images/68c7b77b2c039a70cac8fe76eb4c3741580789eb3e7df96decf0fe5a7425cfa5.webp)

![](images/53f2fb4c7b68142708f4d74c66182b0592ff47cc9b4830eea10d50378af6d000.webp)

![](images/76a1abe3ba1b02f7a50abefa590e6b99ed3ca9cb3fd7d5bd14bfa555ed8fab43.webp)

![](images/83cfd50e1f3430ca0b0ac0b7abf3cb6be3c2e6a87c3afed15c325ffce3b965a1.webp)

![](images/a30260f94b64504c741fe895464632809d815cc484730c2922c90068f89ee4af.webp)  
Drone flythrough interior of Sagrada Familia cathedral

![](images/229a0bf3611972162bc2eebf7744a387649b558ae5efd25a885e5f1000286fd7.webp)

![](images/8dd89865df1b4c9f310e851666d509d9d2f450e855a7fd2adc47260bb215e14a.webp)

![](images/0f175153ae8716cfd88138daee1d1d0976ad4cc527c95ba5f37e3eda8af87d4f.webp)

![](images/d529fa076102974f62189e8beca33e58fd8b417116f49e3b8b2b57ac1116fb48.webp)  
Wooden figurine walking on a treadmill made out of exercise mat.

![](images/a3968b221f212d0cc5ebd26ce190da4c13d5fe279c484ab67d459eddbc187dc9.webp)

![](images/90238bc06ebc33f52b84a7afef64e518888a2c017aa8db41d13c3cfdbb566289.webp)

![](images/c5305703f6ee9044bc21ebc9e86e8fe2989af1d47e4b449ce945977360bb6719.webp)

![](images/d10d1e5d965ab8f27c0d442440418321209f99e09e2dbc8eb8a1f490cd74e0a7.webp)

![](images/15d026fee708e5735f39d0fab2b0034ff322274ea4328e35ae6d9ffded5518fd.webp)  
Origami dancers in white paper, 3D render, ultra-detailed, on white background, studio shot, dancing modern dance.

![](images/ed6821ae0ea1e1008cdbc2cc7dbcefbc705213cae16b9c3b9cc182177851a0c2.webp)

![](images/227365e45a537e9d9a14487f9296c51ddb8a27d06c1367c89bd2b1d388661ce9.webp)

![](images/99ccf922be4e592401a476f95c1feb78fb059e56b01d3d0dbc8b65edab090d22.webp)

![](images/e66f3a0f4b8daff7e5d5f0bbb8df005278daa59e3743032f0370c14744ab26bb.webp)

![](images/6896f677392622edde9b9ed4378c27ba6867c5c947ef77f4c64885de95f0040a.webp)  
Campfire at night in a snowy forest with starry sky in the background.

![](images/cba50ebaddb8578bead780c7e620b7591a784f367e0db95ed626ffcb2ba4ae6d.webp)

![](images/f8ae01668c827914f423610d762aeb547e06ca0a5ce91b0dd8a332ce0a2181ec.webp)

![](images/a71643bb4f800bc5c92ec71031c8a2e104ac7769039f371e3f05036c9278a8d7.webp)

![](images/1e77e2ddec123b04c1a799323543ce5502e1d278cc407f5ee766652053a809a8.webp)  
An astronaut riding a horse.

![](images/7676b69bb6f3440be399b318ad4a067503cd2dd7f59b5d54b86c98a66eab05c0.webp)

![](images/923c8b2d6b24cf53eeedbd5cf86425c14de38fb71bff863077590aabf83e88fc.webp)  
Figure 3: Videos generated from various text prompts. Imagen Video produces diverse and temporally-coherent videos that are well-aligned with the given prompt.

Imagen Video

Imagen Video

Imagen Video

![](images/bc98cf992aa750f0f48c1d087a49fdb7465db5de1d64a67492c18279297e6c9c.webp)

![](images/813886bcc49cfdceb90e357fd03b89da0e1cd8fa45bd9099fe67adca4e7b6861.webp)

![](images/b57bfc175b829455a09517b57429aef9c288bf780731b35fe0c42ccf674f8b3b.webp)  
A person riding a horse in the sunrise.

![](images/cf3b1664735ce6e3958e63efb0c6eb64dd9ec035968b70d62f370a931be94a1f.webp)

![](images/78579ddc192d21ccdc5b7e3d233182f85c35e52d5d0693eb893f71671190f5b1.webp)

![](images/b43c00aea449e51f9f83f40df43be5055e79b174e21fb6be3e38aac9d33f9ddf.webp)

![](images/e09b6d7e5b43639fbf998769c1b5b5492cf553703a4c43edece60fc6810d4362.webp)

![](images/0fb6e728f062d588ebf7ae45ae608dca22fdcff089259cf205aeb2a106056c8a.webp)

![](images/be1b599cd1b495a0c4455cd3989f5a4e2de38bfc0daac1a065010fde0ce6f895.webp)

![](images/619613607060051192a963d559dded64691ee84567839dd345bbd7465a53bca8.webp)  
A happy elephant wearing a birthday hat walking under the sea.

![](images/452b4e6ccc9571827600c3fe7efbe841543c8d8143a61a0c26dba6295be9a8a2.webp)

![](images/676b50c6875e8f5f58d2b4b9bd07f31571bd3c4d3a47f452453c9a5750da78d4.webp)

![](images/b83c244c5496a622ec111a488b26cdc7664686c7ef80bf01627b65f7c6a317d5.webp)

![](images/ac333e410cecf96c95df5211c04b24ddf4ca963f22215ca9c1907f299317e8b8.webp)

![](images/b934c6dcdec59fa8b463bd9090f930fd8a196997b3d6c523dcb51616c6f0be3d.webp)  
Studio shot of minimal kinetic sculpture made from thin wire shaped like a bird on white background.

![](images/bee5d79e29dd3724900f374b52a8cdf9092f95e40ac18292215c0d253032adce.webp)

![](images/f7262f58bd56b10af73db6081a97a955f49638d498e0d4b9fc54c77663d4293d.webp)

![](images/5d7798582261355d7779b86dc03c741d8757c3f42e8d8c42aeb2f19a029fbaaa.webp)

![](images/3da5a9f758eca46e42986f51860cc1d166131d01820b530fabb24285a9fb3b5c.webp)  
Imagen Video

![](images/749f985fd4ce3b2dbb8c996de8de255e16d2f609118823bd27f70e3fca17e179.webp)  
A bunch of colorful candies falling into a tray in the shape of text 'Imagen Video'. Smooth video.

![](images/5c4a05252c00fd9f7e7e0cd83d7e6c2494f8adf468ea4fe9ea03776aa5e25dd6.webp)

![](images/ca149d7e5c160804ce3825380e029e3678148aefb1df19974a41fc0d01fc3f5a.webp)

![](images/852f4569eede6b09cb00fd4a709c87e7641e825ace22eb0e62043094b088d84e.webp)

![](images/3917abeb84ef451229a9baf108077acb70a1b15cc90d8d23219019b3e84201f9.webp)

![](images/9285027e037965fcc6dc59a21f50869ee2c50ef3920193ad3c4e0c14dc3eac6e.webp)  
A group of people hiking in a forest.

![](images/37e6ee5aba370901f9a34136e50cfcd62580ab1d9f18974885e06d27b33f62b9.webp)

![](images/21bcecb8c084ca689a806e5bb840f9fb19df511ceba4f1a246c6a8675ae0a6c4.webp)

![](images/56f03352bca4e8a8b2372194754fc1099782464065b732039852af04afb76a2a.webp)

![](images/979374d20d98a9549beb9e211c547e9941d27c423f90b0d653831a99927bd0f9.webp)  
A goldendoodle playing in a park by a lake.

![](images/b39c23d3472c663fa93c9e646bb47f6abcc101af4891c6bbd6f2d3c38ced43ef.webp)

![](images/1adffca7e694c007d05c3f22e2ebb77e0ce81629db71bef44a9190a0430c64a2.webp)

![](images/4bff8aa73419e0ba5ea6b4f763cc22ea73212edfd04a0a21d7850783a391793c.webp)

![](images/4e0fddb4008ed39da77bcd620bc006e37597fbd7a88db9562c2b8fb65b3ab768.webp)  
Incredibly detailed science fiction scene set on an alien planet, view of a marketplace. Pixel art.

![](images/640e23daf71aa60bff66861d856fe6c40be53a83c7a81a40b7ab017f29553c1b.webp)

![](images/ca8ff06dda33f9c9d8549f53ea0f1c0cda47aa5734e798309d01ff8bc7d40afa.webp)

Figure 4: Videos generated from various text prompts. Imagen Video produces diverse and temporally-coherent videos that are well-aligned with the given prompt.

![](images/ac810f7690d2a19a45679ba23164433ef79d961cfc73c31788af0592057d5dc3.webp)

![](images/76337e93c318883f05425f1387335bb33ea89ba1f85fe6b34c6a8744f0c4cc4e.webp)

![](images/5c8a19757dfc05eba250c0dcc6449fc76a8ab090c1d8d4987bb71ef535fb68d0.webp)

![](images/fa757df9e2964eccb5109fe9fd515c8626a64dd2c12804d20c562f1e91916c76.webp)

![](images/989b35468733899b6fc71986a77d786a297f5b00009a1b2a0267d14ffacd1461.webp)  
A bunch of autumn leaves falling on a calm lake to form the text 'Imagen Video'. Smooth.

![](images/7165a41e24793c90698e1fd8a97b7414a7992b4577258140251b769a0bab2484.webp)

![](images/095c169b5aa94481b8dd04db098087054499cc08f63542c68426f56c67319684.webp)

![](images/cd0bedd7a7e0d24687be022a034b8a14b75bb96a620331067b7615fe1d64ea9b.webp)

![](images/e57e1a7636fbc5727a6301ae9aef1b78274f652470c410ada5a834b917205fc8.webp)

![](images/0c88753b3a52a606595263730f7c83dd398d06dc1deca22068ac016f4ed12ad8.webp)

![](images/f7a9d624f0fd6dbe1194022b696e6a7b10713d3bcf693e199e1e02642eed9677.webp)  
Pouring latte art into a silver cup with a golden spoon next to it.

![](images/5b24bff2d05a6488ed78a4ba25c85b03af13445ee48b5675901ba712468266b5.webp)

![](images/af7397cf454a6efbd2c4465975225d25a2951680decfa828d3939ea8a3c98668.webp)

![](images/6f740c325da3672e110d563a4b881385f4dacce8886325e892b7b2b0d3e12972.webp)

![](images/88512a4db05c6154b839269da3f89832e91cc34c8d0aa7342ff4b62a6e53a151.webp)

![](images/7970098fd041bae3fca7b88d7daa8933d41028482e2af2d62225741cda844171.webp)  
Shoveling snow.

![](images/c1bfd7690f7ff3fedb04d2c92348aa6b45df49ee5ae97e8a4413030230099550.webp)

![](images/f179a34915b8578eded39bf645cdf640fb5040f335cc7349fde38eb1371578f0.webp)

![](images/c90394149203d2012405c6a095e2639a8eaa94dc3da5a59125a28bd8f6ff0714.webp)

![](images/29fadd60b4b9d3a27562969287e17d82f4369f0d02a0efe27ff65b327c17d3d9.webp)  
Drone flythrough of a tropical jungle covered in snow

![](images/74c772444f0153323d5c83cce5670180bb807bbf032935a8bf0f2658326caba2.webp)

![](images/72586b5f062012b1b1482392bcd502a45f9108fb22c183d558b153656a641e93.webp)

![](images/89ea12626f6ce8e1af257da1c59dea7f0f59133e7f668676c6e4b5e21f5ac5a0.webp)

![](images/68f3d09ff0b166919db4bf25b1b711099fdb1c656757cd2cb24912dec64e83fa.webp)

![](images/6742165adb5666b3224e1fdb2c9f4ca526c65dd45927db75afeac7b5d3661a88.webp)  
A beautiful sunrise on mars, Curiosity rover. High definition, timelapse, dramatic colors

![](images/2e3dd04a386c0575402b2992eaa9e8f9be11edaa474bc9834acb55785897ca9e.webp)

![](images/9e1c935120a34799058d5f0f4daa01f87510396f811d9d275f3e0f01af90c52e.webp)

![](images/b4af39ad98e7084caf167061c1d9b07765e23e7c0ab89642392394e8fdbbf6bc.webp)

![](images/1f6916057dedf3001e2227e03e8cc93b0d62c08801857c7c904574d20e0c52b2.webp)

![](images/adb6a9bc941518e432d3afeb59565d70df158804b183c33ac299609818680071.webp)  
A shark swimming in clear Carribean ocean.

![](images/6f30d4d7afa4dc54cb0811e09cb1a6f275614124e6a54b2ae3cfe8d72b8323ed.webp)

![](images/c9d7d871bfbee3ee44bd23be970e111fb90e8b51e1f7e0fac2d3d5c149c6d73f.webp)

![](images/c5c6a597f1fe9e7a7b8c303ee8a6e0ac8c7c61df1f98bccf5ad46fdcc366b2c8.webp)

![](images/9c63e595b3a55bab9d44951839236ace13ff5857e2687b38f2b3ab15f4957419.webp)  
A hand lifts a cup.

![](images/c30e0037ff2eb26f9aceff490bb7cb99ce130c4d4551a4f22a82b468dfd44b08.webp)  
Figure 5: Videos generated from various text prompts. Imagen Video produces diverse and temporally-coherent videos that are well-aligned with the given prompt.

Our work aims to generate videos from text. Prior work on video generation has focused on more restricted datasets with autoregressive models (Ranzato et al., 2014; Shi et al., 2015; Finn et al., 2016; Kalchbrenner et al., 2017; Babaeizadeh et al., 2021), latent-variable models with autoregressive priors (Mathieu et al., 2016; Vondrick et al., 2016; Babaeizadeh et al., 2018; Kumar et al., 2020), and more recently non-autoregressive latent-variable approaches (Gupta et al., 2022). Diffusion models have also shown promise for video generation (Ho et al., 2022b) at moderate resolution. Yang et al. (2022) showed autoregressive generation with a RNN-based model with conditional diffusion observations. The concurrent work of Singer et al. (2022) also applied text-to-video modelling with diffusion models, but built on a pretrained text-to-image model. Harvey et al. (2022) generates videos up to 25 minutes in length with video diffusion models, however the domain is restricted.

In this work, we introduce Imagen Video, a text-to-video generation system based on video diffusion models (Ho et al., 2022b) that is capable of generating high definition videos with high frame fidelity, strong temporal consistency, and deep language understanding. Imagen Video scales from prior work of 64-frame $128 \times 128$ videos at 24 frames per second to 128 frame $1280 \times 768$ high-definition video at 24 frames per second. Imagen Video has a simple architecture: The model consists of a frozen T5 text encoder (Raffel et al., 2020), a base video diffusion model, and interleaved spatial and temporal super-resolution diffusion models. Our key contributions are as follows:

1. We demonstrate the simplicity and effectiveness of cascaded diffusion video models for high definition video generation.

2. We confirm that recent findings in the text-to-image setting transfer to video generation, such as the effectiveness of frozen encoder text conditioning and classifier-free guidance.

3. We show new findings for video diffusion models that have implications for diffusion models in general, such as the effectiveness of the v-prediction parameterization for sample quality and the effectiveness of progressive distillation of guided diffusion models for the text-conditioned video generation setting.

4. We demonstrate qualitative controllability in Imagen Video, such as 3D object understanding, generation of text animations, and generation of videos in various artistic styles.

## 2 IMAGEN VIDEO

Our model, Imagen Video, is a cascade of video diffusion models (Ho et al., 2022a;b). It consists of 7 sub-models which perform text-conditional video generation, spatial super-resolution, and temporal super-resolution. With the entire cascade, Imagen Video generates high definition $1280 \times 768$ (width × height) videos at 24 frames per second, for 128 frames ( $\approx 5.3$ seconds)—approximately 126 million pixels. We describe the components and techniques that constitute Imagen Video in the following sections.

### 2.1 DIFFUSION MODELS

Imagen Video is built from diffusion models (Sohl-Dickstein et al., 2015; Song & Ermon, 2019; Ho et al., 2020) specified in continuous time (Tzen & Raginsky, 2019; Song et al., 2021; Kingma et al., 2021). We use the formulation of Kingma et al. (2021): the model is a latent variable model with latents $\mathbf{z} = \{\mathbf{z}_t | t \in [0,1]\}$ following a forward process $q(\mathbf{z}|\mathbf{x})$ starting at data $\mathbf{x} \sim p(\mathbf{x})$. The forward process is a Gaussian process that satisfies the Markovian structure:

$$
q (\mathbf {z} _ {t} | \mathbf {x}) = \mathcal {N} (\mathbf {z} _ {t}; \alpha_ {t} \mathbf {x}, \sigma_ {t} ^ {2} \mathbf {I}), q (\mathbf {z} _ {t} | \mathbf {z} _ {s}) = \mathcal {N} (\mathbf {z} _ {t}; (\alpha_ {t} / \alpha_ {s}) \mathbf {z} _ {s}, \sigma_ {t | s} ^ {2} \mathbf {I})\tag{1}
$$

where $0 \leq s < t \leq 1$, $\sigma_{t|s}^{2} = (1 - e^{\lambda_{t} - \lambda_{s}})\sigma_{t}^{2}$, and $\alpha_{t}, \sigma_{t}$ specify a noise schedule whose log signal-to-noise-ratio $\lambda_{t} = \log[\alpha_{t}^{2}/\sigma_{t}^{2}]$ decreases monotonically with t until $q(\mathbf{z}_{1}) \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$. We use a continuous time version of the cosine noise schedule (Nichol & Dhariwal, 2021). The generative model is a learned model that matches this forward process in the reverse time direction, generating $z_{t}$ starting from t = 1 and ending at t = 0.

Learning to reverse the forward process for generation can be reduced to learning to denoise $z_{t} \sim q(\mathbf{z}_{t}|\mathbf{x})$ into an estimate $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t}, \lambda_{t}) \approx \mathbf{x}$ for all t. Like (Song & Ermon, 2019; Ho et al., 2020) and most follow-up work, we optimize the model by minimizing a simple noise-prediction loss:

$$
\mathcal {L} (\mathbf {x}) = \mathbb {E} _ {\pmb {\epsilon} \sim \mathcal {N} (0, \mathbf {I}), t \sim U (0, 1)} \left[ \| \hat {\pmb {\epsilon}} _ {\theta} (\mathbf {z} _ {t}, \lambda_ {t}) - \pmb {\epsilon} \| _ {2} ^ {2} \right]\tag{2}
$$

where $z_{t} = \alpha_{t}x + \sigma_{t}\epsilon$, and $\hat{\epsilon}_{\theta}(z_{t}, \lambda_{t}) = \sigma_{t}^{-1}(z_{t} - \alpha_{t}\hat{x}_{\theta}(z_{t}, \lambda_{t}))$. We will drop the dependence on $\lambda_{t}$ to simplify notation. In practice, we parameterize our models in terms of the v-parameterization (Salimans & Ho, 2022), rather than predicting $\epsilon$ or x directly; see Section 2.4.

For conditional generative modeling, we provide the conditioning information c drawn jointly with x to the model as $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c}_{t})$. We use these conditional diffusion models for spatial and temporal super-resolution in our pipeline of diffusion models: in these cases, c includes both the text and the previous stage low resolution video as well as a signal $\lambda_{t}^{\prime}$ that describes the strength of conditioning augmentation added to c. Saharia et al. (2022b) found it critical to condition all the super-resolution models with the text embedding, and we follow this approach.

We use the discrete time ancestral sampler (Ho et al., 2020), with sampling variances derived from lower and upper bounds on reverse process entropy (Sohl-Dickstein et al., 2015; Ho et al., 2020; Nichol & Dhariwal, 2021). This sampler can be formulated by using a reversed description of the forward process as $q(\mathbf{z}_s|\mathbf{z}_t,\mathbf{x}) = \mathcal{N}(\mathbf{z}_s;\tilde{\boldsymbol{\mu}}_{s|t}(\mathbf{z}_t,\mathbf{x}),\tilde{\sigma}_{s|t}^2\mathbf{I})$ (noting $s < t$ ), where

$$
\tilde {\pmb {\mu}} _ {s | t} (\mathbf {z} _ {t}, \mathbf {x}) = e ^ {\lambda_ {t} - \lambda_ {s}} (\alpha_ {s} / \alpha_ {t}) \mathbf {z} _ {t} + (1 - e ^ {\lambda_ {t} - \lambda_ {s}}) \alpha_ {s} \mathbf {x} \quad \mathrm{and} \quad \tilde {\sigma} _ {s | t} ^ {2} = (1 - e ^ {\lambda_ {t} - \lambda_ {s}}) \sigma_ {s} ^ {2}.\tag{3}
$$

Starting at $z_{1} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, the ancestral sampler follows the rule

$$
\mathbf {z} _ {s} = \tilde {\boldsymbol {\mu}} _ {s | t} (\mathbf {z} _ {t}, \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t})) + \sqrt {(\tilde {\sigma} _ {s | t} ^ {2}) ^ {1 - \gamma} (\sigma_ {t | s} ^ {2}) ^ {\gamma}} \epsilon\tag{4}
$$

where $\epsilon$ is standard Gaussian noise, $\gamma$ is a hyperparameter that controls the stochasticity of the sampler (Nichol & Dhariwal, 2021), and s, t follow a uniformly spaced sequence from 1 to 0. See Section 3 for sampler hyperparameter settings.

Alternatively, the deterministic DDIM sampler (Song et al., 2020) can be used for sampling. This sampler is a numerical integration rule for the probability flow ODE (Song et al., 2021; Salimans & Ho, 2022), which describes how a sample from a standard normal distribution can be deterministically transformed into a sample from the video data distribution using the denoising model. The DDIM sampler is useful for progressive distillation for fast sampling, as described in Section 2.7.

### 2.2 CASCADED DIFFUSION MODELS AND TEXT CONDITIONING

Cascaded Diffusion Models (Ho et al., 2022a) are an effective method for scaling diffusion models to high resolution outputs, finding considerable success in both class-conditional ImageNet (Ho et al., 2022a) and text-to-image generation (Ramesh et al., 2022; Saharia et al., 2022b). Cascaded diffusion models generate an image or video at a low resolution, then sequentially increase the resolution of the image or video through a series of super-resolution diffusion models. Cascaded Diffusion Models can model very high dimensional problems while still keeping each sub-model relatively simple. Imagen (Saharia et al., 2022b) also showed that by conditioning on text embeddings from a large frozen language model in conjunction with cascaded diffusion models, one can generate high quality $1024 \times 1024$ images from text descriptions. In this work we extend this approach to video generation.

Figure 6 summarizes the entire cascading pipeline of Imagen Video. In total, we have 1 frozen text encoder, 1 base video diffusion model, 3 SSR (spatial super-resolution), and 3 TSR (temporal super-resolution) models – for a total of 7 video diffusion models, with a total of 11.6B diffusion model parameters. The data used to train these models is processed to the appropriate spatial and temporal resolutions by spatial resizing and frame skipping. At generation time, the SSR models increase spatial resolution for all input frames, whereas the TSR models increase temporal resolution by filling in intermediate frames between input frames. All models generate an entire block of frames simultaneously – so for instance, our SSR models do not suffer from obvious artifacts that would occur from naively running super-resolution on independent frames.

One benefit of cascaded models is that each diffusion model can be trained independently, allowing one to train all 7 models in parallel. Additionally, our super-resolution models are general purpose video super-resolution models, and they can be applied to real videos or samples from generative models other than the ones presented in this paper. This is similar to how Imagen's super-resolution models helped improve the fidelity of the images generated by Parti (Yu et al., 2022), which is an autoregressive text-to-image model. We intend to explore hybrid pipelines of multiple model classes further in future work.

![](images/9e471b94c9b20c14611091773d9c1256843cf71d3087ddfa4834d832a9aef476.webp)

Figure 6: The cascaded sampling pipeline starting from a text prompt input to generating a 5.3-second, $1280 \times 768$ video at 24fps. “SSR” and “TSR” denote spatial and temporal super-resolution respectively, and videos are labeled as frames×width×height. In practice, the text embeddings are injected into all models, not just the base model.  
![](images/5b7b26117e5c0642b8f0153484c3efa48ebf681ba75dd5c84b9ada81e2490772.webp)  
Figure 7: Video U-Net space-time separable block. Spatial operations are performed independently over frames with shared parameters, whereas the temporal operation mixes activations over frames. Our base model uses spatial convolutions, spatial self-attention and temporal self-attention. For memory efficiency, our spatial and temporal super-resolution models use temporal convolutions instead of attention, and our models at the highest spatial resolution do not have spatial attention.

Similar to Saharia et al. (2022b), we utilize contextual embeddings from a frozen T5-XXL text encoder (Raffel et al., 2020) for conditioning on the input text prompt. We find these embeddings to be critical for alignment between generated video and the text prompt. Similar to the findings of Saharia et al. (2022b), we observe evidence of deeper language understanding, enabling us to generate the videos displayed in Figs. 2 to 5.

### 2.3 VIDEO DIFFUSION ARCHITECTURES

Diffusion models for image generation typically use a 2D U-Net architecture (Ronneberger et al., 2015; Salimans et al., 2017; Ho et al., 2020) to represent the denoising model $\hat{\mathbf{x}}_{\theta}$. This is a multiscale model consisting of multiple layers of spatial attention and convolution at each resolution, combined with shortcuts between layers at the same resolution. In earlier work on Video Diffusion Models, Ho et al. (2022b) introduced the Video U-Net, which generalizes the 2D diffusion model architecture to 3D in a space-time separable fashion using temporal attention and convolution layers interleaved within spatial attention and convolution layers to capture dependencies between video frames. Our work builds on the Video U-Net architecture: see Figure 7. Following Video Diffusion Models, each of our denoising models $\hat{\mathbf{x}}_{\theta}$ operate on multiple video frames simultaneously and thereby generate entire blocks of video frames at a time, which we find to be important to capture the temporal coherence of the generated video compared to frame-autoregressive approaches. Our spatial super-resolution (SSR) and temporal super-resolution (TSR) models condition on their input videos by concatenating an upsampled conditioning input channelwise to the noisy data $\mathbf{z}_t$, the same mechanism as SR3 (Saharia et al., 2022c) and Palette (Saharia et al., 2022a): spatial upsampling before concatenation is performed using bilinear resizing, and temporal upsampling before concatenation is performed by repeating frames or by filling in blank frames.

Our base video model, which is the first model in the pipeline that generates data at the lowest frame count and spatial resolution, uses temporal attention to mix information across time. Our SSR and TSR models, on the other hand, use temporal convolutions instead of temporal attention. The temporal attention in the base model enables Imagen Video to model long term temporal dependencies, while the temporal convolutions in the SSR and TSR models allow Imagen Video to maintain local temporal consistency during upsampling. The use of temporal convolutions lowers memory and computation costs over temporal attention—this is crucial because the very purpose of the TSR and SSR models is to operate at high frame rates and spatial resolutions. In our initial experiments, we did not find any significant improvements when using temporal attention over temporal convolutions in our SSR and TSR models, which we hypothesize is due to the significant amount of temporal correlation already present in the conditioning input to these models.

Our models also use spatial attention and spatial convolutions. The base model and the first two spatial super-resolution models have spatial attention in addition to spatial convolutions. We found this to improve sample fidelity. However, as we move to higher resolutions, we switch to fully convolutional architectures, like Saharia et al. (2022b), to minimize memory and compute costs in order to generate $1280 \times 768$ resolution data. The highest resolution SSR model in our pipeline is a fully convolutional model trained on random lower resolution spatial crops for training time memory efficiency, and we find that the model easily generalizes to the full resolution during sampling time.

### 2.4 v-PREDICTION

We follow Salimans & Ho (2022) and use v-prediction parameterization $(\mathbf{v}_{t} \equiv \alpha_{t}\boldsymbol{\epsilon}-\sigma_{t}\mathbf{x})$ for all our models. The v-parameterization is particularly useful for numerical stability throughout the diffusion process to enable progressive distillation for our models. For models that operate at higher resolution in our pipeline, we also discovered that the v-parameterization avoids color shifting artifacts that are known to affect high resolution diffusion models, and in the video setting it avoids temporal color shifting that sometimes appears with $\epsilon$ -prediction models. Our use of v-parameterization also has the benefit of faster convergence of sample quality metrics: see Section 3.3.

### 2.5 CONDITIONING AUGMENTATION

We use noise conditioning augmentation (Ho et al., 2022a) for all our temporal and spatial super-resolution models. Noise conditioning augmentation has been found to be critical for cascaded diffusion models for class-conditional generation (Ho et al., 2022a) as well as text-to-image models (Saharia et al., 2022b). In particular, it facilitates parallel training of different models in the cascade, as it reduces the sensitivity to domain gaps between the output of one stage of the cascade and the inputs used in training the subsequent stage.

Following Ho et al. (2022a), we apply Gaussian noise augmentation with a random signal-to-noise ratio to the conditioning input video during training, and this sampled signal-to-noise ratio is provided to the model as well. At sampling time we use a fixed signal-to-noise ratio such as 3 or 5, representing a small amount of augmentation that aids in removing artifacts in the samples from the previous stage while preserving most of the structure.

### 2.6 VIDEO-IMAGE JOINT TRAINING

We follow Ho et al. (2022b) in jointly training all the models in the Imagen Video pipeline on images and videos. During training, individual images are treated as single frame videos. We achieve this by packing individual independent images into a sequence of the same length as a video, and bypass the temporal convolution residual blocks by masking out their computation path. Similarly, we disable cross-frame temporal attention by applying masking to the temporal attention maps. This strategy allows us to use to train our video models on image-text datasets that are significantly larger and more diverse than available video-text datasets. Consistent with Ho et al. (2022b), we observe that joint training with images significantly increases the overall quality of video samples. Another interesting artifact of joint training is the knowledge transfer from images to videos. For instance, while training on natural video data only enables the model to learn dynamics in natural settings, the model can learn about different image styles (such as sketch, painting, etc.) by training on images.

As a result, this joint training enables the model to generate interesting video dynamics in different styles. See Fig. 8 for such examples.

#### 2.6.1 CLASSIFIER FREE GUIDANCE

We found classifier free guidance (Ho & Salimans, 2021) to be critical for generating high fidelity samples which respect a given text prompt. This is consistent with earlier results on text-to-image models (Nichol et al., 2021; Ramesh et al., 2022; Saharia et al., 2022b; Yu et al., 2022).

In the conditional generation setting, the data x is generated conditional on a signal c, which here represents a contextualized embedding of the text prompt, and a conditional diffusion model can be trained by using this signal c as an additional input to the denoising model $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c})$. After training, Ho & Salimans (2021) find that sample quality can be improved by adjusting the denoising prediction $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c})$ using

$$
\tilde {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}, \mathbf {c}) = (1 + w) \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}, \mathbf {c}) - w \hat {\mathbf {x}} _ {\theta} (\mathbf {z} _ {t}),\tag{5}
$$

where w is the guidance strength, $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c})$ is the conditional model, and $\hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t}) = \hat{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c}) = \emptyset$ is an unconditional model. The unconditional model is jointly trained with the conditional model by dropping out the conditioning input c. The predictions of the adjusted denoising model $\tilde{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c})$ are clipped to respect the range of possible pixel values, which we discuss in more detail in the next section. Note that the linear transformation in Equation 5 can equivalently be performed in v-space $(\tilde{\mathbf{v}}_{\theta}(\mathbf{z}_{t},\mathbf{c}) = (1 + w)\hat{\mathbf{v}}_{\theta}(\mathbf{z}_{t},\mathbf{c}) - w\hat{\mathbf{v}}_{\theta}(\mathbf{z}_{t}))$ or $\epsilon$ -space $(\tilde{\epsilon}_{\theta}(\mathbf{z}_{t},\mathbf{c}) = (1 + w)\hat{\epsilon}_{\theta}(\mathbf{z}_{t},\mathbf{c}) - w\hat{\epsilon}_{\theta}(\mathbf{z}_{t}))$.

For w > 0 this adjustment has the effect of over-emphasizing the effect of conditioning on the signal c, which tends to produce samples of lower diversity but higher quality compared to sampling from the regular conditional model (Ho & Salimans, 2021). The method can be interpreted as a way to guide the samples towards areas where an implicit classifier $p(\mathbf{c}|\mathbf{z}_{t})$ has high likelihood; as such, it is an adaptation of the explicit classifier guidance method proposed by Dhariwal & Nichol (2022).

#### 2.6.2 LARGE GUIDANCE WEIGHTS

When using large guidance weights, the resulting $\tilde{\mathbf{x}}_{\theta}(\mathbf{z}_{t},\mathbf{c})$ must be projected back to the possible range of pixel values at every sampling step to prevent train-test mismatch. When using large guidance weights, the standard approach, i.e., clipping the values to the right range (e.g., np.clip(x, -1, 1)), leads to significant saturation artifacts in the generated videos. A similar effect was observed in Saharia et al. (2022b) for text-to-image generation. Saharia et al. (2022b) use dynamic thresholding to alleviate this saturation issue. Specifically, dynamic clipping involves clipping the image to a dynamically chosen threshold s followed by scaling by s (i.e., np.clip(x, -s, s) / s) (Saharia et al., 2022b).

Although dynamic clipping can help with over-saturation, we did not find it sufficient in initial experiments. We therefore also experiment with letting w oscillate between a high and a low guidance weight at each alternating sampling step, which we find significantly helps with these saturation issues. We call this sampling technique oscillating guidance. Specifically, we use a constant high guidance weight for a certain number of initial sampling steps, followed by oscillation between high and low guidance weights: this oscillation is implemented simply by alternating between a large weight (such as 15) and a small weight (such as 1) over the course of sampling. We hypothesize that a constant high guidance weight at the start of sampling helps break modes with heavy emphasis on text, while oscillating between high and low guidance weights helps maintain a strong text alignment (via high guidance sampling step) while limiting saturation artifacts (via low guidance sampling step). We however observed no improvement in sample fidelity and more visual artifacts when applying oscillating guidance to models past the $80 \times 48$ spatial resolution. Thus we only apply oscillating guidance to the base and the first two SR models.

### 2.7 PROGRESSIVE DISTILLATION WITH GUIDANCE AND STOCHASTIC SAMPLERS

Salimans & Ho (2022) proposed progressive distillation to enable fast sampling of diffusion models. This method distills a trained deterministic DDIM sampler (Song et al., 2020) to a diffusion model that takes many fewer sampling steps, without losing much perceptual quality. At each iteration of the distillation process, an N-step DDIM sampler is distilled to a new model with N/2-steps.

This procedure is repeated by halving the required sampling steps each iteration. Meng et al. (2022) extend this approach to samplers with guidance, and propose a new stochastic sampler for use with distilled models. Here we show that this approach also works very well for video generation.

We use a two-stage distillation approach to distill a DDIM sampler (Song et al., 2020) with classifier-free guidance. At the first stage, we learn a single diffusion model that matches the combined output from the jointly trained conditional and unconditional diffusion models, where the combination coefficients are determined by the guidance weight. Then we apply progressive distillation to that single model to produce models requiring fewer sampling steps at the second stage.

After distillation, we use a stochastic N-step sampler: At each step, we first apply one deterministic DDIM update with twice the original step size (i.e., the same step size as a N/2-step sampler), and then we perform one stochastic step backward (i.e., perturbed with noise following the forward diffusion process) with the original step size, inspired by Karras et al. (2022). See Meng et al. (2022) for more details. Using this approach, we are able to distill all 7 video diffusion models down to just 8 sampling steps per model without any noticeable loss in perceptual quality.

## 3 EXPERIMENTS

We train our models on a combination of an internal dataset consisting of 14 million video-text pairs and 60 million image-text pairs, and the publicly available LAION-400M image-text dataset. To process the data into a form suitable for training our cascading pipeline, we spatially resize images and videos using antialiased bilinear resizing, and we temporally resize videos by skipping frames. Throughout our model development process, we evaluated Imagen Video on several different metrics, such as FID on individual frames (Heusel et al., 2017), FVD (Unterthiner et al., 2019) for temporal consistency, and frame-wise CLIP scores (Hessel et al., 2021; Park et al., 2021) for video-text alignment. Below, we explore the capabilities of our model and investigate its performance in regards to 1) scaling up the number of parameters in our model, 2) changing the parameterization of our model, and 3) distilling our models so that they are fast to sample from.

### 3.1 UNIQUE VIDEO GENERATION CAPABILITIES

We find that Imagen Video is capable of generating high fidelity video, and that it possesses several unique capabilities that are not traditionally found in unstructured generative models learned purely from data. For example, Fig. 8 shows that our model is capable of generating videos with artistic styles learned from image information, such as videos in the style of van Gogh paintings or water-color paintings. Fig. 9 shows that Imagen Video possesses an understanding of 3D structure, as it is capable of generating videos of objects rotating while roughly preserving structure. While the 3D consistency over the course of rotation is not exact, we believe Imagen Video shows that video models can serve as effective priors for methods that do force 3D consistency. Fig. 10 shows that Imagen Video is also reliably capable of generating text in a wide variety of animation styles, some of which would be difficult to animate using traditional tools. We see results such as these as an exciting indication of how general purpose generative models such as Imagen Video can significantly decrease the difficulty of high quality content generation.

### 3.2 SCALING

In Figure 11 we show that our base video model strongly benefits from scaling up the parameter count of the video U-Net. We performed this scaling by increasing the base channel count and depth of the network. This result is contrary to the text-to-image U-Net scaling results by Saharia et al. (2022b), which found limited benefit from diffusion model scaling when measured by image-text sample quality scores. We conclude that video modeling is a harder task for which performance is not yet saturated at current model sizes, implying future benefits to further model scaling for video generation.

### 3.3 COMPARING PREDICTION PARAMETERIZATIONS

In early experiments we found that training $\epsilon$ -prediction models (Ho et al., 2020) performed worse than v-prediction (Salimans & Ho, 2022) especially at high resolutions. Specifically, for high res-

A 3D model of a

![](images/85396aa2319771737c08f9986faea38955b30923d373d81d33b79b94b45b06c1.webp)

![](images/9eb27c5a70bdbd2341be2d2702fc0b0342f84b9361090ee0a19da4a48543c3bb.webp)

![](images/d74510d3654819d1a01b96ac69c30305f91040b9f92c665366610947f7488d8d.webp)  
A cat eating food out of a bowl, in style of Van Gogh.

![](images/1338ddbfd52d24c7d10a1d77e197adaaaf07c9c531ede63997870c9e0d658f18.webp)

![](images/0e273f3b11f4760fcdd5a5608ff21793af1655ab61beaa69fe7c0fc623824c90.webp)

![](images/2c2888332610350dd10533819296e6e16ed85b50dfa89476b4437a8f574e98a0.webp)

![](images/c4478f1accaf2290dcdc97daa97d16aa3b5ead4d855346a9fdb817d09a5ded61.webp)

![](images/a432d1d0eb9f6bb121112ab0b3a46fca012ad9a305a947f6735938a115b8003b.webp)

![](images/5d7e81e1e0f93354b3255cc31e3275a65ceaa3632100d2206d391d8867c3b2f0.webp)

![](images/e5ca926f64376ae15fc84ca8113bda2b239caed949b8779819998332abd04b7d.webp)  
A drone flythrough over a watercolor painting of a forest.

![](images/edb1509052a9db77635640a81241e4f666d4b94c20919d55888c0bff6cf1ef49.webp)

![](images/5dbcfa9f40da28a4cb6591a143813d37cb3da01250d10f08fd979bbe698ea199.webp)

![](images/e3e7a48da3ecbd2de506fb358af82351fd05a86aafa79753dad2df2467f5fa4e.webp)

![](images/f71901c8b2bb1f16caac5dee03976387a3f1c5dbbf65a8289c9be31df8feadb2.webp)

![](images/fc52520e94b3d3997e575946524403dbe001b29dffd6287480159d28cd465786.webp)  
Drone flythrough of a pixel art of futuristic city.  
Figure 8: Snapshots of frames from videos generated by Imagen Video demonstrating the ability of the model to generate dynamics in different artistic styles.

![](images/4c2a17fbe4dbaa78b112e7c5e96d618c973104a8a8d22aecd6e4d2ce9874d8d3.webp)

![](images/6a310c4afc0d4aadc2964429d9a046ba9afa3c7758b9727b9d973214515e966f.webp)

![](images/630c61c30e5dfda3458201b577fd5bf2513191451caf9af2fcbee587cf82b2a5.webp)  
1800s victorian house.

![](images/f0ffc1be8324349c677ec8fb9a16138ef0103047e7a67758444c6c81c9773846.webp)

![](images/53ae4573a162537c8989a6f9238fc71781408e370f83dc8dce449cf893121f43.webp)  
Studio lighting.

![](images/5fd599459f71f55aa2343e83fbd28eaf3b9e9eafa55b84b39b761dcb46b67645.webp)

![](images/2ffff86c6dba08d87c907d403d028471a366602a1f238aa2dd696c2f1dce1e24.webp)

![](images/f56fea932eafe994bc6d2b87dbdcc15891df2eaa0ea0e71076f50f59e3bbfed0.webp)

![](images/387e5095d8a85e8899d72259b8f9e7add18ffaf002ca8006cdf2239b3513931d.webp)

![](images/f7fab24ba0b8d41f89f629fe264f7bcd4abca1b3de31884bbee560796e96c0e6.webp)  
A 3D model of a car made out of sushi. Studio lighting.

![](images/8a38655ce9dc527b5befa5c2d276a5f7976a0efae8162beaae37b1f6b6441787.webp)

![](images/0155d5f7650762fc2fca37c923b248972d64d4105f23b1dc826e6dcdfdfbce21.webp)

![](images/17c6b777d8abf71c45ed1e06bea5583fc6c3f68be1ffe8adbe0643c26e799b6a.webp)

![](images/048d3f4e93362fa7dd1bfdd415c15b60b7289c3b5ba0c1833c241622f0c118cd.webp)  
A 3D model of an elephant origami. Studio lighting.

![](images/6aec3c985293f369ae729bd0132438934ed25f2012cec1914b12df8ebd263ce4.webp)  
Figure 9: Snapshots of frames from videos generated by Imagen Video demonstrating the model's understanding of 3D structures.

![](images/838f136aaa39f405ab0d5ffe8a7bb0b12c1a3ce0f574528cfef7cb64bb65d3aa.webp)

![](images/676098aab6c45046024ae351ae121dec4331bb92da40878b1ab9f63b7e3291b7.webp)

![](images/87bf9424b5b3f994e113d0a96ce76d2567eb5ee53c65bebe0f3dea3d5f64bb74.webp)

![](images/cdcb2a03e6d18c7859538952f70f0764b3c90b9cdab433b9e8ed92b81ea68734.webp)  
A colorful professional animated logo for 'Diffusion' written using paint brush in cursive. Smooth animation.

![](images/c18173434434bc68d29be6693f86e3674c597e168ac2804b8d40d96d134a264d.webp)

![](images/95e6f3330a3f141cf79300b6b37a51c22d4fd25399dee5ee279ffa2b32a692d7.webp)

![](images/f4e0a6a04f695743d3200d5f6104d91a226f2efa98a9b48442784b5d44a2bfef.webp)

![](images/4d7226ed9856114b30f2dc3909bf2bc9a1b9cece80de1db5ac9728c935f82116.webp)

![](images/38572274cebda0c02d7a114a89216049d8e205570fce528916c3c1c7f74c0346.webp)

![](images/6a819791e4e98c9a65c5960eb87cf37051e57c2a11a84d0d0a7b61ce4bfd5c38.webp)  
Sprouts in the shape of text 'Imagen' coming out of a fairytale book.

![](images/63aeaad29d2c02c23c41140910045eac334aae4633f8ae94d4503ee604f71673.webp)

![](images/ff5f24df72cfb73e495cb1cd65f467b609adc945f969d76ead8f08c5c3721dbf.webp)

![](images/a593accd4ff5efbc0dbee2889b8b67b440fafb6c1f07c7dab6a2e1f08c297f6c.webp)

![](images/505ef75ffa5f469a70cdd861633a1ccafc7b9f9199e3b4497e0be84a1ab80b20.webp)

![](images/7fcc1befcb62d09ab0af92a31b7cf43ecffdcfb2ba8998fe5b042666e8ce6a6a.webp)  
Thousands of fast brush strokes slowly forming the text 'Imagen Video' on a light beige canvas. Smooth animation. Figure 10: Snapshots of frames from videos generated by Imagen Video demonstrating the ability of the model to render a variety of text with different style and dynamics.

![](images/d2bc5fe98f069684271ac671dfc12418dd223e83e82ed1e4df42729c5013df22.webp)  
(a) Scaling Comparison on FVD scores.

![](images/c7638d6c29ba6416c601a49316dc56017de33ebefb1bc28ff737c5a5a6a07e2f.webp)  
(b) Scaling Comparison on CLIP scores.

Figure 11: Scaling Comparison for the base $16 \times 40 \times 24$ video model on FVD and CLIP scores (on 0-100 scale). Both FVD and CLIP scores are computed on 4096 video samples. We see clear signs of improvement on both metrics when scaling from 500M to 1.6B to 5.6B parameters.  
80×48 input video frames  
![](images/13e2b9b9ee756ea587f96868910971c7844706ddafc26045f66a652bde3ac277.webp)  
Figure 12: Comparison between $\epsilon$ -prediction (middle row) and v-prediction (bottom row) for a $8\times80\times48\rightarrow8\times320\times192$ spatial super-resolution architecture at 200k training steps. The frames from the $\epsilon$ -prediction model are generally worse, suffering from unnatural global color shifts across frames. The frames from the v-prediction model do not and are more consistent.

olution SSR models, we observed that $\epsilon$ -prediction converges relatively slowly in terms of sample quality metrics and suffers from color shift and color inconsistency across frames in the generated videos. Fig. 12 shows the comparison between $\epsilon$ -prediction and v-prediction on a $80\times48\rightarrow320\times192$ video spatial super-resolution task. It is clear that $\epsilon$ -parameterization produces worse generations than v-parameterization. Fig. 13 shows the quantitative comparison between the two parameterizations as a function of training steps. We observe that v parameterization converges much more faster than $\epsilon$ parameterization.

### 3.4 PERCEPTUAL QUALITY AND DISTILLATION

In Table 1 we report perceptual quality metrics (CLIP score and CLIP R-Precision) for our model samples, as well as for their distilled version. Samples are generated and evaluated at $192 \times 320$ resolution for 128 frames at 24 frames per second. For CLIP score, we take the average score over all frames. For CLIP R-Precision (Park et al., 2021) we compute the top-1 accuracy (i.e. R = 1), treating the frames of a video sample as images sharing the same text label (the prompt). We repeat these over four different runs and report the mean and standard error.

![](images/f9172ff92864751d05f93bcea54dbd00c679089d0a225ac67a2d1177ef5e8d8b.webp)  
Figure 13: Comparison between $80 \times 48 \rightarrow 320 \times 192$ SSR models trained with $\epsilon-$ and v-prediction parameterizations. We report FID evaluated on the first upsampled frame; FVD score is excessively noisy for the $\epsilon$ -prediction model. We observe that the sample quality of the $\epsilon$ -prediction model converges much more slowly than that of the v-prediction model.

We find that distillation provides a very favorable trade-off between sampling time and perceptual quality: the distilled cascade is about $18\times$ faster, while producing videos of similar quality to the samples from the original models. In terms of FLOPs, the distilled models are about $36\times$ more efficient: The original cascade evaluates each model twice (in parallel) to apply classifier-free guidance, while our distilled models do not, since they distilled the effect of guidance into a single model. We provide samples from our original and distilled cascade in Figure 14 for illustration.

<table><tr><td>Guidance w</td><td>Base Steps</td><td>SR Steps</td><td>CLIP Score</td><td>CLIP R-Precision</td><td>Sampling Time</td></tr><tr><td>constant=6</td><td>256</td><td>128</td><td> $25.19 \pm .03$ </td><td> $92.12 \pm .53$ </td><td>618 sec</td></tr><tr><td>oscillate(15,1)</td><td>256</td><td>128</td><td> $25.02 \pm .08$ </td><td> $89.91 \pm .96$ </td><td>618 sec</td></tr><tr><td>constant=6</td><td>256</td><td>8</td><td> $25.29 \pm .05$ </td><td> $90.88 \pm .50$ </td><td>135 sec</td></tr><tr><td>oscillate(15,1)</td><td>256</td><td>8</td><td> $25.15 \pm .09$ </td><td> $88.78 \pm .69$ </td><td>135 sec</td></tr><tr><td>constant=6</td><td>8</td><td>8</td><td> $25.03 \pm .05$ </td><td> $89.68 \pm .38$ </td><td>35 sec</td></tr><tr><td>oscillate(15,1)</td><td>8</td><td>8</td><td> $25.12 \pm .07$ </td><td> $90.97 \pm .46$ </td><td>35 sec</td></tr><tr><td>ground truth</td><td></td><td></td><td>24.27</td><td>86.18</td><td></td></tr></table>

Table 1: CLIP scores and CLIP R-Precision (Park et al., 2021) values for generated samples and ground truth videos on prompts from our test set. Cells highlighted in green represent distilled models. We compare three different combinations: original pipeline, distilled SR models on top of original base model, and fully distilled pipeline. The original base models use 256 sampling steps, and original SR models use 128 steps. All distilled models use 8 sampling steps per stage. Sampling from the original pipeline takes 618 seconds for one batch of samples, while sampling from the distilled pipeline takes 35 seconds, making the distilled pipeline about $18 \times$ faster. We also explored two different classifier-free guidance settings for the base models: constant guidance with $w = 6$ and oscillating guidance which alternates between $w = 15$ and $w = 1$, following Saharia et al. (2022b). When using oscillating guidance, the fully distilled pipeline performs the same as the original model, or even slightly better. When using fixed guidance, our fully distilled pipeline scores slightly lower than the original model, though the difference is minor. Combining the original base model with fixed guidance and distilled super-resolution models produced the highest CLIP score. For all models, generated samples obtain better perceptual quality metrics than the original ground truth data: By using classifier-free guidance our models sample from a distribution tilted towards these quality metrics, rather than from an accurate approximation of the original data distribution.

## 4 LIMITATIONS AND SOCIETAL IMPACT

Generative modeling has made tremendous progress, especially in recent text-to-image models (Saharia et al., 2022b; Ramesh et al., 2022; Rombach et al., 2022). Imagen Video is another step forward in generative modelling capabilities, advancing text-to-video AI systems. Video generative models can be used to positively impact society, for example by amplifying and augmenting human creativity. However, these generative models may also be misused, for example to generate fake, hateful, explicit or harmful content. We have taken multiple steps to minimize these concerns, for example in internal trials, we apply input text prompt filtering, and output video content filtering. However, there are several important safety and ethical challenges remaining. Imagen Video and its frozen T5-XXL text encoder were trained on problematic data (Bordia & Bowman, 2017; Birhane et al., 2021; Bender et al., 2021). While our internal testing suggests much of explicit and violent content can be filtered out, there still exists social biases and stereotypes which are challenging to detect and filter. We have decided not to release the Imagen Video model or its source code until these concerns are mitigated.

![](images/eeb92ac307b670eebb79fcb2fabc3b2036b152f39706652eb8dee940e59ca75b.webp)  
Figure 14: Frames from videos generated by Imagen Video for the text prompt “A teddy bear wearing sunglasses playing guitar next to a cactus.” The samples on the left are produced by our original model cascade, while the samples on the right are from our distilled cascade with 8 sampling steps per stage. Both used constant guidance with w = 6 and static clipping.

## 5 CONCLUSION

We presented Imagen Video: a text-conditional video generation system based on a cascade of video diffusion models. By extending the text-to-image diffusion models of Imagen (Saharia et al., 2022b) to the time domain, and training jointly on video and images, we obtained a model capable of generating high fidelity videos with good temporal consistency while maintaining the strong features of the original image system, such as the ability to accurately spell text. We transferred multiple methods from the image domain to video, such as v-parameterization (Salimans & Ho, 2022), conditioning augmentation (Ho et al., 2022a), and classifier-free guidance (Ho & Salimans, 2021), and found that these are also useful in the video setting. Video modeling is computationally demanding, and we found that progressive distillation (Salimans & Ho, 2022; Meng et al., 2022) is a valuable technique for speeding up video diffusion models at sampling time. Given the tremendous recent progress in generative modeling, we believe there is ample scope for further improvements in video generation capabilities in future work.

## 6 ACKNOWLEDGEMENTS

We give special thanks to Jordi Pont-Tuset and Shai Noy for engineering support. We also give thanks to our artist friends, Alexander Chen, Irina Blok, Ian Muldoon, Daniel Smith, and Pedro Vergani for helping us test Imagen Video and lending us their amazing creativity. We are extremely grateful for the support from Erica Moreira for compute resources. Finally, we give thanks to Elizabeth Adkison, James Bradbury, Nicole Brichtova, Tom Duerig, Douglas Eck, Dumitru Erhan, Zoubin Ghahramani, Kamyar Ghasemipour, Victor Gomes, Blake Hechtman, Jonathan Heek, Yash Katariya, Sarah Laszlo, Sara Mahdavi, Anusha Ramesh, Tom Small, and Tris Warkentin for their support.

## REFERENCES

LAION-400M. https://laion.ai/blog/laion-400-open-dataset/.

Mohammad Babaeizadeh, Chelsea Finn, D. Erhan, Roy H. Campbell, and Sergey Levine. Stochastic variational video prediction. ArXiv, abs/1710.11252, 2018.

Mohammad Babaeizadeh, Mohammad Taghi Saffar, Suraj Nair, Sergey Levine, Chelsea Finn, and Dumitru Erhan. Fitvid: Overfitting in pixel-level video prediction, 2021. URL https://arxiv.org/abs/2106.13195.

Emily M. Bender, Timnit Gebru, Angelina McMillan-Major, and Shmargaret Shmitchell. On the dangers of stochastic parrots: Can language models be too big? In Proceedings of FAccT 2021, 2021.

Abeba Birhane, Vinay Uday Prabhu, and Emmanuel Kahembwe. Multimodal datasets: misogyny, pornography, and malignant stereotypes. In arXiv:2110.01963, 2021.

Shikha Bordia and Samuel R. Bowman. Identifying and Reducing Gender Bias in Word-Level Language Models. In NAACL, 2017.

Nanxin Chen, Yu Zhang, Heiga Zen, Ron J. Weiss, Mohammad Norouzi, and William Chan. Wave-Grad: Estimating Gradients for Waveform Generation. In ICLR, 2021a.

Nanxin Chen, Yu Zhang, Heiga Zen, Ron J. Weiss, Mohammad Norouzi, Najim Dehak, and William Chan. WaveGrad 2: Iterative Refinement for Text-to-Speech Synthesis. In INTERSPEECH, 2021b.

Prafulla Dhariwal and Alex Nichol. Diffusion models beat gans on image synthesis. In NeurIPS, 2022.

Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, and Jie Tang. Cogview: Mastering text-to-image generation via transformers, 2021. URL https://arxiv.org/abs/2105.13290.

Chelsea Finn, Ian J. Goodfellow, and Sergey Levine. Unsupervised learning for physical interaction through video prediction. ArXiv, abs/1605.07157, 2016.

Agrim Gupta, Stephen Tian, Yunzhi Zhang, Jiajun Wu, Roberto Mart'in-Mart'in, and Li Fei-Fei. Maskvit: Masked visual pre-training for video prediction. ArXiv, abs/2206.11894, 2022.

William Harvey, Saeid Naderiparizi, Vaden Masrani, Christian Weilbach, and Frank Wood. Flexible diffusion modeling of long videos. ArXiv, abs/2205.11495, 2022.

Jack Hessel, Ari Holtzman, Maxwell Forbes, Ronan Le Bras, and Yejin Choi. Clipscore: A reference-free evaluation metric for image captioning. arXiv preprint arXiv:2104.08718, 2021.

Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, and Sepp Hochreiter. Gans trained by a two time-scale update rule converge to a local nash equilibrium. arXiv preprint arXiv:1706.08500, 2017.

Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. In NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications, 2021.

Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS, 2020.

Jonathan Ho, Chitwan Saharia, William Chan, David J Fleet, Mohammad Norouzi, and Tim Salimans. Cascaded diffusion models for high fidelity image generation. JMLR, 2022a.

Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David J. Fleet. Video Diffusion Models. In arXiv:2204.03458, 2022b.

Nal Kalchbrenner, Aäron van den Oord, Karen Simonyan, Ivo Danihelka, Oriol Vinyals, Alex Graves, and Koray Kavukcuoglu. Video pixel networks. ArXiv, abs/1610.00527, 2017.

Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. Elucidating the design space of diffusion-based generative models. arXiv preprint arXiv:2206.00364, 2022.

Diederik P Kingma, Tim Salimans, Ben Poole, and Jonathan Ho. Variational diffusion models. arXiv preprint arXiv:2107.00630, 2021.

Zhifeng Kong, Wei Ping, Jiaji Huang, Kexin Zhao, and Bryan Catanzaro. DiffWave: A Versatile Diffusion Model for Audio Synthesis. In ICLR, 2021.

Manoj Kumar, Mohammad Babaeizadeh, D. Erhan, Chelsea Finn, Sergey Levine, Laurent Dinh, and Durk Kingma. Videoflow: A conditional flow-based model for stochastic video generation. arXiv: Computer Vision and Pattern Recognition, 2020.

Michaël Mathieu, Camille Couprie, and Yann LeCun. Deep multi-scale video prediction beyond mean square error. CoRR, abs/1511.05440, 2016.

Chenlin Meng, Ruiqi Gao, Diederik P. Kingma, Stefano Ermon, Jonathan Ho, and Tim Salimans. On distillation of guided diffusion models. arXiv preprint, 2022.

Alex Nichol and Prafulla Dhariwal. Improved denoising diffusion probabilistic models. In International Conference on Machine Learning, pp. 8162–8171. PMLR, 2021.

Alex Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav Shyam, Bob McGrew Pamela Mishkin, Ilya Sutskever, and Mark Chen. GLIDE: Towards Photorealistic Image Generation and Editing with Text-Guided Diffusion Models. In arXiv:2112.10741, 2021.

Dong Huk Park, Samaneh Azadi, Xihui Liu, Trevor Darrell, and Anna Rohrbach. Benchmark for compositional text-to-image synthesis. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1), 2021. URL https://openreview.net/forum?id=bKBhQhPeKaF.

Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR, 21(140), 2020.

Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu, and Mark Chen. Hierarchical Text-Conditional Image Generation with CLIP Latents. In arXiv, 2022.

Marc’ Aurelio Ranzato, Arthur D. Szlam, Joan Bruna, Michaël Mathieu, Ronan Collobert, and Sumit Chopra. Video (language) modeling: a baseline for generative models of natural videos. ArXiv, abs/1412.6604, 2014.

Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-Resolution Image Synthesis with Latent Diffusion Models. In CVPR, 2022.

Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-net: Convolutional networks for biomedical image segmentation. In International Conference on Medical image computing and computer-assisted intervention, pp. 234–241. Springer, 2015.

Chitwan Saharia, William Chan, Huiwen Chang, Chris A. Lee, Jonathan Ho, Tim Salimans, David J. Fleet, and Mohammad Norouzi. Palette: Image-to-Image Diffusion Models. In SIGGRAPH, 2022a.

Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, Emily Denton, Seyed Kamyar Seyed Ghasemipour, Burcu Karagol Ayan, S. Sara Mahdavi, Rapha Gontijo Lopes, Tim Salimans, Jonathan Ho, David J Fleet, and Mohammad Norouzi. Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding. In NeurIPS, 2022b.

Chitwan Saharia, Jonathan Ho, William Chan, Tim Salimans, David J Fleet, and Mohammad Norouzi. Image super-resolution via iterative refinement. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2022c.

Tim Salimans and Jonathan Ho. Progressive Distillation for Fast Sampling of Diffusion Models. In ICLR, 2022.

Tim Salimans, Andrej Karpathy, Xi Chen, and Diederik P Kingma. PixelCNN++: Improving the PixelCNN with discretized logistic mixture likelihood and other modifications. In International Conference on Learning Representations, 2017.

Xingjian Shi, Zhourong Chen, Hao Wang, Dit-Yan Yeung, Wai-Kin Wong, and Wang chun Woo. Convolutional lstm network: A machine learning approach for precipitation nowcasting. In NIPS, 2015.

Uriel Singer, Adam Polyak, Thomas Hayes, Xi Yin, Jie An, Songyang Zhang, Qiyuan Hu, Harry Yang, Oron Ashual, Oran Gafni, Devi Parikh, Sonal Gupta, and Yaniv Taigman. Make-A-Video: Text-to-Video Generation without Text-Video Data. In arXiv:2209.14792, 2022.

Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsupervised learning using nonequilibrium thermodynamics. In International Conference on Machine Learning, pp. 2256–2265. PMLR, 2015.

Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. arXiv preprint arXiv:2010.02502, 2020.

Yang Song and Stefano Ermon. Generative Modeling by Estimating Gradients of the Data Distribution. NeurIPS, 2019.

Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In ICLR, 2021.

Belinda Tzen and Maxim Raginsky. Neural Stochastic Differential Equations: Deep Latent Gaussian Models in the Diffusion Limit. In arXiv:1905.09883, 2019.

Thomas Unterthiner, Sjoerd van Steenkiste, Karol Kurach, Raphaël Marinier, Marcin Michalski, and Sylvain Gelly. FVD: A new Metric for Video Generation. In ICLR 2022 Workshop: Deep Generative Models for Highly Structured Data, 2019.

Carl Vondrick, Hamed Pirsiavash, and Antonio Torralba. Generating videos with scene dynamics. ArXiv, abs/1609.02612, 2016.

Jay Whang, Mauricio Delbracio, Hossein Talebi, Chitwan Saharia, Alexandros G. Dimakis, and Peyman Milanfar. Deblurring via Stochastic Refinement. In CVPR, 2022.

Ruihan Yang, Prakhar Srivastava, and Stephan Mandt. Diffusion Probabilistic Modeling for Video Generation. In arXiv:2203.09481, 2022.

Jiahui Yu, Yuanzhong Xu, Jing Yu Koh, Thang Luong, Gunjan Baid, Zirui Wang, Vijay Vasudevan, Alexander Ku, Yinfei Yang, Burcu Karagol Ayan, Ben Hutchinson, Wei Han, Zarana Parekh, Xin Li, Han Zhang, and Yonghui Wu Jason Baldridge. Scaling Autoregressive Models for Content-Rich Text-to-Image Generation. In arXiv:2206.10789, 2022.
