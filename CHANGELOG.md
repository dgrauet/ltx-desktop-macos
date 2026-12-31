# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.5](https://github.com/dgrauet/ltx-desktop-macos/compare/v0.2.4...v0.2.5) (2026-12-31)


### What changes for you

* **macOS 26.2 or later is required.** On 26.0 or 26.1, update macOS first: the bundled MLX is built for 26.2.
* **The same seed can give a different video than in 0.2.4.** The model now receives the exact noise level of each step, where it was rounded. On the distilled renders that were compared, the result is closer to Lightricks' own code. In the one test made, a LoRA trained with the previous library version kept its style.
* **Low RAM no longer changes the video.** With the same seed it gives the same result as a normal render, on LTX-2.3 and 2.5. One exception: on distilled LTX-2.5, the live preview, which low RAM turns off, still changes it.
* **Retake and Extend use the dev model**, the one the app downloads for them. They were running on the distilled one by mistake.
* **IC-LoRAs on LTX-2.5:** ten of those published by Lightricks. Accept their licence on Hugging Face first. Only Colorization and Layout-to-Render were tried with real weights. The app now lists only the IC-LoRAs made for the selected model, and asks before downloading one.
* **Downloads show their real progress**, speed and time left, and a failed one can be started again. Completed files are kept, but an interrupted file starts again from zero.
* **Deleting a model really frees its disk space.** Large files could stay in a store shared by all models.
* **LoRAs on Macs with less than 48 GB** are no longer fused into the model, which could run out of memory with LTX-2.3 int8.
* **Training:** the memory check no longer says "ok" when macOS stopped it, and the app warns when clips are too long for a Mac with 32 GB or less.
* **Editor:** each clip keeps its own volume, rotated clips are no longer black, and the inspector fits in small windows.

### Features

* **ic-lora:** add the ltx-2.5 ic-loras published by lightricks ([#34](https://github.com/dgrauet/ltx-desktop-macos/issues/34)) ([f12ab3a](https://github.com/dgrauet/ltx-desktop-macos/commit/f12ab3a9c489fbd73a66f44f2da823bf7161d2d5))
* **models:** show the real progress of downloads and free all their disk space ([#29](https://github.com/dgrauet/ltx-desktop-macos/issues/29)) ([564646b](https://github.com/dgrauet/ltx-desktop-macos/commit/564646b1646dfafeaf5aff71dfcf198c2d138ad4))


### Bug Fixes

* **app:** require macos 26.2, the version the bundled mlx is built for ([#32](https://github.com/dgrauet/ltx-desktop-macos/issues/32)) ([01cce50](https://github.com/dgrauet/ltx-desktop-macos/commit/01cce5023e33ea7fbc7930612079ba716bf2eea9))
* avoid running out of memory with loras and check training memory correctly ([#30](https://github.com/dgrauet/ltx-desktop-macos/issues/30)) ([b75eb3b](https://github.com/dgrauet/ltx-desktop-macos/commit/b75eb3b2b0721c7baadf6d158fc50b562955659d))
* **backend:** update packages with known vulnerabilities ([#27](https://github.com/dgrauet/ltx-desktop-macos/issues/27)) ([813bd70](https://github.com/dgrauet/ltx-desktop-macos/commit/813bd706bf1f5f9da71a0290bc4ec59226122746))
* **deps:** update ltx-2-mlx to 0.19.3 for exact low-ram renders ([#37](https://github.com/dgrauet/ltx-desktop-macos/issues/37)) ([3ee2305](https://github.com/dgrauet/ltx-desktop-macos/commit/3ee2305b7f3a9751cf6d9d287ebebd2c3e669842))
* **editor:** keep clip volumes, show rotated clips and fit small windows ([#31](https://github.com/dgrauet/ltx-desktop-macos/issues/31)) ([7d0d76b](https://github.com/dgrauet/ltx-desktop-macos/commit/7d0d76b47dd3576ac6692f41d177226f1631a8a3))
* **generation:** run retake and extend on the dev transformer ([#33](https://github.com/dgrauet/ltx-desktop-macos/issues/33)) ([a8eaf39](https://github.com/dgrauet/ltx-desktop-macos/commit/a8eaf394c01ff4b84afdcd0e7eceb2372f695382))

## [0.2.4](https://github.com/dgrauet/ltx-desktop-macos/compare/v0.2.3...v0.2.4) (2026-12-23)


### What changes for you

* The app asks before it downloads a model, with the size and the free space. Before, the first generation downloaded about 95 GB without asking.
* Downloads are much smaller: 29.8 GB instead of 87.5 GB for LTX-2.3 int8, 20.5 GB instead of 59.7 GB for int4. The dev pipelines, audio-to-video, Retake and Extend need more files; the app asks for them the first time you use one.
* You can store the models in another folder, for example on an external drive: Settings > Models > Models Folder. Models you already have are not moved.
* "Add Local Model Folder" accepts the folder of a model in the Hugging Face cache, and explains why when it refuses a folder.
* An interrupted download is no longer taken for a complete model: download it again to get only the missing files.
* Settings shows the real size of the models. It was about doubled.
* macOS 26 or later is required, and the app now says so. The previous version already needed it.

### Features

* **models:** download less, only after asking, and to any folder ([#26](https://github.com/dgrauet/ltx-desktop-macos/issues/26)) ([f8b6cfb](https://github.com/dgrauet/ltx-desktop-macos/commit/f8b6cfbe86a68a86c707ffaa9eb03d2d57b0261c))


### Bug Fixes

* **app:** require macOS 26, the version the bundled binaries are built for ([#23](https://github.com/dgrauet/ltx-desktop-macos/issues/23)) ([02ac020](https://github.com/dgrauet/ltx-desktop-macos/commit/02ac020dce0f3764bbed9f748b38ef7ffd41df05))

## [0.2.3](https://github.com/dgrauet/ltx-desktop-macos/compare/v0.2.2...v0.2.3) (2026-12-22)


### What changes for you

* LoRAs now work on the q4 model. Before, they had almost no effect, so renders with a LoRA look different.
* Generations no longer fail after about 20 seconds with a GPU error while the display is on. The display may stutter during a render.
* The model you choose in Settings is kept after a restart.
* Image-to-video renders can differ slightly at the same seed.

### Bug Fixes

* **deps:** update ltx-2-mlx to 0.19.0 so LoRAs work on q4 models ([#19](https://github.com/dgrauet/ltx-desktop-macos/issues/19)) ([7d4d61d](https://github.com/dgrauet/ltx-desktop-macos/commit/7d4d61d4279d31e54807ab263fe6218c2dbc718a))
* **engine:** keep macOS from stopping generations while the display is on ([#20](https://github.com/dgrauet/ltx-desktop-macos/issues/20)) ([d9db36f](https://github.com/dgrauet/ltx-desktop-macos/commit/d9db36f3e8af83f190e891455ff20b07b9a94260))
* **models:** remember the selected model and never replace it by a download ([#22](https://github.com/dgrauet/ltx-desktop-macos/issues/22)) ([1258208](https://github.com/dgrauet/ltx-desktop-macos/commit/12582084c4568a86d8e1add21eb30583381b41c1))

## [0.2.2](https://github.com/dgrauet/ltx-desktop-macos/compare/v0.2.1...v0.2.2) (2026-09-26)


### Features

* **api:** LTX-2.5 generation options and family gating ([eb6c760](https://github.com/dgrauet/ltx-desktop-macos/commit/eb6c7604141ed604240b6a0b999a660e85563bb8))
* DFR max-detail pipeline for LTX-2.5 ([037b9fb](https://github.com/dgrauet/ltx-desktop-macos/commit/037b9fb8f28080d84ce88f20c730e3c4eebf260c))
* **editor:** video editor and projects (J3) ([43114e3](https://github.com/dgrauet/ltx-desktop-macos/commit/43114e3418904a62cc921b72828c8ffb87660fc1))
* **generation:** custom negative prompt on CFG pipelines ([5d4094c](https://github.com/dgrauet/ltx-desktop-macos/commit/5d4094cf31302cefedd0fa8a66b16b693864f5df))
* **generation:** DFR max-detail pipeline for LTX-2.5 ([d0b931b](https://github.com/dgrauet/ltx-desktop-macos/commit/d0b931b2777e2f087b336203a760264e1fb6dd31))
* **generation:** progressive diffusion previews and per-pass ETA ([51bc472](https://github.com/dgrauet/ltx-desktop-macos/commit/51bc47296040276779793b009bbc19571fbc4f3b))
* **generation:** Prompt Relay shots, video-only output, TeaCache ([74bb64f](https://github.com/dgrauet/ltx-desktop-macos/commit/74bb64fa5ddfc940b996fed047725716daa78ca4))
* LTX-2.5 support (local packs, auto duration, keyframe slots, family gating) ([0e04285](https://github.com/dgrauet/ltx-desktop-macos/commit/0e042857e0115731e29422f9a4efd5122a566c3c))
* **models:** LTX-2.5 catalog, local model packs, per-family capabilities ([2662884](https://github.com/dgrauet/ltx-desktop-macos/commit/2662884a3cc7037f6c2f64e97e87653f4ad4b1c5))
* negative prompt + real training loss curve (J2) ([c5a2673](https://github.com/dgrauet/ltx-desktop-macos/commit/c5a2673d0e1e2cb66a25ee1838c23a9fa14f2282))
* progressive diffusion previews + per-pass ETA ([78ea012](https://github.com/dgrauet/ltx-desktop-macos/commit/78ea0121f6eddbaad377fd0b1be776e3094e7ecf))
* Prompt Relay shots, video-only output, TeaCache ([a641fcd](https://github.com/dgrauet/ltx-desktop-macos/commit/a641fcdd0f74885d2ded6fb7c581e55a9d2be29c))
* **training:** real per-step loss curve ([937ee5b](https://github.com/dgrauet/ltx-desktop-macos/commit/937ee5b2bff13cab4abeaa0938a9a12db45e9ed3))
* **ui:** LTX-2.5 options, local model folders, family-aware panels ([2f766df](https://github.com/dgrauet/ltx-desktop-macos/commit/2f766df8b63edddffda48518918f70ceb6e386bf))
* video editor and projects (J3) ([48284cb](https://github.com/dgrauet/ltx-desktop-macos/commit/48284cbeb8d644b4c5109489a8ef711e28e1f0f7))


### Bug Fixes

* **api:** run extend on the user-selected video model ([fc5fd70](https://github.com/dgrauet/ltx-desktop-macos/commit/fc5fd70f374905aa49040e0823a714e6a9c7719b))
* **app:** stop the backend when the app quits ([5f3a4df](https://github.com/dgrauet/ltx-desktop-macos/commit/5f3a4df34442e9e7ae52d737118c688d14ac018d))
* **engine:** bind pipeline constructor kwargs to the lib signatures ([624272d](https://github.com/dgrauet/ltx-desktop-macos/commit/624272dd7417422b8df2370c1a1d1da823c7b550))
* **extend:** convert pixel extension frames to latent frames ([10d1e17](https://github.com/dgrauet/ltx-desktop-macos/commit/10d1e17f667f361e4e5e037da28ec6c62b2be3f9))
* migrate to ltx-2-mlx 0.15.10 / mlx 0.32.2; fix retake & extend ([a009f4f](https://github.com/dgrauet/ltx-desktop-macos/commit/a009f4f113263e0023631967c4a4176a64b4c7a2))
* **progress:** number denoise stages when a sampler breaks early ([31ede89](https://github.com/dgrauet/ltx-desktop-macos/commit/31ede89d52381d5afec68d21116af7b4381be96d))
* **ui:** say that a custom negative prompt replaces the default ([e9cd4fa](https://github.com/dgrauet/ltx-desktop-macos/commit/e9cd4faa95eb3c6853cad369128b6d98a11a0504))

## [0.2.1](https://github.com/dgrauet/ltx-desktop-macos/compare/v0.2.0...v0.2.1) (2026-06-30)


### Bug Fixes

* **ci:** name the DMG from the release tag, drop silent 0.1.0 fallback ([69eabf1](https://github.com/dgrauet/ltx-desktop-macos/commit/69eabf1c54e9ddfd6c642eb5a5329fc4b212c52c))

## [0.2.0](https://github.com/dgrauet/ltx-desktop-macos/compare/v0.1.0...v0.2.0) (2026-06-30)


### Features

* **api:** training dataset endpoints (J4b P1) ([b1ff2fc](https://github.com/dgrauet/ltx-desktop-macos/commit/b1ff2fcb5a8676fc451acb05ed61419a41107984))
* **backend:** task-6 run-supervisor integration, preflight/run endpoints, generation guard ([fee079e](https://github.com/dgrauet/ltx-desktop-macos/commit/fee079e1fe771e6500fa9ff194a9122b17560fc0))
* **training:** 32GB-safe T2V config builder bound to real signature (J4b P0) ([5ed227e](https://github.com/dgrauet/ltx-desktop-macos/commit/5ed227e643abc4c68a6a05a81cd008626575506c))
* **training:** add ltx-trainer-mlx dependency (J4b P0) ([5dc5b91](https://github.com/dgrauet/ltx-desktop-macos/commit/5dc5b9197954e20bdbaf9234b00bb477f90c6f4a))
* **training:** config_builder low_ram flag (default normal training) (J4b P1) ([1f31193](https://github.com/dgrauet/ltx-desktop-macos/commit/1f3119398756619ab0566537df7d2eae6462d67f))
* **training:** dataset dirs + manifest→captions materialization (J4b P1) ([f82087f](https://github.com/dgrauet/ltx-desktop-macos/commit/f82087ff657b9281732d7911f72f6c1e348d240d))
* **training:** dataset_store with media + adequacy validation (J4b P0) ([b168244](https://github.com/dgrauet/ltx-desktop-macos/commit/b168244c109ce47b9851b74a1bbaac6d9ef09562))
* **training:** generation↔training exclusion lock (J4b P1) ([adb6bd9](https://github.com/dgrauet/ltx-desktop-macos/commit/adb6bd96225315c260995c882d1c31d273af3afb))
* **training:** preprocess + train subprocess runners with preflight (J4b P0) ([fc93b61](https://github.com/dgrauet/ltx-desktop-macos/commit/fc93b61eb119442cd4c6a84e66f45f611fef5fe2))
* **training:** stderr progress protocol + preflight verdict (J4b P0) ([f638cae](https://github.com/dgrauet/ltx-desktop-macos/commit/f638cae0570da46281314740d29514d1633163e7))
* **training:** training_store run persistence (J4b P1) ([018b139](https://github.com/dgrauet/ltx-desktop-macos/commit/018b139c888683391e7246df847019499ae46672))
* **ui:** auto-detect sidecar .txt captions when adding clips (J4b P1) ([9fca0a7](https://github.com/dgrauet/ltx-desktop-macos/commit/9fca0a7b2f9339c951842d949c550dc36cc26c55))
* **ui:** BackendService training API + WS decode (J4b P1) ([e6e5f0b](https://github.com/dgrauet/ltx-desktop-macos/commit/e6e5f0bc2749068765f491f177e178b279e97f4b))
* **ui:** dataset builder view (J4b P1) ([b590dfb](https://github.com/dgrauet/ltx-desktop-macos/commit/b590dfbe6f0956412dcc96025f28c597c0f44783))
* **ui:** float word-count + Enhance inside the prompt field ([ef346d4](https://github.com/dgrauet/ltx-desktop-macos/commit/ef346d4f216efd2c0f49a12af6e7376b56714272))
* **ui:** mark Training as beta (sidebar badge + banner) ([1b172fc](https://github.com/dgrauet/ltx-desktop-macos/commit/1b172fc2adf4c576c389937b489dac068d26ff31))
* **ui:** place image and audio drop zones side by side ([ea15de7](https://github.com/dgrauet/ltx-desktop-macos/commit/ea15de734ae034f1f3e445682ddc89c007544219))
* **ui:** training Codable models (J4b P1) ([677e0a1](https://github.com/dgrauet/ltx-desktop-macos/commit/677e0a114aa47b72cbd5e8773fd6f405eff502d4))
* **ui:** training config view + presets (J4b P1) ([168039d](https://github.com/dgrauet/ltx-desktop-macos/commit/168039dac70bcc2c4538b6c8790f1c12d627a09a))
* **ui:** training run view + Training tab (J4b P1) ([d15398a](https://github.com/dgrauet/ltx-desktop-macos/commit/d15398a4f9d2bc7be24e095f89f8c98bd78ebfec))
* **ui:** TrainingViewModel (J4b P1) ([bc1be6a](https://github.com/dgrauet/ltx-desktop-macos/commit/bc1be6a1db016cb3d41bb42a91d4380c207da8ec))


### Bug Fixes

* **api:** correct preflight/run data-root (.precomputed) and text-encoder (Gemma) (J4b P1) ([05c6476](https://github.com/dgrauet/ltx-desktop-macos/commit/05c647606d1a9038676f93f3af71f3b584b812ac))
* **api:** prevent path traversal in training dataset endpoints (J4b P1) ([8a86839](https://github.com/dgrauet/ltx-desktop-macos/commit/8a86839dfd1f85d0db06e589556e6b9eec2fbfb7))
* **api:** real training cancel + forward lr/seed + surface stderr (J4b P1) ([64ec086](https://github.com/dgrauet/ltx-desktop-macos/commit/64ec0864a1aa3dabf327b1902dd85b7f0517e14b))
* **api:** reject path traversal in training dataset endpoints (J4b P1) ([6e5e906](https://github.com/dgrauet/ltx-desktop-macos/commit/6e5e906babd570f6f04863444b875468b9ca51aa))
* **api:** training endpoint response shapes match Swift decoders (J4b P1) ([b3541cc](https://github.com/dgrauet/ltx-desktop-macos/commit/b3541cc039f28437689530389c113efdd2f2e763))
* **backend:** task-6 review — real cancel, lr/seed passthrough, preprocess stderr capture ([f335c93](https://github.com/dgrauet/ltx-desktop-macos/commit/f335c93e982c70a9b3331b21336e80e29b784f07))
* **dataset_store:** reject missing/corrupt clips explicitly in validate_clip ([a45f7b7](https://github.com/dgrauet/ltx-desktop-macos/commit/a45f7b764b7c5c1073aa86ee504e084987b15bbc))
* **lora:** per-generation selection is authoritative; UI stops overwriting it (J4b P1) ([bb17877](https://github.com/dgrauet/ltx-desktop-macos/commit/bb178776037f37a6b5296bd0c92a273d791d5995))
* **training:** bump ltx-2-mlx 0.14.11-&gt;0.14.13 (J4b P0) ([5255b23](https://github.com/dgrauet/ltx-desktop-macos/commit/5255b23404996e71bcbabdcec04cab3d828b473e))
* **training:** disable validation by default, cap MLX cache, add --validate ([7e5efbd](https://github.com/dgrauet/ltx-desktop-macos/commit/7e5efbdea02dfbd77ce7d70de5baba5e945e9940))
* **training:** error-wrap preprocess + clarify stderr protocol docstrings ([7d38b2a](https://github.com/dgrauet/ltx-desktop-macos/commit/7d38b2aaa8bede422d8dbaa6cf96c931514a4b86))
* **training:** optional done loraPath, surface STATUS lines, correct docs (J4b P1 final review) ([139c200](https://github.com/dgrauet/ltx-desktop-macos/commit/139c200e5f7502cf630e0bebd89bf18a18f00760))
* **ui:** long timeout for preflight (preprocess+probe takes minutes) (J4b P1) ([12308ff](https://github.com/dgrauet/ltx-desktop-macos/commit/12308ffe2142a0c8620a5f8b8a2d0d35536393ee))
* **ui:** serialize dataset drop URL accumulation + honest drop types (J4b P1) ([744a6d8](https://github.com/dgrauet/ltx-desktop-macos/commit/744a6d875afa2216c90814d8f3096340e4547960))
* **ui:** use macOS 14-compatible SF Symbol for running status (J4b P1) ([d38ded6](https://github.com/dgrauet/ltx-desktop-macos/commit/d38ded6365272c0c02d776334a59857bf114e14b))


### Miscellaneous Chores

* release 0.2.0 ([b7f5070](https://github.com/dgrauet/ltx-desktop-macos/commit/b7f5070ee1dae51f43451bc07541d5754ab56abf))

## [0.1.0](https://github.com/dgrauet/ltx-desktop-macos/releases/tag/v0.1.0) (2026-06-22)


### Features

* **ci:** DMG / app bundle build workflow, codesigning and release scripts ([#5](https://github.com/dgrauet/ltx-desktop-macos/pull/5)). Contributed by [@lmangani](https://github.com/lmangani).

## [Unreleased]
