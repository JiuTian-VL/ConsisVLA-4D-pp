# Third-party components

The top-level [Apache-2.0 license](LICENSE) is inherited from OpenPI. Retain
upstream copyright headers when redistributing this fork. Component-specific
terms are not replaced by the repository's top-level license.

| Component | Use in this project | Source / terms |
|---|---|---|
| OpenPI | PI05 backbone, transforms, flow-matching action expert and serving | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi), [LICENSE](LICENSE) |
| ConsisVLA+ | Earlier object/video integration and sampler | [Minijie3/consisvla-plus](https://github.com/Minijie3/consisvla-plus); retain the provenance of reused files |
| VideoSAUR | Vendored recurrent slot encoder and CLEVRER configuration | [martius-lab/videosaur](https://github.com/martius-lab/videosaur), [retained MIT license](licenses/VIDEOSAUR-LICENSE) |
| C-JEPA CLEVRER VideoSAUR weights | Exact external slot encoder used by the released policy | [HazelNam/CJEPA](https://huggingface.co/HazelNam/CJEPA), publisher-declared Apache-2.0; [license text](licenses/CJEPA-WEIGHTS-LICENSE), [verified provenance](licenses/encoder_provenance.json) |
| VGGT | Training geometry teacher and positional embedding utilities | [facebookresearch/vggt](https://github.com/facebookresearch/vggt), [license text](licenses/VGGT-LICENSE.txt), [official source](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt) |
| DINOv2 | VideoSAUR image backbone and selected vendored VGGT layers | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), [Apache-2.0 text](licenses/DINOV2-LICENSE) |
| Transformers | Pinned 4.53.2 with OpenPI Gemma/PaliGemma/SigLIP replacements | [huggingface/transformers](https://github.com/huggingface/transformers), upstream Apache-2.0 headers retained |
| Gemma / PaliGemma | Language/vision-language model family and tokenizer | [Gemma terms retained here](LICENSE_GEMMA.txt); these are separate from the source-code license |
| LIBERO | Optional simulator submodule and benchmark | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), license in the submodule |
| LIBERO-Plus | Optional perturbed benchmark, installed separately | Obtain benchmark code/assets from its maintainers under their terms |
| RoboTwin | Optional simulator, installed separately | [RoboTwin-Platform/RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin); not bundled |
| Depth Anything V2 / V-JEPA 2 | Optional training-only teachers, installed separately | Obtain code/weights and retain their accompanying terms |

The vendored VideoSAUR integration has local changes: HF DINOv2 loading,
optional training imports, raw RGB preprocessing, history-length selection, and
mask extraction. VGGT integration includes local positional-grid/resampling use.
The vendored subsets retain the runtime encoder, geometry aggregator and positional
utilities; unused duplicate copies, demo assets and upstream tests were removed.
Model code outside the original sources implements this project's slot fusion,
grouped alignment and temporal-delta experts.

The VGGT and DINOv2 license texts in `licenses/` were retrieved from their
official repositories on 2026-12-26. VGGT uses a component-specific agreement;
do not describe the entire dependency bundle as exclusively Apache-2.0.

The C-JEPA README links the exact CLEVRER VideoSAUR file published by
[HazelNam/CJEPA](https://huggingface.co/HazelNam/CJEPA/blob/main/clevrer_videosaur_model.ckpt).
Its published SHA-256 matches the local encoder byte-for-byte. The publisher
declares Apache-2.0 for that model repository; the VideoSAUR source remains MIT.
Keep both notices with a bundle. The source URL, revision, size and checksum are
recorded in [encoder_provenance.json](licenses/encoder_provenance.json).
