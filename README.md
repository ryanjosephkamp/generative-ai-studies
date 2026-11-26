# Generative AI Studies

Studies from CS 6078, spring 2026. Each folder holds one project's code, data notes, results,
and figures.

| Folder | Study |
|---|---|
| [`conv-autoencoder-optimization-study`](conv-autoencoder-optimization-study/) | Convolutional autoencoder optimization on MNIST |
| [`multi-filter-mnist-autoencoder-study`](multi-filter-mnist-autoencoder-study/) | Autoencoders that learn image filters on MNIST |
| [`autoencoder-vs-unet`](autoencoder-vs-unet/) | Autoencoders, VAEs, and UNets compared |
| [`diffusion-model-epoch-study`](diffusion-model-epoch-study/) | Training length for a small diffusion model |
| [`denoising-cfg-parametric-study`](denoising-cfg-parametric-study/) | Denoising steps and guidance in Stable Diffusion |
| [`ldm-control-study`](ldm-control-study/) | Five control methods for Stable Diffusion |
| [`latent-diffusion-audio-music-study`](latent-diffusion-audio-music-study/) | Music generation with three latent diffusion models |
| [`asr-tts-generativeaudio-study`](asr-tts-generativeaudio-study/) | Speech recognition and speech synthesis |
| [`clip-experiment`](clip-experiment/) | How CLIP ranks true and near-miss captions |
| [`ip-adapter-study`](ip-adapter-study/) | IP-Adapter image prompts and Bark text-to-speech |
| [`gpt-oat-corpora-study`](gpt-oat-corpora-study/) | A small GPT trained on three texts |
| [`rag-oat-study`](rag-oat-study/) | Chunking and retrieval settings on two AI Act texts and an off-topic paper |

Problems found after release, and their status, are listed in [`KNOWN-ISSUES.md`](KNOWN-ISSUES.md).

Code is under the MIT License, except the two files from the book named below. Each project's README credits its data. The autoencoder and VAE weights that `autoencoder-vs-unet` scores, 68 MB each, are attached to this repository's [release](https://github.com/ryanjosephkamp/generative-ai-studies/releases), also under the MIT License.

Most projects use code from *Hands-On Generative AI with Transformers and Diffusion Models* by Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker (O'Reilly). Copyright 2025 Omar Sanseviero, Pedro Cuenca, Apolinário Passos, and Jonathan Whitaker, 978-1-098-14924-6. Each project's README names the chapters it follows. The book's helper package, `genaibook`, is used under the Apache License 2.0. Two files are the book's own code, chapter 3's `AutoEncoder` class, used under the book's permission for code examples and not under the MIT License: [`conv-autoencoder-optimization-study/background_scripts/GA4E.py`](conv-autoencoder-optimization-study/background_scripts/GA4E.py) and [`multi-filter-mnist-autoencoder-study/scripts/GA5A.py`](multi-filter-mnist-autoencoder-study/scripts/GA5A.py).
