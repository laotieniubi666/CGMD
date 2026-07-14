# Dataset integration

The repository ships only a procedural synthetic dataset. It does **not** redistribute cultural-heritage images or third-party annotations.

The paper names the following public resources:

- CulTi image-text pairs.
- AI4Culture textile-pattern collection.
- iMet Collection 2019.
- Behance Artistic Media (BAM).

Users must obtain each dataset from its original distributor and comply with its current license, access terms, attribution requirements and restrictions. Dataset URLs and terms can change, so they are intentionally not hard-coded into an automatic downloader.

## Expected adapter format

A real-data adapter should return:

```python
{
    "image": FloatTensor[1, H, W],       # normalized to [-1, 1]
    "grammar": FloatTensor[grammar_dim], # induced or annotated relaxed state
    "metadata": {...},
    "index": int,
}
```

For RGB latent-diffusion training, replace the image tensor with a VAE latent and update the first/output channels of the denoiser.

## Recommended experiment files

For any published real-data experiment, commit or archive:

- Dataset version and retrieval date.
- License/terms snapshot or identifier.
- SHA-256 hashes of split manifests.
- Deduplication procedure and thresholds.
- Grammar induction configuration.
- Manual-audit protocol.
- Excluded culturally restricted motifs/rules.
- Random seeds and environment lock file.

Do not publish raw images when the source license prohibits redistribution.
