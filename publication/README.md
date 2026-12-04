# Publication materials

GitHub carries the source, reproduction instructions, ablations and small evidence files. The model Hub carries the 2.20 GB MGWI, its digest, license and model card. The article draft uses absolute links for the proposed GitHub repository `nmicic/tinyllama-exact-inference`, including its figure, so it can be pasted into a Hugging Face article editor after the code goes live. If the repository slug changes, update those links before posting.

## Stage the model

After choosing the code repository's URL, build the bundle in an empty destination with enough space. Set `CODE_URL` to the intended GitHub repository or tagged tree. The staging tool expands the links in the card, copies the checkpoint, checks its SHA-256 and adds the appropriate large-file attribute. It performs local filesystem operations.

```sh
python tools/checkpoint.py stage models/tinyllama.mgwi hub-bundle --code-url "$CODE_URL"
(cd hub-bundle && sha256sum -c SHA256SUMS)
```

Publish the code before the model so that the card's runtime links resolve. Upload the contents of the staging directory at the root of the chosen model repository. The binary is a custom MGWI file and uses the companion runtime. [Model card template](huggingface/README.md) · [Follow-up article draft](article.md)
