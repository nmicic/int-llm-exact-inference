# Publication materials

The intended GitHub repository is `nmicic/int-llm-exact-inference`. It carries the source, reproduction instructions, ablations and small evidence files. The proposed model Hub bundle contains the TinyLlama 2.20 GB MGWI, its digest, license and model card. The article cites `v0.1.0` for the evidence.

The GitHub draft loads both figures from this folder. When copying the article to Hugging Face, use publicly accessible image URLs for the same two PNGs. [Request latency](request-latency.png) · [Prefill methods](prefill-methods.png)

## Stage the model

Build the bundle in a new destination with room for the checkpoint. Use the same tag for the article and the model card. The staging tool expands the links in the card, copies the checkpoint, checks its SHA-256 and adds the appropriate large-file attribute. It performs local filesystem operations.

```sh
CODE_URL=https://github.com/nmicic/int-llm-exact-inference/tree/v0.1.0
python tools/checkpoint.py stage models/tinyllama.mgwi hub-bundle --code-url "$CODE_URL"
(cd hub-bundle && sha256sum -c SHA256SUMS)
```

Publish the code before the model so that the card's runtime links resolve. Upload the contents of the staging directory at the root of the chosen model repository. The binary is a custom MGWI file and uses the companion runtime. [Model card template](huggingface/README.md) · [Follow-up article draft](article.md)
