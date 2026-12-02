# DINOv3 visual pollution models fitted on 5,000 images

Both ensembles use the same 5,000 street-view images from 20 cities and were fitted independently from the original DINOv3 ViT-B/16 checkpoint. The final two Transformer blocks and the regression head were fitted against each teacher's V8 TrueSkill visual pollution score. The models predict each teacher's relative score. Both ensembles average three seed predictions.

| Teacher | Deployment directory |
| --- | --- |
| Qwen3-VL-8B-Instruct | `output/vit_vp_qwen3_5k_v8/deployment/finetuned_last2_v8` |
| Gemma 4 E4B | `output/vit_vp_gemma_e4b_5k_v8/deployment/finetuned_last2_v8` |

## Load the weights

With Git LFS installed, check out the branch and download only the base and these six weight files.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch vit-vp-5k-deployments --single-branch \
  https://github.com/Colin-Nobody/GUVP_pairwise_ranking.git
cd GUVP_pairwise_ranking
git lfs pull --include='models/checkpoints/dinov3_vitb.safetensors,output/vit_vp_qwen3_5k_v8/deployment/finetuned_last2_v8/*.safetensors,output/vit_vp_gemma_e4b_5k_v8/deployment/finetuned_last2_v8/*.safetensors'
```

Use a CUDA-enabled Python environment with PyTorch, Transformers with DINOv3 support, safetensors, NumPy and Pillow. The prediction entry point accepts a single image or a directory and validates the base and fine-tuned weight hashes. For Gemma, pass its deployment directory to the same command.

```bash
python vit_vp/predict_finetuned.py /path/to/image.jpg \
  --model-dir output/vit_vp_qwen3_5k_v8/deployment/finetuned_last2_v8
```
