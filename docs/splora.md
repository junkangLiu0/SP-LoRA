# SPLoRA implementation notes

SPLoRA has one `S_lora[task]` adapter. Task 0 trains A and B; later tasks fix A after covariance-based initialization and optimize B. The first `s_rank` rows are stable and the remaining rows are plastic.

The stable/plastic split is initialized from joint and whitened feature statistics. For stable column $i$:

$$
\eta_i=\frac{g_i^{old}}{g_i^{old}+\gamma_mg_i^{cur}+\varepsilon},\qquad
\Delta W_i=(1-\eta_i)B_iA_i.
$$

Plastic columns use direct merging. The package preserves the SPLoRA learner/network interfaces and configuration names. It is related to dLoRA but is not identical: dLoRA uses separate S/P adapters, while SPLoRA uses one rank-partitioned adapter.

## Configuration and runtime behavior

- `avg=true` halves both stable and plastic scale factors in this SPLoRA implementation. `use_plora` is retained for compatibility; it does not create a second adapter.
- Joint stable directions include both historical and current features. Plastic directions are mapped back from whitened coordinates before removing their overlap with the stable directions.
- Adaptive rank uses leading-r joint-spectrum energy and current-task overlap; for rank greater than one it reserves at least one stable and one plastic direction on later tasks.
- The supplied ImageNet-A-20 JSON is preserved byte-for-byte at [exps/splora/imga20.json](../exps/splora/imga20.json) and [exps/splora/file_imga20.json](../exps/splora/file_imga20.json). It uses total rank 64, adaptive rank, GAO disabled, and visual prototypes enabled with alpha 0.5.
- Visual prototypes are class means of training embeddings. Their inference scores are blended with classifier scores once the prototype bank covers all learned classes. They do not change initialization.
- Task 0 trains A and B and projects A back to scaled orthogonality after optimizer steps. Later tasks freeze A and train B.
- No pretrained-weight singular-subspace protection is added by this export.
- Existing `stable_basis_source` compatibility settings are accepted by attention, but the active initialization uses the joint covariance.

## Timing

The current learner already reports synchronized stage timings, including `adapter_initialization` and `pretrain_feature_covariance`. The initialization stage covers the full attention-layer initialization loop and parameter-stage setup; it excludes the preceding feature collection pass. CUDA timings call `torch.cuda.synchronize` at stage boundaries. Older logs that lack these stage records cannot recover initialization cost from task training time alone.

## Provenance

The learner, network and attention files retain the behavior of the active research-workspace SPLoRA implementation. The packaging work changes standalone entry points, registration, documentation and dependency layout. Existing checkpoint parameter names are preserved. The package is not an independent reconstruction of the official LoDA algorithm.
