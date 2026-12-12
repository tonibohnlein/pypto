import gated_rmsnorm as m

cases = {
    "gatebf": (
        m.build_fanned_bf16_kernel(64),
        lambda: m.build_tensor_specs(t=64, quant=False),
        m.golden_gdn_gated_rmsnorm_bf16,
    )
}
