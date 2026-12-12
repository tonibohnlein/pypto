import decode_short_conv as m

cases = {
    "short": (
        m.gdn_decode_short_conv_test,
        lambda: m.build_tensor_specs(16, 18),
        m.golden_gdn_decode_short_conv,
    )
}
