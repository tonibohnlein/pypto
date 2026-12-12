"""Call pypto-lib's public decode_fwd with its one-layer composed validation fixture."""

import sys

import decode_fwd as model
import torch
from golden import TensorSpec, run

model._FWD_NLAYERS = 1
values = model._composed_decode_inputs(1234, 1)
specs = [
    TensorSpec(
        name, list(values[name].shape), values[name].dtype, init_value=lambda x=values[name]: x.clone()
    )
    for name in model.decode_fwd.param_names
]


def reference(values):
    model._golden_decode_feedback(values)
    values.pop("host_ids", None)


def sample(actual, expected, *, actual_outputs, expected_outputs, **_):
    model._validate_decode_observation(actual_outputs["out"], actual, expected_outputs["out"], "sample")
    return torch.equal(actual[:, 1:], expected[:, 1:]), "sample padding"


result = run(
    fn=model.decode_fwd,
    specs=specs,
    golden_fn=reference,
    config=dict(
        backend_type="a2a3", execution_mode=False, device_id=int(sys.argv[sys.argv.index("--device") + 1])
    ),
    rtol=5e-2,
    atol=5e-2,
    compare_fn={
        "out": model._compare_decode_logits,
        "sampled_ids_out": sample,
        "k_cache": model._compare_decode_cache,
        "v_cache": model._compare_decode_cache,
    },
)
assert result.passed, result.error
