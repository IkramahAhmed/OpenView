"""Intel Macs: 8-bit filters with signed weights are rewritten, and give exactly the same sums."""
import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto as T  # noqa: E402
from onnx import helper as h  # noqa: E402
from onnx import numpy_helper as nh  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

from tandem.speech import unsigned  # noqa: E402


@pytest.mark.parametrize("zero", [None, 0, -7])
def test_the_sums_stay_the_same(tmp_path, zero):
    rng = np.random.default_rng(1)
    weights = rng.integers(-128, 128, (3, 2, 3, 3)).astype(np.int8)
    inits, names = [nh.from_array(weights, "w"), nh.from_array(np.uint8(11), "xz")], ["x", "w", "xz"]
    if zero is not None:
        inits.append(nh.from_array(np.int8(zero), "wz"))
        names.append("wz")
    g = h.make_graph([h.make_node("ConvInteger", names, ["y"])], "g", [h.make_tensor_value_info("x", T.UINT8, [1, 2, 8, 8])],
                     [h.make_tensor_value_info("y", T.INT32, None)], inits)
    src = tmp_path / "a.int8.onnx"
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 13)]), src)
    dst = unsigned(src)
    assert dst != src and "w" not in {t.name for t in onnx.load(dst).graph.initializer}
    x = rng.integers(0, 256, (1, 2, 8, 8)).astype(np.uint8)
    a, b = (ReferenceEvaluator(str(f)).run(None, {"x": x})[0] for f in (src, dst))
    assert np.array_equal(a, b)
    assert unsigned(src) == dst
