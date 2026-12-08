from modelkit.tensors import TensorInfo


def test_element_count_is_the_product_of_the_shape() -> None:
    assert TensorInfo("w", (3, 4), "F16").element_count == 12


def test_a_scalar_tensor_has_one_element() -> None:
    assert TensorInfo("s", (), "F32").element_count == 1