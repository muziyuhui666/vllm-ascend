# SPDX-License-Identifier: Apache-2.0
"""Trace the production shard wrapper/registration using real CPU FakeTensors."""

import ast
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.fixture(scope="module")
def gate_add():
    from vllm.utils.torch_utils import direct_register_custom_op

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/moe_gate_add.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "shared_expert_gate_add",
        "_validate_inputs",
        "_shared_expert_gate_add_impl",
        "_shared_expert_gate_add_fake",
    }
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    registration = next(
        node
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and any(
            isinstance(keyword.value, ast.Constant) and keyword.value.value == "ascend_shared_expert_gate_add"
            for keyword in node.value.keywords
        )
    )
    # Keep registration scoped to this fixture, including its real fake/backend
    # bindings. The production wrapper still dispatches to the vllm namespace.
    library = torch.library.Library("vllm", "FRAGMENT")

    def register(**kwargs):
        direct_register_custom_op(**kwargs, target_lib=library)

    scope = {"torch": torch, "direct_register_custom_op": register}
    exec(compile(ast.Module(body=nodes + [registration], type_ignores=[]), str(path), "exec"), scope)
    yield scope["shared_expert_gate_add"]
    library._destroy()


@pytest.mark.parametrize(
    "rows,width,offset,dtype",
    [(0, 129, None, torch.float32), (1, 2560, 1, torch.bfloat16), (17, 129, 3, torch.float16)],
)
def test_fake_preserves_output_contract(gate_add, rows, width, offset, dtype):
    with FakeTensorMode():
        shared = torch.empty((rows, width + 16), dtype=dtype)[:, :width]
        gate = torch.empty((rows, 3), dtype=dtype)[:, 1:2]
        routed = torch.empty((rows + (offset or 0), width), dtype=dtype)
        result = gate_add(shared, gate, routed, offset)
        assert result.shape == shared.shape
        assert result.dtype == dtype and result.device == shared.device
        assert result.is_contiguous()
        assert result is not shared and result is not routed


@pytest.mark.parametrize("offset", [None, 3])
def test_fullgraph_contains_registered_op(gate_add, offset):
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(gate_add, backend=backend, fullgraph=True)
    with FakeTensorMode():
        shared = torch.empty((17, 129), dtype=torch.bfloat16)
        result = compiled(
            shared,
            torch.empty((17, 1), dtype=shared.dtype),
            torch.empty((17 + (offset or 0), 129), dtype=shared.dtype),
            offset,
        )
        assert result.shape == shared.shape
    assert len(graphs) == 1
    targets = [node.target for node in graphs[0].graph.nodes if node.op == "call_function"]
    assert torch.ops.vllm.ascend_shared_expert_gate_add in targets


def test_shard_rejects_negative_offset(gate_add):
    with FakeTensorMode():
        shared = torch.empty((1, 129))
        with pytest.raises(ValueError, match="nonnegative"):
            gate_add(shared, torch.empty((1, 1)), shared, -1)


def test_local_call_rejects_mismatched_rows(gate_add):
    with FakeTensorMode():
        shared = torch.empty((1, 129))
        with pytest.raises(ValueError, match="matching"):
            gate_add(shared, torch.empty((1, 1)), torch.empty((2, 129)))
