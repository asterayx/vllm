# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check graph dispatch, fallbacks and accuracy using the actual SM120 library."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.models.mistral.mistral_large5.nvidia import small_projection as sp


def main():
    assert sp._extended and os.path.isfile(sp._lib)
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(914)
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    gdn = SimpleNamespace(num_prefills=0, num_spec_decodes=1, num_decodes=0)
    ctx = SimpleNamespace(attn_metadata={"gdp": gdn})
    with patch.object(sp, "get_forward_context", return_value=ctx):
        for n, k in sorted(sp._extra_shapes):
            x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
            layer = SimpleNamespace(weight=w, bias=None)
            assert sp.project(layer, x) is None
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                with patch.object(sp, "_extended", False):
                    assert sp.project(layer, x) is None
                gdn.num_prefills = 1
                assert sp.project(layer, x) is None
                gdn.num_prefills = 0
                gdn.num_spec_decodes = 2
                assert sp.project(layer, x) is None
                gdn.num_spec_decodes = 1
                assert sp.project(layer, x[:2]) is None
                assert sp.project(layer, x[:, :-1]) is None
                assert sp.project(layer, x.float()) is None
                layer.bias = torch.empty(n, device="cuda")
                assert sp.project(layer, x) is None
                layer.bias = None
                sp.project(layer, x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = sp.project(layer, x)
            assert y is not None
            for _ in range(3):
                x.normal_()
                graph.replay()
                ref = x.float() @ w.float().T
                error = (y.float() - ref.bfloat16().float()).norm() / ref.norm()
                assert error < 0.001, (n, k, error)
            print(n, k, "OK")


if __name__ == "__main__":
    main()
