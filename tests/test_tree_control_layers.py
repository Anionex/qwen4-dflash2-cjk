"""Synthetic activation comparisons. No model weights or prompts."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as Obj

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import tree_control as control
import tree_control_layers as taps


class TraceTests(unittest.TestCase):
    def test_capture_and_first_difference(self):
        trace = taps.Trace((0, 3), 2)
        ctx = Obj(active=True)
        class Decoder:
            layer_id = 0
            def _prepare_attn_stage(self, hidden_states, forward_batch):
                return hidden_states+1
        class Ple:
            layer_id = 0
            def forward(self, hidden_states, forward_batch):
                return hidden_states
        class Linear:
            def forward_extend(self, layer, forward_batch, mixed_qkv):
                return mixed_qkv[None]
        class Sparse:
            def forward_extend(self, q, k, v, layer, forward_batch, **kw):
                return q
        trace.attach(ctx, Obj(Qwen4ExpLayerExtensionMixin=Decoder, Qwen4ExpPLELayer=Ple), Linear, Sparse)
        d0, d3 = Decoder(), Decoder()
        d3.layer_id = 3
        fb = Obj(forward_mode=Obj(is_target_verify=lambda: True))
        inputs = torch.arange(24).reshape(8, 3).bfloat16()
        def capture():
            for d in (d0, d3):
                d._prepare_attn_stage(inputs, fb)
            Ple().forward(inputs, fb)
            Linear().forward_extend(d0, fb, inputs)
            Sparse().forward_extend(inputs, None, None, d3, fb)
        capture()
        ctx.active = False
        capture()
        p = control.layout("native", [4, 5, 6])
        self.assertNotIn("selected", trace.check("native", 0, p))
        trace.buffers[0, "gdn_output"][1] += 2
        result = trace.check("chain", 0, p)
        self.assertEqual(result["selected"]["first"], dict(layer=0, stage="gdn_output", different=3,
                                                            elements=9, max_abs=2.))
        a, b = (control.layout(label, [4, 5, 6]) for label in ("clone", "move"))
        for x in trace.buffers.values():
            for i, j in a.pairs:
                x[j].copy_(x[i])
        result = trace.check("clone", 0, a)
        self.assertIsNone(result["twins"]["first"])
        result = trace.check("move", 0, b)
        self.assertIsNone(result["selected"]["first"])
        self.assertIsNone(trace.check("move", 2, b))

    def test_missing_hook_is_rejected(self):
        trace = taps.Trace((3,), 1)
        x = torch.ones(8, 2)
        trace.save(True, 3, "attention_input", x)
        with self.assertRaisesRegex(ValueError, "both graphs"):
            trace.check("native", 0, control.layout("native", [3]))


if __name__ == "__main__":
    unittest.main()
