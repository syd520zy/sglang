"""Argument resolution for DSpark with model-assisted GaaD."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSparkGaaDArgs(CustomTestCase):
    def resolve(self, **overrides):
        settings = dict(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="DSPARK",
            speculative_gaad=True,
            speculative_dspark_block_size=7,
            speculative_draft_attention_backend="triton",
        )
        args = ServerArgs(**(settings | overrides))
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        handle_speculative_decoding(args)
        return resolved_view(args)

    def test_model_verify_width_includes_root(self):
        self.enterContext(
            patch(
                "sglang.srt.speculative.dspark_components.dspark_config.load_dspark_hf_config",
                return_value=SimpleNamespace(architectures=[]),
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                return_value=None,
            )
        )
        self.enterContext(envs.SGLANG_RAGGED_VERIFY_MODE.override("static"))
        for device, tp in (("cuda", 1), ("npu", 1), ("npu", 2)):
            with self.subTest(device=device, tp=tp):
                cfg = self.resolve(
                    device=device,
                    tp_size=tp,
                    speculative_draft_model_path="draft",
                    speculative_draft_attention_backend="ascend"
                    if device == "npu"
                    else "triton",
                )
                self.assertEqual(cfg.speculative_algorithm, "DSPARK")
                self.assertEqual(cfg.speculative_num_draft_tokens, 8)
                self.assertTrue(cfg.speculative_gaad)

    def test_reject_ragged_verify(self):
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaisesRegex(ValueError, "RAGGED_VERIFY_MODE=static"),
        ):
            self.resolve(speculative_draft_model_path=None)

    def test_unsupported_device_or_topology(self):
        for overrides in (
            dict(device="cpu"),
            dict(tp_size=2),
            dict(device="npu", tp_size=4),
        ):
            with (
                self.subTest(**overrides),
                self.assertRaisesRegex(ValueError, "--speculative-gaad"),
            ):
                self.resolve(**overrides)


if __name__ == "__main__":
    unittest.main()
