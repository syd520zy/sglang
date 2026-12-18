"""Argument resolution for MTP with model-assisted GaaD."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMTPGaaDArgs(CustomTestCase):
    def resolve(self, **overrides):
        settings = dict(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="NEXTN",
            speculative_gaad=True,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
        )
        args = ServerArgs(**(settings | overrides))
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        handle_speculative_decoding(args)
        return resolved_view(args)

    def test_model_verify_width_includes_root(self):
        for device, tp in (("cuda", 1), ("npu", 1), ("npu", 2)):
            with self.subTest(device=device, tp=tp):
                cfg = self.resolve(device=device, tp_size=tp)
                self.assertEqual(cfg.speculative_algorithm, "EAGLE")
                self.assertEqual(cfg.speculative_num_draft_tokens, 4)
                self.assertTrue(cfg.speculative_gaad)

    def test_incompatible_options(self):
        for options in (
            dict(speculative_algorithm=None),
            dict(speculative_algorithm="GAAD"),
            dict(device="cpu"),
            dict(device="npu", tp_size=4),
            dict(tp_size=2),
            dict(grammar_backend="outlines"),
            dict(speculative_use_rejection_sampling=True),
            dict(speculative_use_block_verification=True),
            dict(speculative_adaptive=True),
            dict(speculative_eagle_topk=2),
        ):
            with (
                self.subTest(**options),
                self.assertRaisesRegex(ValueError, "--speculative-gaad"),
            ):
                self.resolve(**options)

    def test_gaad_chain_defaults_and_partial_arguments(self):
        for steps, topk, width, expected in (
            (None, None, None, 3),
            (None, 1, None, 3),
            (2, None, None, 2),
            (None, None, 6, 5),
            (4, 1, 8, 4),
        ):
            with self.subTest(steps=steps, topk=topk, width=width):
                cfg = self.resolve(
                    speculative_num_steps=steps,
                    speculative_eagle_topk=topk,
                    speculative_num_draft_tokens=width,
                )
                self.assertEqual(cfg.speculative_num_steps, expected)
                self.assertEqual(cfg.speculative_eagle_topk, 1)
                self.assertEqual(cfg.speculative_num_draft_tokens, expected + 1)

        for steps, topk, width in (
            (None, 2, None),
            (None, None, 1),
            (0, 1, 1),
            (3, 1, 1),
        ):
            with (
                self.subTest(steps=steps, topk=topk, width=width),
                self.assertRaisesRegex(ValueError, "--speculative-gaad"),
            ):
                self.resolve(
                    speculative_num_steps=steps,
                    speculative_eagle_topk=topk,
                    speculative_num_draft_tokens=width,
                )

    def test_native_tree_defaults_are_unchanged(self):
        cfg = self.resolve(
            speculative_gaad=False,
            page_size=1,
            speculative_num_steps=None,
            speculative_eagle_topk=None,
            speculative_num_draft_tokens=None,
        )
        self.assertEqual(cfg.speculative_num_steps, 5)
        self.assertEqual(cfg.speculative_eagle_topk, 4)
        self.assertEqual(cfg.speculative_num_draft_tokens, 8)


if __name__ == "__main__":
    unittest.main()
