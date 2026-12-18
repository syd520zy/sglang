"""Argument resolution for standalone and combined GaaD."""

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import (
    SpecInputType,
    SpeculativeAlgorithm,
    create_dummy_verify_input,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestGaaDArgs(CustomTestCase):
    def resolve(self, device="cpu", **kwargs):
        args = ServerArgs(
            model_path="dummy", device=device, speculative_algorithm="gaad", **kwargs
        )
        width = kwargs.get("speculative_num_draft_tokens")
        handle_speculative_decoding(args)
        self.assertEqual(args.speculative_num_draft_tokens, width)
        return resolved_view(args)

    def test_synchronous_defaults(self):
        args = self.resolve(enable_mixed_chunk=True)
        self.assertEqual(args.speculative_algorithm, "GAAD")
        self.assertTrue(args.disable_overlap_schedule)
        self.assertFalse(args.enable_mixed_chunk)
        self.assertEqual(args.speculative_eagle_topk, 1)
        self.assertEqual(args.speculative_num_draft_tokens, 8)
        self.assertEqual(args.speculative_num_steps, 7)

    def test_mixed_chunk_is_opt_in_on_cuda_triton(self):
        cuda = dict(device="cuda", attention_backend="triton")
        for options, expected in [
            (dict(enable_mixed_chunk=True), True),
            ({}, False),
            (dict(enable_mixed_chunk=True, tp_size=2), False),
            (dict(enable_mixed_chunk=True, disable_overlap_schedule=True), False),
        ]:
            with self.subTest(options=options):
                args = self.resolve(**cuda, **options)
                self.assertEqual(args.enable_mixed_chunk, expected)
        self.assertTrue(SpeculativeAlgorithm.GAAD.supports_mixed_chunk())
        self.assertFalse(SpeculativeAlgorithm.NGRAM.supports_mixed_chunk())

    def test_host_verify_without_corpus(self):
        maybe_stub_sgl_kernel()
        algo = SpeculativeAlgorithm.from_string("gaad")
        self.assertFalse(algo.is_ngram())
        self.assertTrue(algo.uses_ngram_verify())
        self.assertFalse(algo.has_draft_model())
        self.assertFalse(algo.has_draft_kv())
        self.assertTrue(SpeculativeAlgorithm.NGRAM.uses_ngram_verify())
        mask = torch.ones(4, dtype=torch.bool)
        with published_topology(device="cpu", speculative_algorithm="GAAD"):
            info = create_dummy_verify_input(algo, mask, 2, False)
        self.assertEqual(info.spec_input_type, SpecInputType.NGRAM_VERIFY)
        self.assertEqual(info.num_tokens_per_req, 2)

    def test_explicit_width_includes_root(self):
        args = self.resolve(
            device="cuda", speculative_num_draft_tokens=2, max_running_requests=12
        )
        self.assertEqual(args.speculative_num_steps, 1)
        self.assertEqual(args.max_running_requests, 12)
        self.assertFalse(args.disable_overlap_schedule)
        disabled = self.resolve(device="cuda", disable_overlap_schedule=True)
        self.assertTrue(disabled.disable_overlap_schedule)

        args = self.resolve(speculative_num_draft_tokens=64)
        self.assertEqual(args.speculative_num_steps, 63)

    def test_unsupported_combinations(self):
        cases = [
            (dict(device="npu"), "CUDA and CPU"),
            (dict(speculative_num_draft_tokens=1), "num-draft-tokens"),
            (dict(speculative_num_draft_tokens=65), "num-draft-tokens"),
            (dict(device="cuda", speculative_num_draft_tokens=65), "num-draft-tokens"),
            (dict(speculative_eagle_topk=2), "eagle-topk"),
            (dict(speculative_num_steps=2), "num-steps"),
            (dict(speculative_draft_model_path="unused"), "draft-model"),
            (dict(speculative_ngram_external_corpus_path="unused"), "corpus"),
            (dict(speculative_use_rejection_sampling=True), "rejection-sampling"),
            (dict(grammar_backend="outlines"), "xgrammar"),
            (dict(disaggregation_mode="decode"), "disaggregation"),
            (dict(attn_dp_size=2), "DP attention"),
        ]
        for options, error in cases:
            with self.subTest(**options), self.assertRaisesRegex(ValueError, error):
                self.resolve(**options)


class TestMTPGaaDArgs(CustomTestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = ["--model-path=dummy", "--speculative-algorithm=NEXTN"]
        self.assertFalse(parser.parse_args(argv).speculative_gaad)
        args = ServerArgs.from_cli_args(
            parser.parse_args([*argv, "--speculative-gaad"])
        )
        self.assertTrue(args.speculative_gaad)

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


class TestDFlashGaaDArgs(CustomTestCase):
    def resolve(self, **overrides):
        settings = dict(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="DFLASH",
            speculative_gaad=True,
            speculative_dflash_block_size=16,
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
                "sglang.srt.hf_transformers.get_config",
                return_value=SimpleNamespace(architectures=[]),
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
                self.assertEqual(cfg.speculative_algorithm, "DFLASH")
                self.assertEqual(cfg.speculative_num_draft_tokens, 16)
                self.assertTrue(cfg.speculative_gaad)

    def test_reject_ragged_verify(self):
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaisesRegex(ValueError, "RAGGED_VERIFY_MODE=static"),
        ):
            self.resolve(speculative_draft_model_path=None)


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


if __name__ == "__main__":
    unittest.main()
