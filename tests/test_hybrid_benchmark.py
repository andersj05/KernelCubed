import unittest

from kernelcubed.hybrid_benchmark import build_parser


class HybridBenchmarkTests(unittest.TestCase):
    def test_defaults_keep_all_histories_at_least_the_window(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.window_tokens, 2048)
        self.assertTrue(
            all(length >= args.window_tokens for length in args.history_lengths)
        )

    def test_lengths_and_window_are_configurable(self) -> None:
        args = build_parser().parse_args(
            ["--history-lengths", "512,1024", "--window-tokens", "256"]
        )
        self.assertEqual(args.history_lengths, [512, 1024])
        self.assertEqual(args.window_tokens, 256)


if __name__ == "__main__":
    unittest.main()
