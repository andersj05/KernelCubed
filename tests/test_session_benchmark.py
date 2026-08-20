import unittest

from decodebench.session_benchmark import build_parser, repeat_to_length


class SessionBenchmarkTests(unittest.TestCase):
    def test_repeat_to_exact_length(self) -> None:
        self.assertEqual(
            repeat_to_length([1, 2, 3], 8),
            [1, 2, 3, 1, 2, 3, 1, 2],
        )
        self.assertEqual(repeat_to_length([1], 0), [])
        self.assertEqual(repeat_to_length([], 0), [])

    def test_rejects_repeating_empty_tokens(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty token sequence"):
            repeat_to_length([], 1)

    def test_parser_defaults_to_uncompiled_sdpa(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.attention_backend, "sdpa")
        self.assertFalse(args.compile_model)
        self.assertEqual(args.prefix_tokens, 1024)
        self.assertEqual(args.suffix_tokens, 64)
        self.assertEqual(args.output_tokens, 8)
        self.assertEqual(args.repeats, 5)


if __name__ == "__main__":
    unittest.main()
