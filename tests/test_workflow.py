import unittest
from decimal import Decimal
from unittest.mock import Mock

from self_refine_tutor.evaluate import evaluate_model, extract_gold, extract_prediction
from self_refine_tutor.tutor import Tutor


class TutorTests(unittest.TestCase):
    def test_feedback_is_used_in_refinement(self):
        generate = Mock(side_effect=["Try adding.", "Count all the apples.", "3 + 5 = 8", "8"])
        tutor = Tutor(generate)

        self.assertEqual(
            tutor.respond("How many apples?", "7"),
            ("Try adding.", "Count all the apples.", "3 + 5 = 8", "8"),
        )
        hint, feedback, refinement, solution = generate.call_args_list
        self.assertIn("Do not reveal the answer", hint.args[0])
        self.assertIn("Student Answer:\n7", feedback.args[0])
        self.assertIn("Count all the apples.", refinement.args[0])
        self.assertEqual(refinement.kwargs["max_new_tokens"], 300)
        self.assertIn("How many apples?", solution.args[0])

    def test_blank_input_does_not_generate(self):
        generate = Mock()
        with self.assertRaises(ValueError):
            Tutor(generate).respond("How many?", " ")
        generate.assert_not_called()


class EvaluationTests(unittest.TestCase):
    def test_scoring_uses_outputs_from_each_model(self):
        samples = [{"question": "What is 3 + 5?", "answer": "Add them. #### 8"}]
        first = Tutor(Mock(side_effect=["Final answer: 7", "Add again.", "Final answer: 8.0"]))
        second = Tutor(Mock(side_effect=["Final answer: 8", "Try again.", "No answer."]))

        first_row, = evaluate_model(first, samples, "1.5B")
        second_row, = evaluate_model(second, samples, "0.5B")

        self.assertEqual(first_row["model"], "1.5B")
        self.assertFalse(first_row["direct_correct"])
        self.assertTrue(first_row["refined_correct"])
        self.assertEqual(second_row["model"], "0.5B")
        self.assertTrue(second_row["direct_correct"])
        self.assertFalse(second_row["refined_correct"])

    def test_answer_extraction(self):
        self.assertEqual(extract_gold("Difference. #### -1,234"), Decimal(-1234))
        self.assertEqual(extract_prediction("2 steps. Final answer: -1,234.50."), Decimal("-1234.50"))
        self.assertIsNone(extract_prediction("No answer."))


if __name__ == "__main__":
    unittest.main()
