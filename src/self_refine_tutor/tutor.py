from typing import Protocol


class Generator(Protocol):
    def __call__(
        self, prompt: str, *, max_new_tokens: int = 256, temperature: float = 0.7
    ) -> str: ...


class Tutor:
    def __init__(self, generate: Generator):
        self.generate = generate

    def hint(self, question: str) -> str:
        return self.generate(
            f"You are an AI tutor. Give only one hint. Do not reveal the answer.\n\n"
            f"Question:\n{question}"
        )

    def feedback(self, question: str, student_answer: str) -> str:
        return self.generate(
            f"Question:\n{question}\n\nStudent Answer:\n{student_answer}\n\n"
            "Check whether the answer is correct. Explain mistakes if any."
        )

    def solution(self, question: str, *, temperature: float = 0.7) -> str:
        return self.generate(
            "Solve the following math problem step by step.\n"
            f"End with 'Final answer: <number>'.\n\nQuestion:\n{question}",
            temperature=temperature,
        )

    def refine(self, question: str, student_answer: str) -> tuple[str, str]:
        feedback = self.feedback(question, student_answer)
        explanation = self.generate(
            f"You are a Self-Refine AI Tutor.\n\nQuestion:\n{question}\n\n"
            f"Student Answer:\n{student_answer}\n\n"
            f"Feedback on the student's answer:\n{feedback}\n\n"
            "Generate an improved step-by-step explanation that addresses the "
            "student's mistake. End with 'Final answer: <number>'.",
            max_new_tokens=300,
        )
        return feedback, explanation

    def respond(self, question: str, student_answer: str) -> tuple[str, str, str, str]:
        question, student_answer = question.strip(), student_answer.strip()
        if not question or not student_answer:
            raise ValueError("Enter both a math question and a student answer.")
        hint = self.hint(question)
        feedback, explanation = self.refine(question, student_answer)
        return hint, feedback, explanation, self.solution(question)
