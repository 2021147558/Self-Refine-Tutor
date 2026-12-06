import argparse

from .model import MODEL_IDS, QwenGenerator
from .tutor import Tutor

EXAMPLE = [
    "Tom has 3 apples. He buys 5 more. How many apples does he have?",
    "Tom has 7 apples.",
]


def build_app(tutor: Tutor):
    import gradio as gr

    def respond(question: str, student_answer: str):
        try:
            return tutor.respond(question, student_answer)
        except ValueError as error:
            raise gr.Error(str(error)) from error

    return gr.Interface(
        fn=respond,
        api_name="respond",
        inputs=[
            gr.Textbox(label="Math Question", lines=5),
            gr.Textbox(label="Student Answer", lines=3),
        ],
        outputs=[
            gr.Textbox(label="Hint"),
            gr.Textbox(label="Feedback"),
            gr.Textbox(label="Self-Refined Explanation"),
            gr.Textbox(label="Full Solution"),
        ],
        examples=[EXAMPLE],
        title="Self-Refine AI Tutor",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Gradio math tutor.")
    parser.add_argument("--model", choices=MODEL_IDS, default=MODEL_IDS[0])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    tutor = Tutor(QwenGenerator(args.model, args.device))
    build_app(tutor).launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
