
import pandas as pd


class BenchmarkEngine:

    def __init__(self, llm_client, evaluator):
        self.llm_client = llm_client
        self.evaluator = evaluator

    def run(
        self,
        dataset,
        models,
        progress_callback=None
    ):
        if dataset.empty:
            raise ValueError("Dataset cannot be empty.")

        if not models:
            raise ValueError("Select at least one model.")

        results = []

        total = len(dataset) * len(models)
        completed = 0

        for index, row in dataset.iterrows():

            question = row["question"]
            reference = row["reference_answer"]
            context = row.get("context", "")

            for model in models:

                result = {
                    "question_id": index + 1,
                    "question": question,
                    "reference_answer": reference,
                    "context": context,
                    "model": model
                }

                try:
                    response = self.llm_client.generate(
                        question=question,
                        model=model,
                        context=context
                    )

                    result.update(response)

                    evaluation = self.evaluator.evaluate(
                        question=question,
                        generated_answer=response["answer"],
                        reference_answer=reference,
                        context=context
                    )

                    result.update(evaluation)
                    result["status"] = "success"
                    result["error"] = ""

                except Exception as error:
                    result["status"] = "failed"
                    result["error"] = str(error)

                results.append(result)

                completed += 1

                if progress_callback:
                    progress_callback(
                        completed / total,
                        f"Evaluated {completed}/{total}: {model}"
                    )

        return pd.DataFrame(results)
