"""Déploiement planifié des flows Prefect (une fois par jour)."""

from prefect import serve

from pipeline_prefect import flow_all, flow_code, flow_evaluate, flow_train

if __name__ == "__main__":
    serve(
        flow_all.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        flow_train.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        flow_code.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        limit=1,
    )
