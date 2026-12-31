"""Define and run the SageMaker pipeline: preprocess, train, evaluate, then register only if the gate passes."""
import argparse
import json
import os
import sys

os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")

import boto3  # noqa: E402
import yaml  # noqa: E402
from botocore.exceptions import ClientError, WaiterError  # noqa: E402
from sagemaker.inputs import TrainingInput  # noqa: E402
from sagemaker.model_metrics import MetricsSource, ModelMetrics  # noqa: E402
from sagemaker.processing import ProcessingInput, ProcessingOutput  # noqa: E402
from sagemaker.sklearn.estimator import SKLearn  # noqa: E402
from sagemaker.sklearn.model import SKLearnModel  # noqa: E402
from sagemaker.sklearn.processing import SKLearnProcessor  # noqa: E402
from sagemaker.workflow.condition_step import ConditionStep  # noqa: E402
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo  # noqa: E402
from sagemaker.workflow.execution_variables import ExecutionVariables  # noqa: E402
from sagemaker.workflow.fail_step import FailStep  # noqa: E402
from sagemaker.workflow.functions import Join, JsonGet  # noqa: E402
from sagemaker.workflow.model_step import ModelStep  # noqa: E402
from sagemaker.workflow.parameters import ParameterFloat, ParameterString  # noqa: E402
from sagemaker.workflow.pipeline import Pipeline  # noqa: E402
from sagemaker.workflow.pipeline_context import PipelineSession  # noqa: E402
from sagemaker.workflow.properties import PropertyFile  # noqa: E402
from sagemaker.workflow.steps import ProcessingStep, TrainingStep  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "config.yaml")) as f:
    CONFIG = yaml.safe_load(f)

PROJECT = CONFIG["project"]
PIPELINE_NAME = f"{PROJECT}-pipeline"
MODEL_GROUP = f"{PROJECT}-models"
TRAINING = CONFIG["training"]
GATE = CONFIG["gate"]
BANDS = CONFIG["bands"]


def script(name):
    """Path to a script in mlops/, relative to the current folder.

    The SDK reads "C:" in an absolute Windows path as a URL scheme, so it cannot be absolute.
    """
    return os.path.relpath(os.path.join(HERE, name))


def train_step(session, role, bucket, processor, train_data):
    """Return the Train step and the S3 URI of its model.tar.gz.

    config.yaml chooses how it runs: "training" is a SageMaker training job on training_instance;
    "processing" runs the same train.py as a processing job on processing_instance, for accounts
    whose training-instance quota is still 0. Both produce the same model.tar.gz.
    """
    hyperparameters = {
        "target-recall": BANDS["target_recall"],
        "high-risk-fraction": BANDS["high_risk_fraction"],
    }
    mode = TRAINING.get("train_with", "training")
    if mode == "training":
        estimator = SKLearn(
            entry_point=script("train.py"),
            framework_version=TRAINING["sklearn_version"],
            py_version="py3",
            role=role,
            instance_type=TRAINING["training_instance"],
            instance_count=1,
            base_job_name=f"{PROJECT}-train",
            output_path=f"s3://{bucket}/{PROJECT}/models",
            hyperparameters=hyperparameters,
            sagemaker_session=session,
        )
        step = TrainingStep(
            name="Train",
            step_args=estimator.fit({"train": TrainingInput(s3_data=train_data, content_type="text/csv")}),
        )
        return step, step.properties.ModelArtifacts.S3ModelArtifacts

    if mode != "processing":
        raise ValueError(f"training.train_with must be 'training' or 'processing', got '{mode}'")
    step = ProcessingStep(
        name="Train",
        step_args=processor("train").run(
            code=script("train.py"),
            inputs=[ProcessingInput(source=train_data, destination="/opt/ml/processing/train")],
            outputs=[ProcessingOutput(
                output_name="model",
                source="/opt/ml/processing/archive",
                destination=Join(on="/", values=[
                    f"s3://{bucket}/{PROJECT}/models", ExecutionVariables.PIPELINE_EXECUTION_ID,
                ]),
            )],
            arguments=[
                "--train", "/opt/ml/processing/train",
                "--model-dir", "/opt/ml/processing/model",
                "--archive-dir", "/opt/ml/processing/archive",
                *[str(part) for name, value in hyperparameters.items() for part in (f"--{name}", value)],
            ],
        ),
    )
    # Using the step's own output property makes Evaluate and Register wait for Train
    return step, Join(on="/", values=[
        step.properties.ProcessingOutputConfig.Outputs["model"].S3Output.S3Uri, "model.tar.gz",
    ])


def build_pipeline(session, role, bucket, git_sha):
    """Return the pipeline definition; nothing runs until it is started."""
    input_data = ParameterString(name="InputData")
    sample_fraction = ParameterFloat(name="SampleFraction", default_value=1.0)
    baseline_auc = ParameterFloat(name="BaselineAuc", default_value=0.0)

    def processor(job):
        return SKLearnProcessor(
            framework_version=TRAINING["sklearn_version"],
            role=role,
            instance_type=TRAINING["processing_instance"],
            instance_count=1,
            base_job_name=f"{PROJECT}-{job}",
            sagemaker_session=session,
        )

    preprocess = ProcessingStep(
        name="Preprocess",
        step_args=processor("preprocess").run(
            code=script("preprocess.py"),
            inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
            outputs=[
                ProcessingOutput(output_name="train", source="/opt/ml/processing/train"),
                ProcessingOutput(output_name="test", source="/opt/ml/processing/test"),
            ],
            arguments=["--sample-fraction", sample_fraction.to_string()],
        ),
    )

    train_data = preprocess.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri
    train, model_data = train_step(session, role, bucket, processor, train_data)

    evaluation_uri = Join(on="/", values=[
        f"s3://{bucket}/{PROJECT}/evaluation", ExecutionVariables.PIPELINE_EXECUTION_ID,
    ])
    report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    evaluate = ProcessingStep(
        name="Evaluate",
        step_args=processor("evaluate").run(
            code=script("evaluate.py"),
            inputs=[
                ProcessingInput(source=model_data, destination="/opt/ml/processing/model"),
                ProcessingInput(
                    source=preprocess.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                    destination="/opt/ml/processing/test",
                ),
            ],
            outputs=[ProcessingOutput(
                output_name="evaluation", source="/opt/ml/processing/evaluation", destination=evaluation_uri,
            )],
            arguments=[
                "--min-auc", str(GATE["min_roc_auc"]),
                "--min-recall", str(GATE["min_recall"]),
                "--max-regression", str(GATE["max_regression"]),
                "--baseline-auc", baseline_auc.to_string(),
            ],
        ),
        property_files=[report],
    )

    # train.py is also the endpoint's inference script, so serving uses the same features
    model = SKLearnModel(
        model_data=model_data,
        role=role,
        entry_point=script("train.py"),
        framework_version=TRAINING["sklearn_version"],
        py_version="py3",
        sagemaker_session=session,
    )
    register = ModelStep(
        name="Register",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_GROUP,
            approval_status="PendingManualApproval",
            model_metrics=ModelMetrics(model_statistics=MetricsSource(
                s3_uri=Join(on="/", values=[evaluation_uri, "evaluation.json"]),
                content_type="application/json",
            )),
            customer_metadata_properties={"git_sha": git_sha},
            description=f"Trained from commit {git_sha}",
        ),
    )

    failed = FailStep(
        name="GateFailed",
        error_message=Join(on=" ", values=[
            "Evaluation gate failed:",
            JsonGet(step_name=evaluate.name, property_file=report, json_path="gate.reason"),
        ]),
    )
    gate = ConditionStep(
        name="EvaluationGate",
        conditions=[ConditionGreaterThanOrEqualTo(
            left=JsonGet(step_name=evaluate.name, property_file=report, json_path="gate.passed"),
            right=1,
        )],
        if_steps=[register],
        else_steps=[failed],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[input_data, sample_fraction, baseline_auc],
        steps=[preprocess, train, evaluate, gate],
        sagemaker_session=session,
    )


def latest_package(sm, status):
    """Return the newest model package summary in the group with this approval status, or None."""
    packages = sm.list_model_packages(
        ModelPackageGroupName=MODEL_GROUP, ModelApprovalStatus=status,
        SortBy="CreationTime", SortOrder="Descending", MaxResults=1,
    )["ModelPackageSummaryList"]
    return packages[0] if packages else None


def read_s3_json(s3, uri):
    """Read a JSON file from an s3:// URI."""
    bucket, key = uri.replace("s3://", "", 1).split("/", 1)
    return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def approved_baseline_auc(sm, s3):
    """Return the ROC-AUC of the latest approved version, or 0.0 when there is none yet."""
    try:
        package = latest_package(sm, "Approved")
    except sm.exceptions.ResourceNotFound:
        return 0.0
    if not package:
        return 0.0
    details = sm.describe_model_package(ModelPackageName=package["ModelPackageArn"])
    uri = details.get("ModelMetrics", {}).get("ModelQuality", {}).get("Statistics", {}).get("S3Uri")
    return float(read_s3_json(s3, uri)["metrics"]["roc_auc"]) if uri else 0.0


def ensure_bucket(s3, bucket, region):
    """Create the default SageMaker bucket if this account doesn't have it yet.

    With a bucket prefix set, the SDK checks the bucket with ListObjectsV2, which reports a
    missing bucket as NoSuchBucket, but it only creates the bucket on a plain 404.
    """
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
        options = {} if region == "us-east-1" else {
            "CreateBucketConfiguration": {"LocationConstraint": region}
        }
        s3.create_bucket(Bucket=bucket, **options)
        print(f"Created bucket {bucket}")


def write_summary(status, report, version, baseline, execution_arn, failure=""):
    """Print the run result and add it to the GitHub job summary when running in Actions."""
    lines = [f"## Training pipeline: {status}", "", f"- Execution: `{execution_arn}`"]
    if report:
        gate = report["gate"]
        lines.append(f"- Gate: **{'PASS' if gate['passed'] else 'FAIL'}** ({gate['reason']})")
        lines.append(f"- Approved baseline ROC-AUC: {baseline:.4f}")
        lines += ["", "| Metric | Value |", "|---|---|"]
        lines += [f"| {name} | {value} |" for name, value in report["metrics"].items()]
        lines += [f"| {name} | {value} |" for name, value in report["cuts"].items()]
    if failure:
        lines.append(f"- Failure: {failure}")
    lines.append("")
    lines.append(f"Registered as version {version} (PendingManualApproval)" if version
                 else "No model version was registered.")
    text = "\n".join(lines)
    print(text)
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(text + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-sha", default="local")
    parser.add_argument("--sample-fraction", type=float, default=1.0)
    args = parser.parse_args()

    region = CONFIG["region"]
    boto_session = boto3.Session(region_name=region)
    sm, s3 = boto_session.client("sagemaker"), boto_session.client("s3")
    account = boto_session.client("sts").get_caller_identity()["Account"]
    role = f"arn:aws:iam::{account}:role/{PROJECT}-sagemaker-role"
    bucket = f"sagemaker-{region}-{account}"  # the SDK's default bucket name
    ensure_bucket(s3, bucket, region)
    session = PipelineSession(boto_session=boto_session, default_bucket=bucket, default_bucket_prefix=PROJECT)
    session.default_bucket()

    data_prefix = f"{PROJECT}/data/{args.git_sha}"
    s3.upload_file(os.path.join(HERE, "data", "noshow.csv"), bucket, f"{data_prefix}/noshow.csv")
    baseline = approved_baseline_auc(sm, s3)
    print(f"Data uploaded to s3://{bucket}/{data_prefix}/, approved baseline ROC-AUC {baseline:.4f}")

    pipeline = build_pipeline(session, role, bucket, args.git_sha)
    pipeline.upsert(role_arn=role)
    execution = pipeline.start(parameters={
        "InputData": f"s3://{bucket}/{data_prefix}",
        "SampleFraction": args.sample_fraction,
        "BaselineAuc": baseline,
    })
    print(f"Started {execution.arn}, waiting for it to finish")
    try:
        execution.wait(delay=30, max_attempts=120)
    except WaiterError:
        pass  # a failed run (for example GateFailed) also ends the wait; the status says which
    details = execution.describe()
    status = details["PipelineExecutionStatus"]

    execution_id = execution.arn.split("/")[-1]
    try:
        report = read_s3_json(s3, f"s3://{bucket}/{PROJECT}/evaluation/{execution_id}/evaluation.json")
    except s3.exceptions.NoSuchKey:
        report = None  # the run stopped before the evaluation step
    version = None
    for step in execution.list_steps():
        arn = step.get("Metadata", {}).get("RegisterModel", {}).get("Arn")
        if arn:
            version = arn.split("/")[-1]
    write_summary(status, report, version, baseline, execution.arn, details.get("FailureReason", ""))
    if status != "Succeeded":
        sys.exit(1)


if __name__ == "__main__":
    main()
