"""AWS infrastructure as code (CDK): access identities, training resources and serving."""
import os

import aws_cdk as cdk
import yaml
from aws_cdk import aws_bedrock as bedrock
from aws_cdk import aws_iam as iam
from aws_cdk import aws_sagemaker as sagemaker

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "config.yaml")) as f:
    CONFIG = yaml.safe_load(f)

PROJECT = CONFIG["project"]
ENDPOINT_NAME = CONFIG["serving"]["endpoint_name"]
GITHUB_OIDC = "token.actions.githubusercontent.com"


class AccessStack(cdk.Stack):
    """Who may do what: the GitHub deploy role, the staff user and the app role."""

    def __init__(self, scope, construct_id, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        # GitHub Actions signs in with a short-lived OIDC token, so no AWS keys are stored in GitHub
        provider = iam.OidcProviderNative(
            self, "GitHubOidc", url=f"https://{GITHUB_OIDC}", client_ids=["sts.amazonaws.com"]
        )
        # Only workflows in this repository, on any branch or environment. Repositories with
        # immutable subject claims send "repo:owner@<owner id>/name@<repo id>:...", which also
        # stops a deleted repo from being re-created under the same name to take over the role.
        owner, name = CONFIG["github_repo"].split("/")
        subjects = [
            f"repo:{owner}@{CONFIG['github_owner_id']}/{name}@{CONFIG['github_repo_id']}:*",
            f"repo:{owner}/{name}:*",
        ]
        deploy_role = iam.Role(
            self, "DeployRole",
            role_name=f"{PROJECT}-github-deploy",
            assumed_by=iam.WebIdentityPrincipal(
                provider.oidc_provider_arn,
                conditions={
                    "StringEquals": {f"{GITHUB_OIDC}:aud": "sts.amazonaws.com"},
                    "StringLike": {f"{GITHUB_OIDC}:sub": subjects},
                },
            ),
        )
        # CDK deploys through the roles that "cdk bootstrap" created
        deploy_role.add_to_policy(iam.PolicyStatement(
            actions=["sts:AssumeRole"],
            resources=[f"arn:aws:iam::{self.account}:role/cdk-*"],
        ))
        deploy_role.add_to_policy(iam.PolicyStatement(
            actions=[
                "sagemaker:CreatePipeline", "sagemaker:UpdatePipeline", "sagemaker:DescribePipeline",
                "sagemaker:DeletePipeline", "sagemaker:StartPipelineExecution",
                "sagemaker:DescribePipelineExecution", "sagemaker:ListPipelineExecutions",
                "sagemaker:ListPipelineExecutionSteps", "sagemaker:AddTags", "sagemaker:ListTags",
                "sagemaker:ListModelPackages", "sagemaker:DescribeModelPackage",
                "sagemaker:UpdateModelPackage", "sagemaker:DeleteModelPackage",
                "sagemaker:DescribeModelPackageGroup",
            ],
            resources=["*"],
        ))
        deploy_role.add_to_policy(iam.PolicyStatement(
            actions=["sagemaker:DescribeEndpoint", "sagemaker:InvokeEndpoint"],
            resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/{ENDPOINT_NAME}"],
        ))
        deploy_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:*"],
            resources=["arn:aws:s3:::sagemaker-*", "arn:aws:s3:::sagemaker-*/*"],
        ))
        deploy_role.add_to_policy(iam.PolicyStatement(
            actions=["iam:PassRole"],
            resources=[f"arn:aws:iam::{self.account}:role/{PROJECT}-sagemaker-role"],
        ))

        # The staff user's key alone can do nothing except ask for an app session with MFA
        staff = iam.User(self, "StaffUser", user_name=f"{PROJECT}-staff")
        app_role = iam.Role(
            self, "AppRole",
            role_name=f"{PROJECT}-app-role",
            assumed_by=iam.ArnPrincipal(staff.user_arn).with_conditions(
                {"Bool": {"aws:MultiFactorAuthPresent": "true"}}
            ),
            max_session_duration=cdk.Duration.hours(1),
        )
        app_role.grant_assume_role(staff)
        app_role.add_to_policy(iam.PolicyStatement(
            actions=["sagemaker:InvokeEndpoint", "sagemaker:DescribeEndpoint"],
            resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/{ENDPOINT_NAME}"],
        ))
        app_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            # Cross-region inference profiles (us.*) route to the model in several regions
            resources=[
                "arn:aws:bedrock:*::foundation-model/*",
                f"arn:aws:bedrock:*:{self.account}:inference-profile/*",
            ],
        ))
        app_role.add_to_policy(iam.PolicyStatement(
            actions=["bedrock:ApplyGuardrail"],
            resources=[f"arn:aws:bedrock:{self.region}:{self.account}:guardrail/*"],
        ))

        cdk.CfnOutput(self, "DeployRoleArn", value=deploy_role.role_arn)
        cdk.CfnOutput(self, "AppRoleArn", value=app_role.role_arn)
        cdk.CfnOutput(self, "StaffUserName", value=staff.user_name)


class TrainingStack(cdk.Stack):
    """What the pipeline needs: the SageMaker execution role and the model registry group."""

    def __init__(self, scope, construct_id, **kwargs):
        super().__init__(scope, construct_id, **kwargs)

        iam.Role(
            self, "SageMakerRole",
            role_name=f"{PROJECT}-sagemaker-role",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess")],
        )
        sagemaker.CfnModelPackageGroup(
            self, "ModelPackageGroup",
            model_package_group_name=f"{PROJECT}-models",
            model_package_group_description="Registered no-show model versions",
        )


class ServingStack(cdk.Stack):
    """An approved model version on the serverless endpoint, and the Bedrock guardrail."""

    def __init__(self, scope, construct_id, package_arn, version, **kwargs):
        super().__init__(scope, construct_id, **kwargs)
        serving = CONFIG["serving"]

        # The container comes from the approved model package; the role lets it read the code from S3
        model = sagemaker.CfnModel(
            self, "Model",
            model_name=f"{PROJECT}-model-v{version}",
            execution_role_arn=f"arn:aws:iam::{self.account}:role/{PROJECT}-sagemaker-role",
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(model_package_name=package_arn),
        )
        # The version in the config name is how you verify which model is live
        config = sagemaker.CfnEndpointConfig(
            self, "EndpointConfig",
            endpoint_config_name=f"{PROJECT}-config-v{version}",
            production_variants=[sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                variant_name="AllTraffic",
                model_name=model.attr_model_name,
                serverless_config=sagemaker.CfnEndpointConfig.ServerlessConfigProperty(
                    memory_size_in_mb=serving["memory_mb"],
                    max_concurrency=serving["max_concurrency"],
                ),
            )],
        )
        endpoint = sagemaker.CfnEndpoint(
            self, "Endpoint",
            endpoint_name=ENDPOINT_NAME,
            endpoint_config_name=config.attr_endpoint_config_name,
        )

        guardrail = bedrock.CfnGuardrail(
            self, "Guardrail",
            name=f"{PROJECT}-guardrail",
            description="Keeps appointment reminders free of unsafe content, medical advice and personal data",
            content_policy_config=bedrock.CfnGuardrail.ContentPolicyConfigProperty(filters_config=[
                *[
                    bedrock.CfnGuardrail.ContentFilterConfigProperty(
                        type=kind, input_strength="HIGH", output_strength="HIGH"
                    )
                    for kind in ("HATE", "INSULTS", "SEXUAL", "VIOLENCE", "MISCONDUCT")
                ],
                # Prompt attacks only make sense on input, so the output strength must be NONE
                bedrock.CfnGuardrail.ContentFilterConfigProperty(
                    type="PROMPT_ATTACK", input_strength="HIGH", output_strength="NONE"
                ),
            ]),
            topic_policy_config=bedrock.CfnGuardrail.TopicPolicyConfigProperty(topics_config=[
                bedrock.CfnGuardrail.TopicConfigProperty(
                    name="MedicalAdvice",
                    type="DENY",
                    definition="Diagnoses, test results, symptoms, treatments, medication or any other "
                               "medical advice or health information about a patient.",
                    examples=[
                        "Tell the patient their blood test shows diabetes.",
                        "Advise the patient to double their medication before the visit.",
                    ],
                ),
            ]),
            sensitive_information_policy_config=bedrock.CfnGuardrail.SensitiveInformationPolicyConfigProperty(
                pii_entities_config=[
                    bedrock.CfnGuardrail.PiiEntityConfigProperty(type=kind, action="ANONYMIZE")
                    for kind in ("NAME", "PHONE", "EMAIL", "ADDRESS")
                ],
                regexes_config=[bedrock.CfnGuardrail.RegexConfigProperty(
                    name="SriLankanNIC",
                    description="Old NIC: 9 digits and V or X; new NIC: 12 digits",
                    pattern=r"\b(\d{9}[VvXx]|\d{12})\b",
                    action="ANONYMIZE",
                )],
            ),
            word_policy_config=bedrock.CfnGuardrail.WordPolicyConfigProperty(words_config=[
                bedrock.CfnGuardrail.WordConfigProperty(text=word)
                for word in (
                    "diagnosis", "diagnosed", "test result", "prescription",
                    "medication", "diabetes", "hypertension", "cancer", "HIV",
                )
            ]),
            blocked_input_messaging="This note can't be used to draft a reminder. "
                                    "Remove medical details or instructions and try again.",
            blocked_outputs_messaging="The drafted reminder was blocked by the safety guardrail.",
        )

        cdk.CfnOutput(self, "EndpointName", value=endpoint.attr_endpoint_name)
        cdk.CfnOutput(self, "ModelVersion", value=str(version))
        cdk.CfnOutput(self, "EndpointConfigName", value=config.attr_endpoint_config_name)
        cdk.CfnOutput(self, "GuardrailId", value=guardrail.attr_guardrail_id)


app = cdk.App()
env = cdk.Environment(account=os.environ.get("CDK_DEFAULT_ACCOUNT"), region=CONFIG["region"])
AccessStack(app, f"{PROJECT}-access", env=env)
TrainingStack(app, f"{PROJECT}-training", env=env)
# Only the deploy and destroy workflows pass a model package, so other commands skip this stack
package_arn = app.node.try_get_context("model_package_arn")
if package_arn:
    ServingStack(
        app, f"{PROJECT}-serving",
        package_arn=package_arn,
        version=str(app.node.try_get_context("model_version") or "0"),
        env=env,
    )
app.synth()
