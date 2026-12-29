"""AWS infrastructure as code (CDK): access identities and training resources."""
import os

import aws_cdk as cdk
import yaml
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
        deploy_role = iam.Role(
            self, "DeployRole",
            role_name=f"{PROJECT}-github-deploy",
            assumed_by=iam.WebIdentityPrincipal(
                provider.oidc_provider_arn,
                conditions={
                    "StringEquals": {f"{GITHUB_OIDC}:aud": "sts.amazonaws.com"},
                    # Only workflows in this repository, on any branch or environment
                    "StringLike": {f"{GITHUB_OIDC}:sub": f"repo:{CONFIG['github_repo']}:*"},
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


app = cdk.App()
env = cdk.Environment(account=os.environ.get("CDK_DEFAULT_ACCOUNT"), region=CONFIG["region"])
AccessStack(app, f"{PROJECT}-access", env=env)
TrainingStack(app, f"{PROJECT}-training", env=env)
app.synth()
