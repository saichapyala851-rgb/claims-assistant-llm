"""Pilot stack: private documents bucket, the ask API on ECS Fargate behind a
load balancer that only your allowed range can reach, Bedrock for the model,
and a monthly budget alert.

Cost shape (us-east-1, checked Dec 2026): Fargate 1 vCPU / 2 GB about $36 a
month, the load balancer about $20, public IPv4 addresses $0.005 an hour each,
Bedrock charged per request. natGateway=true adds a NAT gateway ($0.045 an hour
plus data) so tasks get no public IP; turn it on before real customer data.
"""

from __future__ import annotations

from pathlib import Path

import aws_cdk as cdk
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_certificatemanager as acm
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_ecs_patterns as ecs_patterns
from aws_cdk import aws_elasticloadbalancingv2 as elbv2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from constructs import Construct

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PROFILE_PREFIXES = ("us.", "eu.", "apac.", "global.")


def bedrock_resources(stack: cdk.Stack, model_id: str) -> list[str]:
    """ARNs the task may invoke: the model itself in any region, and the
    cross-region inference profile when the id is one (for example 'us.<model>')."""
    base = model_id
    for prefix in INFERENCE_PROFILE_PREFIXES:
        if model_id.startswith(prefix):
            base = model_id[len(prefix) :]
    arns = [f"arn:aws:bedrock:*::foundation-model/{base}"]
    if base != model_id:
        arns.append(f"arn:aws:bedrock:{stack.region}:{stack.account}:inference-profile/{model_id}")
    return arns


class ClaimsAssistantStack(cdk.Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        ctx = self.node.try_get_context
        allowed_cidr = ctx("allowedCidr") or ""
        model_id = ctx("bedrockModelId") or ""
        cert_arn = ctx("certificateArn") or ""
        budget_email = ctx("budgetEmail") or ""
        use_nat = str(ctx("natGateway")).lower() == "true"
        desired = int(ctx("desiredCount") or 1)
        if not allowed_cidr or not model_id:
            raise ValueError("Set context allowedCidr and bedrockModelId (see cdk.json)")

        cdk.Tags.of(self).add("project", "claims-assistant")
        cdk.Tags.of(self).add("environment", "pilot")

        # --- Documents: private, encrypted, versioned, TLS only -------------------
        key = kms.Key(self, "DocsKey", enable_key_rotation=True, removal_policy=cdk.RemovalPolicy.RETAIN)
        docs = s3.Bucket(
            self,
            "Docs",
            encryption=s3.BucketEncryption.KMS,
            encryption_key=key,
            bucket_key_enabled=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            versioned=True,
            removal_policy=cdk.RemovalPolicy.RETAIN,
        )

        # --- Network ----------------------------------------------------------------
        if use_nat:
            vpc = ec2.Vpc(self, "Vpc", max_azs=2, nat_gateways=1)
        else:
            vpc = ec2.Vpc(
                self,
                "Vpc",
                max_azs=2,
                nat_gateways=0,
                subnet_configuration=[
                    ec2.SubnetConfiguration(name="public", subnet_type=ec2.SubnetType.PUBLIC)
                ],
            )

        cluster = ecs.Cluster(self, "Cluster", vpc=vpc, container_insights_v2=ecs.ContainerInsights.DISABLED)
        log_group = logs.LogGroup(self, "ApiLogs", retention=logs.RetentionDays.ONE_MONTH)

        certificate = acm.Certificate.from_certificate_arn(self, "Cert", cert_arn) if cert_arn else None

        # --- Ask API on Fargate behind a load balancer -----------------------------
        service = ecs_patterns.ApplicationLoadBalancedFargateService(
            self,
            "Api",
            cluster=cluster,
            cpu=1024,
            memory_limit_mib=2048,
            desired_count=desired,
            public_load_balancer=True,
            open_listener=False,  # only allowed_cidr gets in, added below
            assign_public_ip=not use_nat,
            task_subnets=ec2.SubnetSelection(
                subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS if use_nat else ec2.SubnetType.PUBLIC
            ),
            certificate=certificate,
            protocol=elbv2.ApplicationProtocol.HTTPS if certificate else elbv2.ApplicationProtocol.HTTP,
            redirect_http=bool(certificate),
            circuit_breaker=ecs.DeploymentCircuitBreaker(rollback=True),
            task_image_options=ecs_patterns.ApplicationLoadBalancedTaskImageOptions(
                image=ecs.ContainerImage.from_asset(
                    str(REPO_ROOT),
                    exclude=[
                        ".git",
                        ".venv",
                        "infra",
                        "data",
                        "results",
                        "tests",
                        "**/__pycache__",
                        "**/cdk.out",
                    ],
                ),
                container_port=8000,
                log_driver=ecs.LogDrivers.aws_logs(stream_prefix="api", log_group=log_group),
                environment={
                    "LLM_PROVIDER": "bedrock",
                    "BEDROCK_MODEL_ID": model_id,
                    "DOCS_S3_URI": f"s3://{docs.bucket_name}/docs/",
                    "DOCS_DIR": "/tmp/docs",  # noqa: S108 - private to the container
                },
            ),
        )
        service.target_group.configure_health_check(path="/health", healthy_http_codes="200")
        lb_sg = service.load_balancer.connections.security_groups[0]
        port = 443 if certificate else 80
        lb_sg.add_ingress_rule(ec2.Peer.ipv4(allowed_cidr), ec2.Port.tcp(port), "Allowed office or VPN range")
        if certificate:
            lb_sg.add_ingress_rule(ec2.Peer.ipv4(allowed_cidr), ec2.Port.tcp(80), "Redirect to HTTPS")

        # --- Least-privilege permissions for the task -----------------------------
        docs.grant_read(service.task_definition.task_role)
        service.task_definition.task_role.add_to_principal_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                resources=bedrock_resources(self, model_id),
            )
        )

        # --- Scale to zero by hand: set desiredCount=0 and redeploy ---------------

        # --- Monthly budget alert -------------------------------------------------
        if budget_email:
            budgets.CfnBudget(
                self,
                "MonthlyBudget",
                budget=budgets.CfnBudget.BudgetDataProperty(
                    budget_type="COST",
                    time_unit="MONTHLY",
                    budget_limit=budgets.CfnBudget.SpendProperty(
                        amount=float(ctx("monthlyBudgetUsd") or 100), unit="USD"
                    ),
                ),
                notifications_with_subscribers=[
                    budgets.CfnBudget.NotificationWithSubscribersProperty(
                        notification=budgets.CfnBudget.NotificationProperty(
                            comparison_operator="GREATER_THAN",
                            notification_type=nt,
                            threshold=80,
                            threshold_type="PERCENTAGE",
                        ),
                        subscribers=[
                            budgets.CfnBudget.SubscriberProperty(
                                address=budget_email, subscription_type="EMAIL"
                            )
                        ],
                    )
                    for nt in ("ACTUAL", "FORECASTED")
                ],
            )

        cdk.CfnOutput(
            self, "DocsBucket", value=docs.bucket_name, description="Upload .md documents under docs/"
        )
        cdk.CfnOutput(
            self,
            "ApiUrl",
            value=f"{'https' if certificate else 'http'}://{service.load_balancer.load_balancer_dns_name}",
        )
