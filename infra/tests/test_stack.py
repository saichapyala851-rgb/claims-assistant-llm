"""Synthesize the stack and check the parts that matter for a finance client.
No AWS account or credentials are needed."""

import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from claims_infra.stack import ClaimsAssistantStack  # noqa: E402

CONTEXT = {"allowedCidr": "203.0.113.0/24", "bedrockModelId": "example.model-v1"}


def synth(**extra) -> Template:
    app = cdk.App(context={**CONTEXT, **extra})
    stack = ClaimsAssistantStack(app, "Test", env=cdk.Environment(account="111111111111", region="us-east-1"))
    return Template.from_stack(stack)


def test_load_balancer_only_allows_the_given_range():
    t = synth()
    for sg in t.find_resources("AWS::EC2::SecurityGroup").values():
        for rule in sg["Properties"].get("SecurityGroupIngress", []):
            assert rule.get("CidrIp") != "0.0.0.0/0"
    t.has_resource_properties(
        "AWS::EC2::SecurityGroup",
        {
            "SecurityGroupIngress": Match.array_with(
                [Match.object_like({"CidrIp": "203.0.113.0/24", "FromPort": 80})]
            )
        },
    )


def test_bucket_is_private_and_encrypted():
    t = synth()
    t.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
            "BucketEncryption": Match.object_like({}),
        },
    )


def test_task_can_call_only_the_chosen_bedrock_model():
    t = synth()
    t.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                                "Resource": "arn:aws:bedrock:*::foundation-model/example.model-v1",
                            }
                        )
                    ]
                )
            }
        },
    )


def test_no_nat_gateway_by_default_and_one_when_asked():
    synth().resource_count_is("AWS::EC2::NatGateway", 0)
    synth(natGateway="true").resource_count_is("AWS::EC2::NatGateway", 1)


def test_https_and_budget_when_configured():
    t = synth(
        certificateArn="arn:aws:acm:us-east-1:111111111111:certificate/abc", budgetEmail="ops@example.com"
    )
    t.has_resource_properties("AWS::ElasticLoadBalancingV2::Listener", {"Protocol": "HTTPS", "Port": 443})
    t.resource_count_is("AWS::Budgets::Budget", 1)


def test_default_pilot_model_is_qwen3_next():
    import json

    ctx = json.loads((Path(__file__).resolve().parents[1] / "cdk.json").read_text())["context"]
    assert ctx["bedrockModelId"] == "qwen.qwen3-next-80b-a3b"
    t = synth(bedrockModelId=ctx["bedrockModelId"])
    t.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {"Resource": "arn:aws:bedrock:*::foundation-model/qwen.qwen3-next-80b-a3b"}
                        )
                    ]
                )
            }
        },
    )
