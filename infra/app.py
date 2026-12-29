#!/usr/bin/env python3
"""CDK app for the claims assistant pilot.

Nothing here runs until someone runs `cdk deploy` with AWS credentials.
Required context (in cdk.json or with -c):
  allowedCidr     the office or VPN range allowed to reach the API, e.g. 203.0.113.0/24
  bedrockModelId  the Bedrock model the API calls (enable it in the Bedrock console first)
Optional:
  certificateArn  ACM certificate for HTTPS (strongly recommended before real use)
  budgetEmail     where the monthly AWS Budgets alert goes
  natGateway      true = tasks in private subnets behind a NAT gateway (about $33 a month more)
"""

import aws_cdk as cdk

from claims_infra.stack import ClaimsAssistantStack

app = cdk.App()
ClaimsAssistantStack(
    app,
    "ClaimsAssistantPilot",
    env=cdk.Environment(
        account=app.node.try_get_context("account") or None,
        region=app.node.try_get_context("region") or "us-east-1",
    ),
)
app.synth()
