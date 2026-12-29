# Pilot launch checklist (you run this, from your own machine)

Run these yourself. Never paste access keys or passwords into chat, an issue,
or a commit. Nothing in this repo deploys on its own.

Sample documents only until HTTPS (`certificateArn`) and `natGateway=true` are on.
The pilot costs roughly $70 a month while it runs, plus Bedrock's per-question charge.

## 1. Secure the account (one time)

1. Sign in as the root user and turn on MFA (IAM > Security credentials > Assign MFA device).
2. Don't create access keys for the root user.
3. Create a daily admin identity:
   - Recommended: IAM Identity Center, a user for yourself, the `AdministratorAccess`
     permission set, then `aws configure sso` with profile name `claims-pilot`.
   - Or: an IAM user with MFA and `AdministratorAccess`.
4. From now on use that identity, not root.

## 2. Billing guard (one time)

1. Billing and Cost Management > Budgets > create a monthly cost budget of $100 with
   an email alert at 80%. (The stack also adds one if you pass `budgetEmail`.)

## 3. Tools on your machine

- AWS CLI v2, Node.js 20 or newer, Python 3.12, Docker running (CDK builds the image).

```bash
aws sts get-caller-identity --profile claims-pilot   # shows your account id
```

## 4. Turn on Qwen3 Next in Bedrock (us-east-1)

Bedrock enables third-party models on their first call, and that first call
accepts the model's license (Qwen3 Next: Apache 2.0). It must come from your
admin identity, because the app's task role has no permission to subscribe.

```bash
aws bedrock-runtime converse --region us-east-1 --profile claims-pilot \
  --model-id qwen.qwen3-next-80b-a3b \
  --messages '[{"role":"user","content":[{"text":"Hello"}]}]'

aws bedrock get-foundation-model-availability --region us-east-1 --profile claims-pilot \
  --model-id qwen.qwen3-next-80b-a3b      # agreementAvailability.status should be AVAILABLE
```

Setup can take up to 15 minutes; an AccessDeniedException during that time is expected.

## 5. Deploy the stack

```bash
git clone https://github.com/saichapyala851-rgb/claims-assistant-llm
cd claims-assistant-llm && git checkout bedrock-ecs-pilot   # until it's merged to main
cd infra && python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

MYIP=$(curl -s https://checkip.amazonaws.com)
ACCOUNT=$(aws sts get-caller-identity --profile claims-pilot --query Account --output text)

npx aws-cdk@2 bootstrap aws://$ACCOUNT/us-east-1 --profile claims-pilot
npx aws-cdk@2 diff   -c allowedCidr=$MYIP/32 -c budgetEmail=<your email> --profile claims-pilot
npx aws-cdk@2 deploy -c allowedCidr=$MYIP/32 -c budgetEmail=<your email> --profile claims-pilot
```

The deploy prints `DocsBucket` and `ApiUrl`. Only your IP can reach the API.

## 6. Load the sample documents and test

```bash
aws s3 cp ../docs/sample/ s3://<DocsBucket>/docs/ --recursive --exclude "*" --include "*.md" --profile claims-pilot

# The API reads documents at startup, so restart it once:
CLUSTER=$(aws ecs list-clusters --profile claims-pilot --query "clusterArns[?contains(@,'ClaimsAssistantPilot')]|[0]" --output text)
SERVICE=$(aws ecs list-services --cluster $CLUSTER --profile claims-pilot --query "serviceArns[0]" --output text)
aws ecs update-service --cluster $CLUSTER --service $SERVICE --force-new-deployment --profile claims-pilot

curl -s <ApiUrl>/health
curl -s <ApiUrl>/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How much is the deductible for a warranty repair?"}'
```

## 7. Pause or remove

- Pause the API: deploy again with `-c desiredCount=0` (the load balancer still costs about $20 a month).
- Remove everything: `npx aws-cdk@2 destroy --profile claims-pilot`. The documents
  bucket and its KMS key are kept on purpose; delete them in the console if you
  want them gone (the key costs about $1 a month while it exists).
